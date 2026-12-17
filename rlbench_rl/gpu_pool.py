"""One frozen Matilda-Decision-v1 per GPU, each in its own process.

Threads sharing one process race in the flash-linear-attention Triton autotuner, so every GPU gets a separate
process with its own Triton cache. The trainer sends decision rows and gets back last-token hidden states
(for the readout policy) or system_one choices (for the zero-shot check).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..")


def _load(ckpt: str, rank: int):
    import torch
    sys.path.insert(0, ckpt)
    import matilda_decision_runtime as mdr
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
    dev = f"cuda:{rank}"

    class _Direct:  # load the backbone straight onto this GPU, not through host memory
        @staticmethod
        def from_pretrained(*a, **k):
            k.setdefault("device_map", dev)
            return Qwen3_5Model.from_pretrained(*a, **k)

    mdr.Qwen3_5Model = _Direct
    model = mdr.DecisionModel(ckpt, device=dev, dtype=torch.bfloat16, cpu_threads=2)
    mdr.Qwen3_5Model = Qwen3_5Model
    return mdr, model


def apply_policy(model, policy_dir: str | None):
    """Load a fine-tuned policy (bc_train.py output): LoRA adapter merged into the backbone + its readout."""
    if not policy_dir:
        return
    import torch
    from safetensors.torch import load_file
    state = os.path.join(policy_dir, "train_state.json")
    if os.path.exists(state):  # a later BC round trained its LoRA on top of the merged earlier round
        import json
        parent = json.load(open(state)).get("args", {}).get("init_policy") or ""
        if parent and not os.path.isdir(parent):  # released weights name the parent relative to their root (bc/..., rl/...)
            parent = os.path.join(policy_dir, "..", "..", parent)
        if parent:
            apply_policy(model, parent)
    adapter = os.path.join(policy_dir, "adapter")
    if os.path.isdir(adapter):
        from peft import PeftModel
        model.backbone = PeftModel.from_pretrained(model.backbone, adapter).merge_and_unload()
    w = load_file(os.path.join(policy_dir, "readout.safetensors"))["weight"]
    model.readout.weight.data.copy_(w.to(model.readout.weight.device, torch.float32))
    head = os.path.join(policy_dir, "kf_head.safetensors")
    if os.path.exists(head):  # JevBot-KF keyframe head (kf_train.py)
        hw = load_file(head)
        if "coarse.weight" in hw:  # kf_heads.JointPosHead (joint coarse-to-fine position)
            from rlbench_rl.kf_heads import JointPosHead
            cells = round(hw["coarse.weight"].shape[0] ** (1 / 3))
            jh = JointPosHead(hw["coarse.weight"].shape[1], cells)
            jh.load_state_dict(hw)
            model.kf_head = jh.to(model.readout.weight.device, torch.float32)
        else:
            lin = torch.nn.Linear(hw["weight"].shape[1], hw["weight"].shape[0])
            lin.weight.data.copy_(hw["weight"])
            lin.bias.data.copy_(hw["bias"])
            model.kf_head = lin.to(model.readout.weight.device, torch.float32)


def _worker(rank: int, ckpt: str, conn, policy_dir: str | None = None):
    os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton_cache_{os.getpid()}_{rank}")
    sys.path.insert(0, REPO)
    try:
        import torch
        torch.cuda.set_device(rank)
        from robot_use import protocol
        t0 = time.time()
        mdr, model = _load(ckpt, rank)
        apply_policy(model, policy_dir)
        conn.send(("ready", {"temperature": model.temperature, "seconds": time.time() - t0,
                             "readout": model.readout.weight.detach().float().cpu().numpy()}))
    except Exception:
        conn.send(("error", traceback.format_exc()))
        return
    while True:
        msg = conn.recv()
        try:
            if msg[0] == "hidden":
                rows = msg[1]
                batch = model.prepare(rows)
                with torch.inference_mode():
                    h = model.backbone(**batch.inputs, use_cache=False).last_hidden_state[:, -1]
                conn.send(("ok", h.float().cpu().numpy()))
            elif msg[0] == "logits":  # full policy logits (backbone + readout), divided by the temperature
                n = msg[2]
                out = []
                for i in range(0, len(msg[1]), 8):
                    batch = model.prepare(msg[1][i:i + 8])
                    with torch.inference_mode():
                        out.append((model(batch)[:, :n] / model.temperature).float().cpu().numpy())
                conn.send(("ok", list(np.concatenate(out))))
            elif msg[0] == "kf":  # JevBot-KF head logits on the last hidden state
                out = []
                for i in range(0, len(msg[1]), 8):
                    batch = model.prepare(msg[1][i:i + 8])
                    with torch.inference_mode():
                        h = model.backbone(**batch.inputs, use_cache=False).last_hidden_state[:, -1].float()
                        out.append(model.kf_head(h).cpu().numpy())
                conn.send(("ok", list(np.concatenate(out))))
            elif msg[0] == "kf_pred":  # JevBot-KF greedy keyframe classes [B, 8], for any head type
                from rlbench_rl import kf_common as kf
                out = []
                for i in range(0, len(msg[1]), 8):
                    batch = model.prepare(msg[1][i:i + 8])
                    with torch.inference_mode():
                        h = model.backbone(**batch.inputs, use_cache=False).last_hidden_state[:, -1].float()
                        hd = model.kf_head
                        if hasattr(hd, "predict"):
                            pred = hd.predict(h)
                        else:
                            pred = torch.stack([s.argmax(-1) for s in kf.split_logits(hd(h))], 1)
                        out.append(pred.cpu().numpy())
                conn.send(("ok", list(np.concatenate(out))))
            elif msg[0] == "system_one":
                out = []
                for req in msg[1]:
                    resp = mdr.system_one(model, state=req["state"], questions=req["questions"], images=req["images"])
                    out.append(protocol.choice_from_answer(resp))
                conn.send(("ok", out))
            elif msg[0] == "close":
                conn.send(("ok", None))
                return
        except Exception:
            conn.send(("error", traceback.format_exc()))


class GpuPool:
    def __init__(self, ckpt: str, n_gpus: int, policy_dir: str | None = None):
        self.fake = ckpt == "fake"
        self.n = max(1, n_gpus)
        if self.fake:
            self.temperature = 1.0
            self.readout = np.random.randn(255, 5120).astype(np.float32) * 0.01
            return
        ctx = mp.get_context("spawn")
        self.conns, self.procs, infos = [], [], []
        for rank in range(self.n):
            # one at a time: concurrent loads of the 52 GB checkpoint push page cache past the memory limit
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(rank, ckpt, child, policy_dir), daemon=True)
            p.start()
            self.conns.append(parent)
            self.procs.append(p)
            infos.append(self._recv(rank))
        for i, info in enumerate(infos):
            print(f"[model] cuda:{i} loaded in {info['seconds']:.0f}s temperature={info['temperature']}", flush=True)
        self.temperature = infos[0]["temperature"]
        self.readout = infos[0]["readout"]

    def _recv(self, i):
        try:
            status, payload = self.conns[i].recv()
        except EOFError:
            self.procs[i].join(timeout=10)
            raise RuntimeError(f"GPU worker {i} died without a reply, exitcode={self.procs[i].exitcode}") from None
        if status != "ok" and status != "ready":
            raise RuntimeError(f"GPU worker {i} failed:\n{payload}")
        return payload

    def _scatter(self, kind: str, items: list):
        parts = [list(range(i, len(items), self.n)) for i in range(self.n)]
        live = [i for i in range(self.n) if parts[i]]
        for i in live:
            self.conns[i].send((kind, [items[j] for j in parts[i]]))
        out: list = [None] * len(items)
        for i in live:
            res = self._recv(i)
            for j, r in zip(parts[i], res):
                out[j] = r
        return out

    def hidden(self, rows: list[dict]) -> np.ndarray:
        if self.fake:
            return np.random.randn(len(rows), 5120).astype(np.float32)
        return np.stack(self._scatter("hidden", rows))

    def logits(self, rows: list[dict], n: int) -> np.ndarray:
        if self.fake:
            return np.random.randn(len(rows), n).astype(np.float32)
        return np.stack(self._scatter_with("logits", rows, n))

    def _scatter_with(self, kind: str, items: list, extra):
        parts = [list(range(i, len(items), self.n)) for i in range(self.n)]
        live = [i for i in range(self.n) if parts[i]]
        for i in live:
            self.conns[i].send((kind, [items[j] for j in parts[i]], extra))
        out: list = [None] * len(items)
        for i in live:
            for j, r in zip(parts[i], self._recv(i)):
                out[j] = r
        return out

    def kf_logits(self, rows: list[dict]) -> np.ndarray:
        """JevBot-KF: [len(rows), kf_common.N_OUT] keyframe-head logits."""
        return np.stack(self._scatter("kf", rows))

    def kf_pred(self, rows: list[dict]) -> np.ndarray:
        """JevBot-KF: [len(rows), 8] greedy keyframe classes (works for flat and joint heads)."""
        return np.stack(self._scatter("kf_pred", rows))

    def system_one(self, requests: list[dict]) -> list[str]:
        if self.fake:
            from robot_use import protocol
            keys = list(protocol.CODEBOOK)
            return [keys[np.random.randint(len(keys))] for _ in requests]
        return self._scatter("system_one", requests)

    def close(self):
        if self.fake:
            return
        for c in self.conns:
            try:
                c.send(("close",))
                c.recv()
            except Exception:
                pass

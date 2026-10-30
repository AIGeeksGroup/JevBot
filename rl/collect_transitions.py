#!/usr/bin/env python3
"""Single-task LIBERO BPTT data: explicit goals, distinct cases, contacts and loader provenance."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_libero import LiberoRLEnv
from world_model import load_scheme, scheme_fingerprint
from world_state_contract import STATE_CONTRACT, episode_uid


GOAL_BINDING_KEYS = ("predicate", "object", "target", "target_kind", "goal_offset")


def physical_goal_spec(spec):
    """Fields determined by the simulator; shaping metadata is calibrated separately."""
    return {key: spec.get(key) for key in GOAL_BINDING_KEYS}


def choose_actions(model, batch, counts7, rng, random_policy):
    """Return option indices; environment conversion happens only at step()."""
    if random_policy:
        return np.asarray([rng.integers(c) for c in counts7], np.int64)
    import torch
    with torch.no_grad():
        logits = model(batch)
    return torch.stack([lg[:c].argmax() for lg, c in zip(logits, counts7)]).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    pg = ap.add_mutually_exclusive_group(required=True)
    pg.add_argument("--ckpt", help="Complete BC deployment including LoRA and runtime")
    pg.add_argument("--head", help="PolicyHead checkpoint for another real-data round")
    pg.add_argument("--random", action="store_true", help="Legal random actions; no VLM loaded")
    ap.add_argument("--scheme", required=True)
    ap.add_argument("--bddl-dir", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--init-dir")
    ap.add_argument("--init-offset", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--episodes-per-task", type=int)
    ap.add_argument("--max-steps", type=int, default=300)
    goal = ap.add_mutually_exclusive_group(required=True)
    goal.add_argument("--goal-offset", type=float, nargs=3,
                      help="Explicit world offset; 0 0 0 is for goal calibration data only")
    goal.add_argument("--goal-calibration", help="Independent BC success calibration JSON")
    ap.add_argument("--epsilon", type=float, default=0.)
    ap.add_argument("--device")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    calibration = None
    if args.goal_calibration:
        calibration = json.loads(Path(args.goal_calibration).read_text(encoding="utf-8"))
        if calibration.get("state_contract") != STATE_CONTRACT:
            ap.error("Goal calibration state contract mismatch")
        args.goal_offset = calibration["goal_spec"]["goal_offset"]
    n_ep = args.episodes_per_task if args.episodes_per_task is not None else args.episodes
    if len(args.tasks) != 1 or n_ep < 1 or args.max_steps < 1 or args.init_offset < 0:
        ap.error("Select exactly one task, positive episodes/max-steps and nonnegative init-offset")
    if not 0 <= args.epsilon <= 1 or not np.isfinite(args.goal_offset).all():
        ap.error("epsilon must be in [0,1], goal-offset finite")
    out = Path(args.out)
    if out.suffix.lower() != ".npz":
        ap.error("--out must end in .npz")
    if out.exists() or out.with_suffix(".meta.json").exists():
        ap.error("Output exists; choose a fresh shard name")
    task = Path(args.tasks[0]).stem
    if calibration and calibration.get("task") != task:
        ap.error("Goal calibration belongs to another task")
    bddl = Path(args.bddl_dir) / (task + ".bddl")
    if not bddl.is_file():
        ap.error(f"BDDL does not exist: {bddl}")
    reps, n_bins, horizon = load_scheme(args.scheme)
    fp = scheme_fingerprint(reps, horizon)
    counts = tuple([n_bins] * 6 + [3])
    rng = np.random.default_rng(args.seed)
    env = LiberoRLEnv(bddl_files_dir=args.bddl_dir, scheme_artifact=args.scheme,
                      max_steps=args.max_steps, init_dir=args.init_dir, dense_reward=False,
                      world_state_goal_offset=args.goal_offset)
    model = head = None
    head_meta = {}
    provenance = {"loader": "uniform_random"}
    if args.ckpt:
        from policy_loading import load_collection_policy
        model, provenance = load_collection_policy(args.ckpt, args.device)
    elif args.head:
        from mbrl_jev import load_policy_head
        head, head_meta = load_policy_head(args.head, args.device or "cpu")
        for key, expected in [("scheme_fp", fp), ("state_contract", STATE_CONTRACT), ("task", task)]:
            if head_meta.get(key) != expected:
                raise ValueError(f"Head {key} mismatch")
        provenance = {"loader": "mbrl_jev.load_policy_head", "checkpoint": args.head,
                      "sha256": hashlib.sha256(Path(args.head).read_bytes()).hexdigest()}
    keys = ("states", "actions", "next_states", "rewards", "dones", "successes",
            "state_masks", "next_state_masks", "task_ids", "episode_ids", "contact_flags",
            "next_contact_flags", "contact_valid", "next_contact_valid")
    chunks = {k: [] for k in keys}
    records, uids = [], []
    goal_spec = None
    try:
        inits = env.load_inits(task) if args.init_dir else []
        if args.init_dir and (not inits or args.init_offset + n_ep > len(inits)):
            raise ValueError("Not enough distinct inits; reduce episodes or change init-offset")
        if not args.init_dir:
            print("[collect] seed-only dynamics pilot, not a Pro score", flush=True)
        for ep in range(n_ep):
            index, seed = args.init_offset + ep, args.seed + args.init_offset + ep
            init = inits[index] if inits else None
            env.set_init_state(init, apply_now=False)
            obs = env.reset(task, seed=seed)
            env_spec = env.world_state_goal_spec()
            if calibration and physical_goal_spec(calibration["goal_spec"]) != physical_goal_spec(env_spec):
                raise ValueError("Calibration goal binding differs from BDDL source/target")
            spec = dict(env_spec)
            if calibration and "goal_representation" in calibration["goal_spec"]:
                spec["goal_representation"] = calibration["goal_spec"]["goal_representation"]
            if goal_spec is not None and spec != goal_spec:
                raise ValueError("Goal binding changed within shard")
            goal_spec = spec
            if head is not None and head_meta.get("goal_spec") != spec:
                raise ValueError("Head goal binding differs from simulator task")
            uid = episode_uid(bddl.read_bytes(), init, seed, env_spec)
            if uid in uids:
                raise ValueError("Repeated task/init case; change init-offset")
            uids.append(uid)
            state, mask = env.world_state()
            if not np.all(mask):
                raise ValueError("All 13 state coordinates must be readable")
            contact, valid = env.world_state_contact()
            success = truncated = False
            steps = 0
            previous_action = np.zeros(7, np.float32)
            for t in range(args.max_steps):
                if args.random or rng.random() < args.epsilon:
                    action = choose_actions(None, None, counts, rng, True)
                elif head is not None:
                    import torch
                    from mbrl_jev import action_features
                    dev = next(head.parameters()).device
                    history_mode = head_meta.get("history_mode", "none")
                    policy_input = (state if history_mode == "none" else
                                    np.concatenate([state, previous_action]))
                    if history_mode not in ("none", "prev_action"):
                        raise ValueError("Unknown PolicyHead history_mode")
                    with torch.no_grad():
                        ax, gr = head(torch.as_tensor(policy_input, dtype=torch.float32, device=dev)[None])
                    action = np.r_[ax.argmax(-1)[0].cpu().numpy(), int(gr.argmax(-1)[0])].astype(np.int64)
                else:
                    from rl_common import counts7_of, rows_for_obs
                    batch = model.prepare(rows_for_obs(obs, env.questions))
                    if counts7_of(batch, 1) != counts:
                        raise ValueError("Question option counts differ from scheme")
                    action = choose_actions(model, batch, counts, rng, False)
                if head is not None and head_meta.get("history_mode", "none") == "prev_action":
                    from mbrl_jev import action_features
                    previous_action = action_features(action, reps, horizon)
                from rl_common import to_env_action
                obs, reward, done, info = env.step(to_env_action(action, counts))
                nxt, next_mask = env.world_state()
                if not np.all(next_mask):
                    raise ValueError("State coordinate became unavailable")
                nc, nv = env.world_state_contact()
                values = (state, action, nxt, float(reward), bool(done), bool(info.get("success")),
                          mask, next_mask, 0, ep, contact, nc, valid, nv)
                for key, value in zip(keys, values):
                    chunks[key].append(value)
                state, mask, contact, valid = nxt, next_mask, nc, nv
                steps, success, truncated = t + 1, bool(info.get("success")), bool(info.get("truncated", False))
                if done:
                    break
            records.append({"episode": ep, "uid": uid, "task": task, "init_idx": index if inits else None,
                            "seed": seed, "steps": steps, "success": success, "truncated": truncated})
            print(f"[collect] {ep+1}/{n_ep} steps={steps} success={success}", flush=True)
    finally:
        env.close()
    bools = {"dones", "successes", "contact_flags", "next_contact_flags", "contact_valid", "next_contact_valid"}
    ints = {"actions", "task_ids", "episode_ids"}
    data = {k: np.asarray(v, dtype=bool if k in bools else np.int64 if k in ints else np.float32)
            for k, v in chunks.items()}
    es = np.asarray([r["success"] for r in records], bool)
    data.update(episode_success=es, episode_truncated=np.asarray([r["truncated"] for r in records], bool),
                episode_steps=np.asarray([r["steps"] for r in records], np.int64),
                episode_task=np.zeros(n_ep, np.int64), episode_uids=np.asarray(uids),
                episode_success_of_transition=es[data["episode_ids"]], tasks=np.asarray([task]),
                schema_version=np.int64(3), scheme_fp=np.str_(fp), state_contract=np.str_(STATE_CONTRACT),
                data_source=np.str_("libero"), goal_specs_json=np.str_(json.dumps({task: goal_spec}, sort_keys=True)))
    calibration_uids = calibration.get("calibration_episode_uids", []) if calibration else []
    if set(uids) & set(calibration_uids):
        raise ValueError("Calibration and dynamics datasets reuse initial cases; change init-offset")
    data["calibration_episode_uids"] = np.asarray(sorted(set(calibration_uids)), dtype=str)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    meta = {"schema_version": 3, "state_contract": STATE_CONTRACT, "goal_specs": {task: goal_spec},
            "data_source": "libero", "policy": provenance, "epsilon": args.epsilon,
            "scheme": args.scheme, "scheme_fp": fp, "horizon": horizon,
            "episodes": n_ep, "transitions": len(data["states"]), "max_steps": args.max_steps,
            "init_dir": args.init_dir, "init_offset": args.init_offset, "episode_records": records}
    meta["goal_calibration"] = args.goal_calibration
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[collect] saved {out}: {n_ep} unique cases, {len(data['states'])} transitions")


if __name__ == "__main__":
    main()

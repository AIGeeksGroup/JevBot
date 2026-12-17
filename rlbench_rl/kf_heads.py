"""Keyframe heads for JevBot-KF.

FlatHead (kf_train default): one linear layer -> 8 independent segments (x, y, z, rx, ry, rz, open, ignore).
Independent x / y / z classifiers can mix modes: when a task has several valid targets (stack_blocks, place_cups,
stack_cups), the argmax of x can come from one object and the argmax of y from another, and the keyframe lands
between them.

JointPosHead: position is predicted jointly, coarse-to-fine:
  coarse: one class per cell of a C x C x C grid over the scene bounds (C^3 classes);
  fine:   per axis, the bin inside the chosen cell (F = NPOS / C bins), conditioned on the cell through an additive
          per-cell bias (teacher-forced with the true cell during training, the argmax cell at inference).
Rotation, open and ignore keep the flat segments. Both heads map to the same 8 class indices (kf_common), so
encode/decode, the simulator and the evaluation are unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rlbench_rl import kf_common as kf


class FlatHead(nn.Linear):
    kind = "flat"

    def __init__(self, hidden: int):
        super().__init__(hidden, kf.N_OUT)

    def predict(self, h):
        logits = self(h)
        return torch.stack([s.argmax(-1) for s in kf.split_logits(logits)], 1)


class JointPosHead(nn.Module):
    kind = "joint"

    def __init__(self, hidden: int, cells: int = 20):
        super().__init__()
        assert kf.NPOS % cells == 0, (kf.NPOS, cells)
        self.C, self.F = cells, kf.NPOS // cells
        self.coarse = nn.Linear(hidden, self.C ** 3)
        self.fine = nn.Linear(hidden, 3 * self.F)
        self.fine_bias = nn.Embedding(self.C ** 3, 3 * self.F)  # cell-conditioned offset of the fine logits
        self.rest = nn.Linear(hidden, 3 * kf.NROT + 4)  # rx, ry, rz, open(2), ignore(2)
        nn.init.zeros_(self.fine_bias.weight)

    # ---- class index helpers ----
    def cell_of(self, pos_bins):  # [B, 3] position bins (0..NPOS-1) -> cell id and fine bins
        c = pos_bins // self.F
        return (c[:, 0] * self.C + c[:, 1]) * self.C + c[:, 2], pos_bins % self.F

    def bins_of(self, cell, fine):  # inverse of cell_of
        cz = cell % self.C
        cy = (cell // self.C) % self.C
        cx = cell // (self.C * self.C)
        return torch.stack([cx, cy, cz], 1) * self.F + fine

    def rest_segments(self, h):
        r = self.rest(h)
        n = kf.NROT
        return [r[:, 0:n], r[:, n:2 * n], r[:, 2 * n:3 * n], r[:, 3 * n:3 * n + 2], r[:, 3 * n + 2:3 * n + 4]]

    def fine_segments(self, h, cell):
        f = self.fine(h) + self.fine_bias(cell)
        return [f[:, i * self.F:(i + 1) * self.F] for i in range(3)]

    # ---- training ----
    def loss(self, h, target, label_smoothing=0.05):
        """target: [B, 8] class indices. Returns (loss, predicted classes with the argmax cell)."""
        cell, fine = self.cell_of(target[:, :3])
        lc = self.coarse(h)
        loss = F.cross_entropy(lc, cell, label_smoothing=label_smoothing)
        for i, s in enumerate(self.fine_segments(h, cell)):  # teacher-forced cell
            loss = loss + F.cross_entropy(s, fine[:, i], label_smoothing=label_smoothing)
        for i, s in enumerate(self.rest_segments(h)):
            loss = loss + F.cross_entropy(s, target[:, 3 + i], label_smoothing=label_smoothing if i < 3 else 0.0)
        with torch.no_grad():
            pred = self.predict(h)
        return loss, pred

    # ---- inference ----
    def predict(self, h):
        cell = self.coarse(h).argmax(-1)
        fine = torch.stack([s.argmax(-1) for s in self.fine_segments(h, cell)], 1)
        rest = torch.stack([s.argmax(-1) for s in self.rest_segments(h)], 1)
        return torch.cat([self.bins_of(cell, fine), rest], 1)


def build(kind: str, hidden: int, cells: int = 20):
    return JointPosHead(hidden, cells) if kind == "joint" else FlatHead(hidden)


def init_rest_from_flat(joint: JointPosHead, flat_state: dict):
    """Copy the rotation / open / ignore rows of a trained flat head into a new joint head."""
    w, b = flat_state["weight"], flat_state["bias"]
    s, e = int(kf.OFFSETS[3]), int(kf.OFFSETS[-1])
    with torch.no_grad():
        joint.rest.weight.copy_(w[s:e].to(joint.rest.weight))
        joint.rest.bias.copy_(b[s:e].to(joint.rest.bias))


# ---------------- policy sampling / log-probabilities for RL (kf_grpo) ----------------
def _masked(logits, temperature, topk):
    z = logits / temperature
    if topk and topk < logits.shape[1]:
        thr = logits.detach().topk(topk, dim=1).values[:, -1:]
        z = z.masked_fill(logits.detach() < thr, float("-inf"))
    return z


def _seg_logp(logits, idx, temperature, topk):
    return F.log_softmax(_masked(logits, temperature, topk), -1).gather(1, idx[:, None])[:, 0]


def _seg_sample(logits, temperature, topk, gen):
    p = F.softmax(_masked(logits, temperature, topk), -1)
    return torch.multinomial(p, 1, generator=gen)[:, 0]


def _segments(head, h, cell=None):
    """(position segments or None, rest segments) for either head type."""
    if isinstance(head, JointPosHead):
        return None, head.rest_segments(h)
    segs = kf.split_logits(head(h))
    return segs[:3], segs[3:]


def policy_sample(head, h, temperature, topk, gen):
    """Sample keyframes [B, 8] and their log-probabilities [B] under softmax(logits / T) with per-segment top-k.
    Joint head: cell ~ p(cell), then each fine bin ~ p(fine | cell); flat head: each segment independently."""
    pos_segs, rest = _segments(head, h)
    if isinstance(head, JointPosHead):
        lc = head.coarse(h)
        cell = _seg_sample(lc, temperature, topk, gen)
        lp = _seg_logp(lc, cell, temperature, topk)
        fine = []
        for s in head.fine_segments(h, cell):
            f = _seg_sample(s, temperature, topk, gen)
            lp = lp + _seg_logp(s, f, temperature, topk)
            fine.append(f)
        pos = head.bins_of(cell, torch.stack(fine, 1))
    else:
        lp = 0
        cols = []
        for s in pos_segs:
            c = _seg_sample(s, temperature, topk, gen)
            lp = lp + _seg_logp(s, c, temperature, topk)
            cols.append(c)
        pos = torch.stack(cols, 1)
    rc = []
    for s in rest:
        c = _seg_sample(s, temperature, topk, gen)
        lp = lp + _seg_logp(s, c, temperature, topk)
        rc.append(c)
    return torch.cat([pos, torch.stack(rc, 1)], 1), lp


def policy_logp(head, h, classes, temperature, topk):
    """log-probability [B] of given keyframes [B, 8] under the same sampling policy (differentiable)."""
    pos_segs, rest = _segments(head, h)
    if isinstance(head, JointPosHead):
        cell, fine = head.cell_of(classes[:, :3])
        lp = _seg_logp(head.coarse(h), cell, temperature, topk)
        for i, s in enumerate(head.fine_segments(h, cell)):
            lp = lp + _seg_logp(s, fine[:, i], temperature, topk)
    else:
        lp = sum(_seg_logp(s, classes[:, i], temperature, topk) for i, s in enumerate(pos_segs))
    for i, s in enumerate(rest):
        lp = lp + _seg_logp(s, classes[:, 3 + i], temperature, topk)
    return lp.clamp(min=-50.0)  # a class that left the top-k after an earlier PPO step: ratio ~0, no NaN

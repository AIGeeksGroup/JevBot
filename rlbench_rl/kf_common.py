"""JevBot-KF: next-keyframe actions for RLBench, executed by the RLBench motion planner.

An action is the next keyframe (PerAct's keypoints: gripper changes and arm stops), discretised into 8 classes:
  x, y, z    : NPOS bins over PerAct's scene bounds (1 cm at 100 bins)
  rx, ry, rz : NROT bins of xyz Euler angles over [-180, 180) degrees (5 degrees at 72 bins)
  open       : gripper open (1) or closed (0) after the move
  ignore     : plan the move ignoring collisions (1) or not (0)
The policy head reads the backbone's last hidden state; one cross-entropy per segment.
"""

from __future__ import annotations

import os

import numpy as np
from scipy.spatial.transform import Rotation

SCENE_BOUNDS = np.array([-0.3, -0.5, 0.6, 0.7, 0.5, 1.6])  # PerAct: x0, y0, z0, x1, y1, z1 (metres)
# bins per position axis / per Euler angle; JEVBOT_KF_BINS="200x144" gives 0.5 cm / 2.5 degrees
NPOS, NROT = (int(v) for v in os.environ.get("JEVBOT_KF_BINS", "100x72").replace(",", "x").split("x"))
SEGMENTS = (NPOS, NPOS, NPOS, NROT, NROT, NROT, 2, 2)
OFFSETS = np.concatenate([[0], np.cumsum(SEGMENTS)]).astype(int)
N_OUT = int(OFFSETS[-1])
MAX_KEYFRAMES = 25  # PerAct's episode length in keyframes

QUESTION = {
    "type": "noul",
    "instructions": ("Plan the robot's next keyframe for the instruction: where the gripper tip should move next "
                     "(position and orientation), whether the gripper is open after the move, and whether the motion "
                     "may ignore collisions."),
}


def encode(pose7, open_: float, ignore: float) -> list[int]:
    """[x, y, z, qx, qy, qz, qw], gripper open, ignore-collisions -> 8 class indices."""
    lo, hi = SCENE_BOUNDS[:3], SCENE_BOUNDS[3:]
    pos = np.clip(((np.asarray(pose7[:3]) - lo) / (hi - lo) * NPOS).astype(int), 0, NPOS - 1)
    q = np.asarray(pose7[3:], dtype=float)
    q = q / np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    deg = Rotation.from_quat(q).as_euler("xyz", degrees=True)
    rot = (np.floor((deg + 180.0) / (360.0 / NROT)).astype(int)) % NROT
    return [int(v) for v in pos] + [int(v) for v in rot] + [int(open_ > 0.5), int(ignore > 0.5)]


def decode(classes) -> tuple[np.ndarray, float, bool]:
    """8 class indices -> (pose7 at bin centres, gripper open, ignore-collisions)."""
    c = [int(v) for v in classes]
    lo, hi = SCENE_BOUNDS[:3], SCENE_BOUNDS[3:]
    pos = lo + (np.array(c[:3]) + 0.5) / NPOS * (hi - lo)
    deg = (np.array(c[3:6]) + 0.5) * (360.0 / NROT) - 180.0
    quat = Rotation.from_euler("xyz", deg, degrees=True).as_quat()
    return np.concatenate([pos, quat]), float(c[6]), bool(c[7])


def split_logits(logits):
    """[..., N_OUT] -> list of 8 per-segment logit slices."""
    return [logits[..., OFFSETS[i]:OFFSETS[i + 1]] for i in range(len(SEGMENTS))]


def argmax_classes(logits) -> list[list[int]]:
    """numpy [B, N_OUT] -> per row the 8 argmax class indices."""
    return [[int(np.argmax(seg[b])) for seg in split_logits(logits)] for b in range(logits.shape[0])]


def sample_classes(logits, temperature: float, rng) -> list[int]:
    """numpy [N_OUT] -> 8 class indices sampled per segment from softmax(logits / temperature)."""
    out = []
    for seg in split_logits(logits):
        z = (seg - seg.max()) / temperature
        p = np.exp(z)
        out.append(int(rng.choice(len(p), p=p / p.sum())))
    return out


def sample_with_logp(logits, temperature: float, rng, topk: int = 0) -> tuple[list[int], float]:
    """numpy [N_OUT] -> (8 class indices, log-probability of the keyframe). Each segment is sampled from
    softmax(logits / temperature) restricted to its top-k logits (ties at the k-th value kept; topk=0: all)."""
    cls, lp = [], 0.0
    for seg in split_logits(logits):
        z = seg / temperature
        if topk and topk < len(seg):
            thr = np.partition(seg, -topk)[-topk]
            z = np.where(seg >= thr, z, -np.inf)
        z = z - z.max()
        p = np.exp(z)
        p = p / p.sum()
        c = int(rng.choice(len(p), p=p))
        cls.append(c)
        lp += float(np.log(p[c]))
    return cls, lp


def state(instruction: str, robot: dict, k: int, history: list[list[int]]) -> dict:
    """Model-visible state: instruction, current gripper state, keyframe index, the last keyframes taken."""
    return {
        "instruction": instruction,
        "gripper": {"x_cm": round(robot["x_cm"], 1), "y_cm": round(robot["y_cm"], 1), "z_cm": round(robot["z_cm"], 1),
                    "roll_rad": round(robot["roll_rad"], 3), "pitch_rad": round(robot["pitch_rad"], 3),
                    "yaw_rad": round(robot["yaw_rad"], 3), "width_cm": round(robot["gripper_width_cm"], 2)},
        "keyframe_index": k,
        "previous_keyframes": [{"pos_bins": h[:3], "rot_bins": h[3:6], "open": h[6]} for h in history[-3:]],
    }


def request(instruction: str, reply: dict, k: int, history: list[list[int]]) -> dict:
    return {"state": state(instruction, reply["robot"], k, history), "question": QUESTION,
            "images": list(reply["images"])}

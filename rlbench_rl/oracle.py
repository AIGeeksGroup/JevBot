"""Scripted expert for the choice-only protocol, built from an RLBench live demo.

The demo (RLBench's own waypoint planner) gives a dense tip trajectory. We keep
  - keyframes (PerAct's keypoint discovery: gripper changes and arm stops), each a pose plus a gripper state;
  - sparse path points between them (every DENSE_CM of tip travel or DENSE_RAD of rotation), so the expert
    follows the demo path instead of cutting straight through objects.
At every state the expert picks the option that brings the tip closest to the current target, using exactly the
pose arithmetic of sim_worker.step (add the option's change to the tip position and xyz Euler angles). When the
target is reached it sets the gripper to the target's state and moves on.

No simulator imports here: sim_worker owns the scene and calls these functions with plain arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from robot_use import protocol

ROT_WEIGHT_CM = 10.0  # 1 rad of orientation error counts like 10 cm of position error
KEY_TOL = (0.8, 0.06)  # cm, rad: a keyframe is reached
PATH_TOL = (3.0, 0.30)  # cm, rad: a path point is reached
MIN_GAIN = 0.2  # an option must cut the error by this much (cm-equivalent), else the target counts as reached
DENSE_CM = 6.0
DENSE_RAD = 0.35
MAX_STEPS = {True: 40, False: 15}  # steps spent on one keyframe / path point before giving up on it

ARM_FIELDS = ("x_cm", "y_cm", "z_cm", "roll_rad", "pitch_rad", "yaw_rad")
KEYS = list(protocol.CODEBOOK)
MOVES = [k for k in KEYS if any(getattr(protocol.decode(k), f) != 0.0 for f in ARM_FIELDS)]
GRIP_OPEN = next(k for k in KEYS if protocol.decode(k).gripper_width_cm > 0)
GRIP_CLOSE = next(k for k in KEYS if protocol.decode(k).gripper_width_cm < 0)
HOLD = next(k for k in KEYS if all(getattr(protocol.decode(k), f) == 0.0 for f in ARM_FIELDS + ("gripper_width_cm",)))


def apply_delta(pose: np.ndarray, delta: protocol.PoseDelta) -> np.ndarray:
    """Tip pose [x, y, z (m), qx, qy, qz, qw] after one option; identical to sim_worker.step."""
    x, y, z, qx, qy, qz, qw = pose
    euler = Rotation.from_quat([qx, qy, qz, qw]).as_euler("xyz")
    euler = euler + np.array([delta.roll_rad, delta.pitch_rad, delta.yaw_rad])
    quat = Rotation.from_euler("xyz", euler).as_quat()
    return np.concatenate([[x + delta.x_cm / 100, y + delta.y_cm / 100, z + delta.z_cm / 100], quat])


def pose_error(pose: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """(position error in cm, rotation angle in rad)."""
    pos = float(np.linalg.norm((np.asarray(pose[:3]) - np.asarray(target[:3])) * 100.0))
    dot = abs(float(np.dot(pose[3:] / np.linalg.norm(pose[3:]), target[3:] / np.linalg.norm(target[3:]))))
    return pos, 2.0 * float(np.arccos(min(1.0, dot)))


def score(pose, target) -> float:
    p, r = pose_error(pose, target)
    return p + ROT_WEIGHT_CM * r


def keypoint_discovery(open_states, velocities, delta: float = 0.1) -> list[int]:
    """PerAct's keyframe rule (gripper changes, arm stops, last frame)."""
    n = len(open_states)

    def stopped_at(i, buffer):
        next_is_not_final = i == n - 2
        no_change = (i < n - 2 and open_states[i] == open_states[i + 1] and open_states[i] == open_states[i - 1]
                     and open_states[i - 2] == open_states[i - 1])
        small = np.allclose(velocities[i], 0, atol=delta)
        return buffer <= 0 and small and (not next_is_not_final) and no_change

    keys, prev, buffer = [], open_states[0], 0
    for i in range(n):
        s = stopped_at(i, buffer)
        buffer = 4 if s else buffer - 1
        if i != 0 and (open_states[i] != prev or i == n - 1 or s):
            keys.append(i)
        prev = open_states[i]
    if len(keys) > 1 and keys[-1] - 1 == keys[-2]:
        keys.pop(-2)
    return keys


@dataclass
class Target:
    pose: np.ndarray  # metres + quaternion xyzw
    open: float  # gripper state after this target (1 open, 0 closed)
    key: bool
    index: int  # demo frame


def build_targets(poses, open_states, velocities) -> list[Target]:
    poses = [np.asarray(p, dtype=float) for p in poses]
    keys = set(keypoint_discovery(open_states, velocities))
    targets: list[Target] = []
    last = poses[0]
    for i in range(1, len(poses)):
        p, r = pose_error(poses[i], last)
        if i in keys or p >= DENSE_CM or r >= DENSE_RAD:
            targets.append(Target(poses[i], float(open_states[i]), i in keys, i))
            last = poses[i]
    return targets


@dataclass
class Expert:
    targets: list[Target]
    initial_open: float
    k: int = 0
    banned: set = field(default_factory=set)  # options that failed to plan at the current target
    steps: int = 0  # options spent on the current target
    skipped: int = 0

    def expected_open(self) -> float:
        return self.targets[self.k - 1].open if self.k > 0 else self.initial_open

    def choose(self, pose: np.ndarray, is_open: float) -> tuple[str, dict]:
        """Best option for the current state; advances through reached targets."""
        while self.k < len(self.targets):
            tgt = self.targets[self.k]
            p, r = pose_error(pose, tgt.pose)
            tol = KEY_TOL if tgt.key else PATH_TOL
            here = score(pose, tgt.pose)
            best, best_s = None, here
            if self.steps >= MAX_STEPS[tgt.key]:  # stuck or oscillating: give up on this target
                self.skipped += 1
            elif not (p <= tol[0] and r <= tol[1]):
                for opt in MOVES:
                    if opt in self.banned:
                        continue
                    s = score(apply_delta(pose, protocol.decode(opt)), tgt.pose)
                    if s < best_s:
                        best, best_s = opt, s
            if best is not None and here - best_s >= MIN_GAIN:
                self.steps += 1
                if is_open != self.expected_open():  # on the way, gripper in the wrong state: fix it first
                    return (GRIP_OPEN if self.expected_open() > 0.5 else GRIP_CLOSE), {"k": self.k, "why": "fix_grip"}
                return best, {"k": self.k, "why": "move", "err_cm": p, "err_rad": r}
            # reached (or as close as the option grid allows)
            if tgt.open != is_open:
                return (GRIP_OPEN if tgt.open > 0.5 else GRIP_CLOSE), {"k": self.k, "why": "grip"}
            self.k += 1
            self.banned = set()
            self.steps = 0
        return HOLD, {"k": self.k, "why": "done"}

    def ban(self, option: str):
        self.banned.add(option)

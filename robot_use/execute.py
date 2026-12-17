"""Run one atomic change until the arm is at rest, or until it is blocked.

The model never calls this with a skill name. It calls with a pose change.
Step size, stall count, and the step budget belong to the controller. They
are not options in the choice set.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from robot_use.plant import Plant
from robot_use.protocol import PoseDelta, RobotState


@dataclass(frozen=True)
class ExecutionResult:
    status: str  # reached | blocked | budget
    commands: int
    pose: RobotState


def _clip(components: tuple[float, ...], limit: float) -> tuple[float, ...]:
    norm = math.sqrt(sum(value * value for value in components))
    if norm <= limit or norm == 0.0:
        return components
    scale = limit / norm
    return tuple(value * scale for value in components)


def step_toward(
    now: RobotState,
    goal: RobotState,
    *,
    trans_cm: float,
    rot_rad: float,
    grip_cm: float,
) -> PoseDelta:
    trans = _clip(
        (goal.x_cm - now.x_cm, goal.y_cm - now.y_cm, goal.z_cm - now.z_cm),
        trans_cm,
    )
    rot = _clip(
        (
            goal.roll_rad - now.roll_rad,
            goal.pitch_rad - now.pitch_rad,
            goal.yaw_rad - now.yaw_rad,
        ),
        rot_rad,
    )
    grip = goal.gripper_width_cm - now.gripper_width_cm
    if abs(grip) > grip_cm:
        grip = math.copysign(grip_cm, grip)
    return PoseDelta(trans[0], trans[1], trans[2], rot[0], rot[1], rot[2], grip)


def _reached(now: RobotState, goal: RobotState, pos_tol: float, rot_tol: float, grip_tol: float) -> bool:
    pos = math.sqrt(
        (goal.x_cm - now.x_cm) ** 2
        + (goal.y_cm - now.y_cm) ** 2
        + (goal.z_cm - now.z_cm) ** 2
    )
    rot = math.sqrt(
        (goal.roll_rad - now.roll_rad) ** 2
        + (goal.pitch_rad - now.pitch_rad) ** 2
        + (goal.yaw_rad - now.yaw_rad) ** 2
    )
    grip = abs(goal.gripper_width_cm - now.gripper_width_cm)
    return pos <= pos_tol and rot <= rot_tol and grip <= grip_tol


def _gap(now: RobotState, goal: RobotState) -> float:
    return (
        abs(goal.x_cm - now.x_cm)
        + abs(goal.y_cm - now.y_cm)
        + abs(goal.z_cm - now.z_cm)
        + 10.0 * (
            abs(goal.roll_rad - now.roll_rad)
            + abs(goal.pitch_rad - now.pitch_rad)
            + abs(goal.yaw_rad - now.yaw_rad)
        )
        + abs(goal.gripper_width_cm - now.gripper_width_cm)
    )


def execute(
    plant: Plant,
    delta: PoseDelta,
    *,
    pos_tol_cm: float = 0.25,
    rot_tol_rad: float = 0.02,
    grip_tol_cm: float = 0.25,
    max_commands: int = 40,
    stall_commands: int = 3,
    trans_cm: float = 2.0,
    rot_rad: float = 0.2,
    grip_cm: float = 4.0,
) -> ExecutionResult:
    """Move ``plant`` by ``delta``. Stop on rest at the pose, on a stall, or on the budget."""
    goal = plant.measure().moved_by(delta)
    stall = 0
    commands = 0
    while True:
        now = plant.measure()
        arrived = _reached(now, goal, pos_tol_cm, rot_tol_rad, grip_tol_cm)
        if arrived and plant.at_rest():
            return ExecutionResult("reached", commands, now)
        if commands >= max_commands:
            return ExecutionResult("budget", commands, now)
        step = (
            PoseDelta()
            if arrived
            else step_toward(now, goal, trans_cm=trans_cm, rot_rad=rot_rad, grip_cm=grip_cm)
        )
        before = _gap(now, goal)
        plant.command(step)
        commands += 1
        if arrived:
            continue
        after = _gap(plant.measure(), goal)
        if after >= before - 1e-6:
            stall += 1
            if stall >= stall_commands:
                return ExecutionResult("blocked", commands, plant.measure())
        else:
            stall = 0

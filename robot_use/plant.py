"""Reference plant for the execution contract.

A plant reports the measured pose, accepts one control increment, and says
whether the arm is at rest. It does not score the task. The kinematic plant
integrates named quantities directly so the protocol can be tested without a
simulator. A real robot replaces it with its own controller; it does not
change the choice set.
"""

from __future__ import annotations

from typing import Protocol

from robot_use.protocol import PoseDelta, RobotState


class Plant(Protocol):
    def measure(self) -> RobotState:
        """Current pose. No object or goal fields."""

    def at_rest(self) -> bool:
        """True when the arm has stopped."""

    def command(self, step: PoseDelta) -> None:
        """Apply one control increment. The plant may move less if blocked."""

    def current_images(self) -> tuple[str, ...]:
        """Camera paths or tokens for the next observation."""


class KinematicPlant:
    """Integrates pose changes. Optional ``z_min_cm`` blocks downward motion."""

    def __init__(
        self,
        state: RobotState | None = None,
        *,
        z_min_cm: float | None = None,
        images: tuple[str, ...] = (),
    ):
        self.state = state if state is not None else RobotState()
        self.z_min_cm = z_min_cm
        self.images = images
        self.resting = True

    def measure(self) -> RobotState:
        return self.state

    def at_rest(self) -> bool:
        return self.resting

    def current_images(self) -> tuple[str, ...]:
        return self.images

    def command(self, step: PoseDelta) -> None:
        nxt = self.state.moved_by(step)
        if self.z_min_cm is not None and nxt.z_cm < self.z_min_cm:
            nxt = RobotState(
                nxt.x_cm, nxt.y_cm, self.z_min_cm,
                nxt.roll_rad, nxt.pitch_rad, nxt.yaw_rad, nxt.gripper_width_cm,
            )
        self.state = nxt
        self.resting = True

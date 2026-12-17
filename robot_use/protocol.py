"""Choice-only robot-use protocol.

One round is one native Choice. The option is a change of a single named
quantity (centimeters or radians), in the same shape as a robot-use action
JSON. A controller outside the model applies that change and stops when the
arm is at rest on the new pose, or where it is blocked. The next round sees
the measured pose and the cameras.

The choice set cannot name a skill, a grasp, or an object. A full JSON may
change several quantities at once; this module's codebook does not. That
split keeps the published decision contract: the model returns an option
code, not free text.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

MAX_OPTIONS = 255
TRANSLATION_CM = (1.0, 2.0, 5.0, 10.0)
ROTATION_RAD = (0.05, 0.15, 0.40)
GRIPPER_WIDTH_CM = 8.0
HISTORY = 3
CONTRACT = "choice-v1"

_ARM_FIELDS = (
    ("x", "x_cm", "cm"),
    ("y", "y_cm", "cm"),
    ("z", "z_cm", "cm"),
    ("roll", "roll_rad", "rad"),
    ("pitch", "pitch_rad", "rad"),
    ("yaw", "yaw_rad", "rad"),
)
_LEAK_PARTS = (
    "object", "obj_pos", "goal", "success", "contact", "align", "predicate",
    "reward", "target", "bbox", "mask", "segment", "skill", "planner",
)
_REASONING_PARTS = ("reasoning", "thought", "chain_of_thought")

QUESTION_INSTRUCTIONS = (
    "Choose the next change of one robot quantity. Lengths are centimeters "
    "and angles are radians. A controller applies the change and stops when "
    "the arm is at rest on the new pose, or where it is blocked short of that "
    "pose. You then receive a new camera image and the measured pose. The "
    "measured numbers are the current pose, not a command. The episode ends "
    "on its own when the task is done.\n"
    "Frame: +x forward, +y to the robot's left, +z up.\n"
    "Cameras, when images are attached: agentview is fixed, the base is at "
    "the top of the image, +x points toward the bottom and +y toward the left; "
    "the wrist camera looks along the gripper."
)


class ProtocolError(ValueError):
    pass


class InvalidAction(ProtocolError):
    pass


class LeakError(ProtocolError):
    pass


class ContractError(ProtocolError):
    pass


@dataclass(frozen=True)
class PoseDelta:
    """A change of the arm pose and the gripper width. Units: cm and radians."""

    x_cm: float = 0.0
    y_cm: float = 0.0
    z_cm: float = 0.0
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    yaw_rad: float = 0.0
    gripper_width_cm: float = 0.0

    def as_change(self) -> dict:
        return {
            "arm": {
                "x": self.x_cm,
                "y": self.y_cm,
                "z": self.z_cm,
                "roll": self.roll_rad,
                "pitch": self.pitch_rad,
                "yaw": self.yaw_rad,
            },
            "gripper": {"width": self.gripper_width_cm},
        }

    def changed_fields(self) -> tuple[str, ...]:
        names = (
            "x_cm", "y_cm", "z_cm", "roll_rad", "pitch_rad", "yaw_rad",
            "gripper_width_cm",
        )
        return tuple(name for name in names if getattr(self, name) != 0.0)


@dataclass(frozen=True)
class RobotState:
    x_cm: float = 0.0
    y_cm: float = 0.0
    z_cm: float = 0.0
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    yaw_rad: float = 0.0
    gripper_width_cm: float = 0.0

    def moved_by(self, delta: PoseDelta) -> "RobotState":
        return RobotState(
            self.x_cm + delta.x_cm,
            self.y_cm + delta.y_cm,
            self.z_cm + delta.z_cm,
            self.roll_rad + delta.roll_rad,
            self.pitch_rad + delta.pitch_rad,
            self.yaw_rad + delta.yaw_rad,
            self.gripper_width_cm + delta.gripper_width_cm,
        )


def _finite(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ProtocolError(f"non-finite quantity: {value!r}")
    return number


def _tag(magnitude: float, unit: str) -> str:
    if unit == "cm":
        return f"{int(magnitude)}cm"
    return f"{magnitude:.2f}rad".replace(".", "p")


def _build_codebook() -> tuple[dict[str, str], dict[str, PoseDelta]]:
    criteria: dict[str, str] = {}
    deltas: dict[str, PoseDelta] = {}

    def add(key: str, text: str, delta: PoseDelta) -> None:
        if key in criteria:
            raise ProtocolError(f"duplicate option {key}")
        criteria[key] = text
        deltas[key] = delta

    add("hold", "Change every quantity by 0.", PoseDelta())
    for axis, field, unit in _ARM_FIELDS:
        magnitudes = TRANSLATION_CM if unit == "cm" else ROTATION_RAD
        for magnitude in magnitudes:
            for sign, prefix in ((1.0, "p"), (-1.0, "n")):
                amount = sign * magnitude
                key = f"{axis}_{prefix}_{_tag(magnitude, unit)}"
                shown = f"{amount:+.0f} cm" if unit == "cm" else f"{amount:+.2f} rad"
                add(
                    key,
                    f"Change arm {axis} by {shown}. Other quantities stay.",
                    PoseDelta(**{field: amount}),
                )
    add(
        "grip_open",
        f"Change gripper width by +{GRIPPER_WIDTH_CM:.0f} cm. Arm pose stays.",
        PoseDelta(gripper_width_cm=GRIPPER_WIDTH_CM),
    )
    add(
        "grip_close",
        f"Change gripper width by -{GRIPPER_WIDTH_CM:.0f} cm. Arm pose stays.",
        PoseDelta(gripper_width_cm=-GRIPPER_WIDTH_CM),
    )
    if len(criteria) > MAX_OPTIONS:
        raise ProtocolError(f"{len(criteria)} options exceed {MAX_OPTIONS}")
    return criteria, deltas


CODEBOOK, _DELTAS = _build_codebook()


def decode(choice: str) -> PoseDelta:
    try:
        return _DELTAS[choice]
    except KeyError as error:
        raise InvalidAction(f"unknown option {choice!r}") from error


def question() -> dict:
    return {
        "type": "choice",
        "instructions": QUESTION_INSTRUCTIONS,
        # keys only: the key names the change ("x_p_1cm"), and the 45 long descriptions were ~700 of ~1500 tokens/row
        "criteria": {key: None for key in CODEBOOK},
    }


def _walk_keys(node: object, path: list[str], parts: tuple[str, ...], found: list[str]) -> None:
    if isinstance(node, Mapping):
        for key, value in node.items():
            text = str(key).lower()
            if any(part in text for part in parts):
                found.append(".".join([*path, str(key)]))
            _walk_keys(value, [*path, str(key)], parts, found)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _walk_keys(value, [*path, str(index)], parts, found)


def audit_no_leak(state: Mapping) -> None:
    found: list[str] = []
    _walk_keys(state, [], _LEAK_PARTS, found)
    if found:
        raise LeakError("state contains forbidden keys: " + ", ".join(found))


def audit_choice_contract(state: Mapping) -> None:
    found: list[str] = []
    _walk_keys(state, [], _REASONING_PARTS, found)
    if found:
        raise ContractError(
            f"{CONTRACT} state has no reasoning text; found " + ", ".join(found)
        )


def _rounded(value: float) -> float:
    number = round(_finite(value), 4)
    if number == 0:
        return 0.0
    return number


def _rounded_change(delta: PoseDelta) -> dict:
    raw = delta.as_change()
    return {
        "arm": {key: _rounded(value) for key, value in raw["arm"].items()},
        "gripper": {"width": _rounded(raw["gripper"]["width"])},
    }


@dataclass(frozen=True)
class Observation:
    instruction: str
    robot: RobotState
    images: tuple[str, ...] = ()
    recent_changes: tuple[dict, ...] = ()
    round_index: int = 0

    def to_state(self) -> dict:
        state = {
            "instruction": self.instruction,
            "round": self.round_index,
            "measured_arm": {
                "x_cm": _rounded(self.robot.x_cm),
                "y_cm": _rounded(self.robot.y_cm),
                "z_cm": _rounded(self.robot.z_cm),
                "roll_rad": _rounded(self.robot.roll_rad),
                "pitch_rad": _rounded(self.robot.pitch_rad),
                "yaw_rad": _rounded(self.robot.yaw_rad),
            },
            "measured_gripper_width_cm": _rounded(self.robot.gripper_width_cm),
            "recent_changes": [
                {
                    "choice": item["choice"],
                    "change": _rounded_change(decode(item["choice"])),
                }
                for item in self.recent_changes[-HISTORY:]
            ],
        }
        audit_no_leak(state)
        audit_choice_contract(state)
        return state


def model_request(observation: Observation) -> dict:
    """Body for maincode_jev_serve.decide: one question key, ``action``."""
    return {
        "state": observation.to_state(),
        "questions": {"action": question()},
        "images": list(observation.images),
    }


def choice_from_probabilities(probabilities: Sequence[float]) -> str:
    """Map a distribution in codebook order to one option. Ties take the earlier option."""
    keys = list(CODEBOOK)
    if len(probabilities) != len(keys):
        raise InvalidAction(
            f"expected {len(keys)} probabilities, got {len(probabilities)}"
        )
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in probabilities):
        raise InvalidAction("probabilities must be finite numbers")
    index = max(range(len(keys)), key=lambda item: probabilities[item])
    return keys[index]


def choice_from_answer(response: Mapping) -> str:
    """Read ``answers.action.choice`` from a system_one response and reject unknown options."""
    try:
        action = response["answers"]["action"]
        choice = action["choice"]
    except (KeyError, TypeError) as error:
        raise InvalidAction("response has no answers.action.choice") from error
    if not isinstance(choice, str):
        raise InvalidAction("choice must be a string")
    decode(choice)
    probabilities = action.get("probabilities")
    if isinstance(probabilities, Mapping):
        if set(probabilities) != set(CODEBOOK):
            raise InvalidAction("probability keys do not match the codebook")
        best = max(float(value) for value in probabilities.values())
        if float(probabilities[choice]) < best - 1e-7:
            raise InvalidAction("choice is below the maximum probability")
    return choice


def record_change(choice: str) -> dict:
    delta = decode(choice)
    return {"choice": choice, "change": _rounded_change(delta)}

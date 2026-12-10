"""One decision round, then the controller, then the next observation.

``success`` is consulted only here, after a round, and its result is not
written into the model state. An unknown option ends the episode before the
controller moves. Reward is 1 when the environment reports success and 0
otherwise.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from robot_use.execute import ExecutionResult, execute
from robot_use.plant import Plant
from robot_use.protocol import (
    HISTORY,
    InvalidAction,
    Observation,
    decode,
    model_request,
    record_change,
)


@dataclass
class EpisodeResult:
    reward: int
    rounds: int
    end: str  # success | invalid_action | round_limit
    requests: list[dict] = field(default_factory=list)
    statuses: list[str] = field(default_factory=list)


def _synced(observation: Observation, plant: Plant) -> None:
    if plant.measure() != observation.robot:
        raise RuntimeError("plant pose and observation pose differ")
    if plant.current_images() != observation.images:
        raise RuntimeError("plant images and observation images differ")


def run_turn(
    observation: Observation,
    plant: Plant,
    choice: str,
    **execute_kwargs,
) -> tuple[Observation, ExecutionResult]:
    delta = decode(choice)
    result = execute(plant, delta, **execute_kwargs)
    recent = (*observation.recent_changes, record_change(choice))[-HISTORY:]
    nxt = Observation(
        instruction=observation.instruction,
        robot=plant.measure(),
        images=plant.current_images(),
        recent_changes=recent,
        round_index=observation.round_index + 1,
    )
    nxt.to_state()
    return nxt, result


def run_episode(
    observation: Observation,
    plant: Plant,
    choose: Callable[[dict], str],
    success: Callable[[], bool],
    *,
    max_rounds: int = 10,
    execute_kwargs: dict | None = None,
) -> EpisodeResult:
    _synced(observation, plant)
    kwargs = execute_kwargs or {}
    requests: list[dict] = []
    statuses: list[str] = []
    current = observation
    if success():
        return EpisodeResult(1, 0, "success", requests, statuses)
    for _ in range(max_rounds):
        request = model_request(current)
        requests.append(request)
        try:
            choice = choose(request)
            decode(choice)
        except InvalidAction:
            return EpisodeResult(0, len(statuses), "invalid_action", requests, statuses)
        current, result = run_turn(current, plant, choice, **kwargs)
        statuses.append(result.status)
        if success():
            return EpisodeResult(1, len(statuses), "success", requests, statuses)
    return EpisodeResult(0, len(statuses), "round_limit", requests, statuses)

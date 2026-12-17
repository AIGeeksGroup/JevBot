"""Contract tests for the robot-use interface. No simulator and no model weights."""

from __future__ import annotations

import traceback

from robot_use.execute import execute
from robot_use.loop import run_episode, run_turn
from robot_use.plant import KinematicPlant
from robot_use.protocol import (
    CODEBOOK,
    CONTRACT,
    GRIPPER_WIDTH_CM,
    HISTORY,
    MAX_OPTIONS,
    ROTATION_RAD,
    TRANSLATION_CM,
    ContractError,
    InvalidAction,
    LeakError,
    Observation,
    PoseDelta,
    RobotState,
    choice_from_answer,
    choice_from_probabilities,
    decode,
    model_request,
    question,
)

EXPECTED_KEYS = (
    "hold",
    "x_p_1cm", "x_n_1cm", "x_p_2cm", "x_n_2cm", "x_p_5cm", "x_n_5cm", "x_p_10cm", "x_n_10cm",
    "y_p_1cm", "y_n_1cm", "y_p_2cm", "y_n_2cm", "y_p_5cm", "y_n_5cm", "y_p_10cm", "y_n_10cm",
    "z_p_1cm", "z_n_1cm", "z_p_2cm", "z_n_2cm", "z_p_5cm", "z_n_5cm", "z_p_10cm", "z_n_10cm",
    "roll_p_0p05rad", "roll_n_0p05rad", "roll_p_0p15rad", "roll_n_0p15rad", "roll_p_0p40rad", "roll_n_0p40rad",
    "pitch_p_0p05rad", "pitch_n_0p05rad", "pitch_p_0p15rad", "pitch_n_0p15rad", "pitch_p_0p40rad", "pitch_n_0p40rad",
    "yaw_p_0p05rad", "yaw_n_0p05rad", "yaw_p_0p15rad", "yaw_n_0p15rad", "yaw_p_0p40rad", "yaw_n_0p40rad",
    "grip_open", "grip_close",
)


def test_codebook_is_locked_and_within_255() -> None:
    assert CONTRACT == "choice-v1"
    assert tuple(CODEBOOK) == EXPECTED_KEYS
    assert len(CODEBOOK) == 45
    assert len(CODEBOOK) <= MAX_OPTIONS
    assert question()["type"] == "choice"
    assert tuple(question()["criteria"]) == EXPECTED_KEYS
    assert TRANSLATION_CM == (1.0, 2.0, 5.0, 10.0)
    assert ROTATION_RAD == (0.05, 0.15, 0.40)
    assert GRIPPER_WIDTH_CM == 8.0


def test_each_option_changes_one_quantity() -> None:
    assert decode("hold").changed_fields() == ()
    for key in EXPECTED_KEYS:
        fields = decode(key).changed_fields()
        assert len(fields) <= 1, key
        change = decode(key).as_change()
        assert set(change) == {"arm", "gripper"}
        assert set(change["arm"]) == {"x", "y", "z", "roll", "pitch", "yaw"}
    assert decode("z_p_5cm").z_cm == 5.0
    assert decode("yaw_n_0p40rad").yaw_rad == -0.40
    assert decode("grip_open").gripper_width_cm == 8.0
    assert decode("grip_close").gripper_width_cm == -8.0


def test_unknown_option_does_not_move() -> None:
    plant = KinematicPlant(RobotState(z_cm=1.0))
    before = plant.measure()
    try:
        decode("grasp")
    except InvalidAction:
        pass
    else:
        raise AssertionError("grasp must not be an option")
    assert plant.measure() == before


def test_probabilities_follow_codebook_order() -> None:
    probs = [0.0] * len(CODEBOOK)
    probs[EXPECTED_KEYS.index("z_p_2cm")] = 0.4
    probs[EXPECTED_KEYS.index("hold")] = 0.4
    assert choice_from_probabilities(probs) == "hold"
    try:
        choice_from_probabilities([0.0, 1.0])
    except InvalidAction:
        pass
    else:
        raise AssertionError("short distribution must fail")
    try:
        choice_from_probabilities([float("nan")] * len(CODEBOOK))
    except InvalidAction:
        pass
    else:
        raise AssertionError("nan distribution must fail")


def test_answer_choice_must_be_in_the_codebook() -> None:
    probs = {key: 0.0 for key in CODEBOOK}
    probs["z_p_5cm"] = 1.0
    response = {"answers": {"action": {"choice": "z_p_5cm", "probabilities": probs}}}
    assert choice_from_answer(response) == "z_p_5cm"
    tied = {key: 0.0 for key in CODEBOOK}
    tied["hold"] = 0.5
    tied["z_p_2cm"] = 0.5
    assert choice_from_answer({"answers": {"action": {"choice": "z_p_2cm", "probabilities": tied}}}) == "z_p_2cm"
    try:
        choice_from_answer({"answers": {"action": {"choice": "grasp"}}})
    except InvalidAction:
        pass
    else:
        raise AssertionError("an unknown answer must fail")


def test_request_has_one_question_and_no_leak() -> None:
    obs = Observation(
        "pick up the black bowl and place it on the plate",
        RobotState(x_cm=-21.29, z_cm=117.6, gripper_width_cm=3.62),
        images=("agentview.png", "wrist.png"),
    )
    request = model_request(obs)
    assert set(request) == {"state", "questions", "images"}
    assert set(request["questions"]) == {"action"}
    assert request["images"] == ["agentview.png", "wrist.png"]
    state = request["state"]
    assert "success" not in state
    assert "measured_arm" in state
    assert state["measured_arm"]["z_cm"] == 117.6
    blob = str(state).lower()
    for banned in ("obj_pos", "goal", "success", "reasoning"):
        assert banned not in blob


def test_leak_and_reasoning_are_rejected() -> None:
    from robot_use.protocol import audit_choice_contract, audit_no_leak

    try:
        audit_no_leak({"goal_pos": [0, 0, 0]})
    except LeakError:
        pass
    else:
        raise AssertionError("goal key must be rejected")
    try:
        audit_choice_contract({"reasoning": "move left"})
    except ContractError:
        pass
    else:
        raise AssertionError("reasoning text must be rejected in choice-v1")


def test_controller_reaches_a_pose_change() -> None:
    plant = KinematicPlant(RobotState())
    result = execute(plant, decode("z_p_5cm"))
    assert result.status == "reached"
    assert result.commands == 3
    assert plant.measure().z_cm == 5.0
    assert plant.at_rest()


def test_controller_reports_blocked_without_passing_the_wall() -> None:
    plant = KinematicPlant(RobotState(z_cm=1.0), z_min_cm=0.0)
    result = execute(plant, decode("z_n_5cm"))
    assert result.status == "blocked"
    assert plant.measure().z_cm == 0.0


def test_hold_on_a_resting_arm_commands_nothing() -> None:
    plant = KinematicPlant(RobotState(x_cm=1.0))
    result = execute(plant, decode("hold"))
    assert result.status == "reached"
    assert result.commands == 0
    assert plant.measure().x_cm == 1.0


def test_multi_axis_change_is_legal_for_the_controller() -> None:
    plant = KinematicPlant(RobotState())
    delta = PoseDelta(x_cm=2.0, yaw_rad=0.15)
    result = execute(plant, delta)
    assert result.status == "reached"
    assert plant.measure().x_cm == 2.0
    assert abs(plant.measure().yaw_rad - 0.15) < 1e-9


def test_settling_waits_until_rest() -> None:
    class Settling(KinematicPlant):
        def __init__(self):
            super().__init__(RobotState())
            self.resting = False
            self.zeros = 0

        def command(self, step: PoseDelta) -> None:
            self.state = self.state.moved_by(step)
            if step == PoseDelta():
                self.zeros += 1
                self.resting = self.zeros >= 2
            else:
                self.resting = False

    result = execute(Settling(), decode("hold"))
    assert result.status == "reached"
    assert result.commands == 2


def test_frozen_arm_is_blocked() -> None:
    class Frozen(KinematicPlant):
        def command(self, step: PoseDelta) -> None:
            return None

    result = execute(Frozen(RobotState()), decode("x_p_2cm"), stall_commands=3)
    assert result.status == "blocked"
    assert result.commands == 3
    assert result.pose.x_cm == 0.0


def test_episode_reward_stays_out_of_the_request() -> None:
    start = RobotState(z_cm=0.0)
    plant = KinematicPlant(start, images=("cam.png",))
    obs = Observation("lift", start, images=("cam.png",))

    def choose(request: dict) -> str:
        assert "success" not in request["state"]
        assert set(request["questions"]) == {"action"}
        return "z_p_2cm"

    def success() -> bool:
        return plant.measure().z_cm >= 4.0

    episode = run_episode(obs, plant, choose, success, max_rounds=5)
    assert episode.reward == 1
    assert episode.end == "success"
    assert episode.rounds == 2
    assert episode.statuses == ["reached", "reached"]
    assert all("success" not in str(item["state"]) for item in episode.requests)
    assert plant.measure().z_cm == 4.0


def test_invalid_choice_stops_before_motion() -> None:
    start = RobotState(x_cm=3.0)
    plant = KinematicPlant(start)
    obs = Observation("slide", start)

    episode = run_episode(obs, plant, lambda request: "grasp_bowl", lambda: False)
    assert episode.reward == 0
    assert episode.end == "invalid_action"
    assert episode.statuses == []
    assert plant.measure() == start


def test_recent_changes_keep_three_and_drop_execution_status() -> None:
    start = RobotState()
    plant = KinematicPlant(start, images=("frame.png",))
    obs = Observation("nudge", start, images=("frame.png",))
    current = obs
    for key in ("x_p_2cm", "y_p_2cm", "z_p_2cm", "hold"):
        plant.images = (f"after-{key}.png",)
        current, result = run_turn(current, plant, key)
        assert result.status == "reached"
    state = current.to_state()
    assert state["round"] == 4
    assert len(state["recent_changes"]) == HISTORY
    assert [item["choice"] for item in state["recent_changes"]] == [
        "y_p_2cm", "z_p_2cm", "hold",
    ]
    assert "status" not in str(state)
    assert current.images == ("after-hold.png",)


def test_already_successful_episode_asks_nothing() -> None:
    start = RobotState()
    plant = KinematicPlant(start)
    episode = run_episode(
        Observation("done", start), plant, lambda request: "hold", lambda: True,
    )
    assert episode.reward == 1
    assert episode.rounds == 0
    assert episode.requests == []


def test_pose_mismatch_is_refused() -> None:
    try:
        run_episode(
            Observation("task", RobotState(z_cm=1.0)),
            KinematicPlant(RobotState()),
            lambda request: "hold",
            lambda: False,
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("a pose mismatch must not start an episode")


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
        else:
            print(f"OK {fn.__name__}")
    print(f"{len(tests) - failed}/{len(tests)} passed, {len(CODEBOOK)} options, {CONTRACT}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

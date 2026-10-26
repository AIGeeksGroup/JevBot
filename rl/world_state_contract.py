"""Explicit single-relation state semantics for the first LIBERO BPTT experiment.

The last six coordinates are BDDL source body origin and a fixed target anchor,
not obj_of_interest order and not an oracle implementation of task success.
Only one On/In relation is supported. Drawer/compound tasks need a richer state.
"""
from __future__ import annotations

import hashlib
import numpy as np

STATE_CONTRACT = "libero_single_relation_body_anchor_v1"


def single_relation(problem):
    goals = problem.get("goal_state", [])
    if isinstance(goals, (list, tuple)) and goals and isinstance(goals[0], str):
        goals = goals[1:] if goals[0].lower() == "and" else [goals]
    if (not isinstance(goals, (list, tuple)) or len(goals) != 1
            or not isinstance(goals[0], (list, tuple)) or len(goals[0]) != 3):
        raise ValueError("BPTT pilot requires exactly one BDDL On/In goal; select one task")
    pred, obj, target = map(str, goals[0])
    if pred.lower() not in ("on", "in") or obj == target:
        raise ValueError(f"Unsupported BPTT goal: {goals[0]!r}; only one On/In relation is supported")
    return pred.lower(), obj, target


def native_env(wrapper):
    env = wrapper
    for _ in range(5):
        if hasattr(env, "parsed_problem") and hasattr(env, "object_states_dict"):
            return env
        child = getattr(env, "env", None)
        if child is None or child is env:
            break
        env = child
    raise ValueError("LIBERO environment does not expose parsed_problem/object_states_dict")


def position(state):
    pos = np.asarray(state.get_geom_state()["pos"], dtype=np.float64).reshape(-1)
    if pos.shape != (3,) or not np.isfinite(pos).all():
        raise ValueError("BDDL object/site position must be a finite 3-vector")
    return pos.copy()


def bind_goal(wrapper, offset=(0., 0., 0.)):
    env = native_env(wrapper)
    pred, obj, target = single_relation(env.parsed_problem)
    states = env.object_states_dict
    if obj not in states or target not in states:
        raise ValueError(f"Goal entities missing from LIBERO object states: {obj}, {target}")
    if (getattr(states[obj], "object_state_type", None) != "object"
            or getattr(states[obj], "is_fixture", False)):
        raise ValueError("BPTT source must be one movable object body")
    kind = getattr(states[target], "object_state_type", None)
    if kind not in ("object", "site"):
        raise ValueError(f"Unsupported target state type: {kind!r}")
    delta = np.asarray(offset, dtype=np.float64).reshape(-1)
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError("goal offset must be a finite world-coordinate 3-vector in metres")
    anchor = position(states[target])
    spec = {"predicate": pred, "object": obj, "target": target,
            "target_kind": kind, "goal_offset": delta.tolist()}
    return spec, anchor, anchor + delta


def episode_uid(bddl_bytes, init_state, seed, goal_spec):
    """Same BDDL/init is the same case, even if recollected under another policy.

    Explicit init cases deliberately do not become 'new samples' by changing seed.
    This conservative UID also keeps repeated cases out of a held-out split.
    """
    h = hashlib.sha256(bddl_bytes)
    # Changing a shaping offset must not rename the same physical test case.
    if init_state is None:
        h.update(f"seed-only:{int(seed)}".encode())
    else:
        h.update(np.asarray(init_state, dtype="<f8").tobytes())
    return h.hexdigest()

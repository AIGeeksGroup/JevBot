"""Declared Jev API adaptation; this is not a TypeSafe robot benchmark protocol."""
import hashlib
import json
import math
from pathlib import Path

MODEL = "jev-1.13.0"
CONTROL_HZ = 20
TIMESTEP = 0.002
PHYSICS_STEPS = 25
SETTLING_STEPS = 10
TASK_CAPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
FORBIDDEN_KEYS = {"goal_state", "goals", "obj_of_interest", "official_success", "official_goal_status",
                  "goal_status", "correct_source", "correct_target", "task_filename", "bddl_path"}


class InterfaceFault(RuntimeError):
    pass


class PolicyFailure(RuntimeError):
    pass


def atomic_json(path, value):
    import os
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assert_policy_input(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise InterfaceFault("Non-finite policy input")
    if isinstance(value, dict):
        if not all(type(k) is str for k in value):
            raise InterfaceFault("JSON object keys must be strings")
        if FORBIDDEN_KEYS.intersection(value):
            raise InterfaceFault("Evaluator-only key entered policy input")
        for item in value.values():
            assert_policy_input(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            assert_policy_input(item)
    elif type(value) not in (str, int, float, bool, type(None)):
        raise InterfaceFault("Unsupported non-native JSON scalar: " + type(value).__name__)


def native_json(value):
    """Export measured NumPy scalars at the observation boundary, not in HTTP."""
    if isinstance(value, dict):
        return {k:native_json(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [native_json(v) for v in value]
    if type(value) in (str,int,float,bool,type(None)):
        return value
    if type(value).__module__.split('.')[0]=='numpy' and getattr(value,'ndim',0)==0 and callable(getattr(value,'item',None)):
        item=value.item()
        if type(item) is type(value): raise InterfaceFault('NumPy scalar cannot be exported without changing precision')
        return native_json(item)
    raise InterfaceFault('Non-JSON observation type: '+type(value).__name__)


def termination(official_success, whole_finish, control_steps, cap):
    if not isinstance(official_success, bool) or not isinstance(whole_finish, bool):
        raise InterfaceFault("Success and finish must be actual booleans")
    if official_success:
        return "official_success"
    if whole_finish:
        return "premature_finish"
    if control_steps >= cap:
        return "environment_action_limit"
    return None


def step_count(dt):
    n = round(dt / TIMESTEP)
    if n < 1 or abs(n * TIMESTEP - dt) > 1e-9:
        raise InterfaceFault("Control period is not an exact number of physics steps")
    return n


def materialized_regions(declared_names, actual_site_names):
    """BDDL may retain unused regions whose objects were removed in a scene."""
    return sorted(set(declared_names).intersection(actual_site_names))


def subtask_complete(facts):
    return bool(facts['selected_relation_satisfied'] and facts['fingers_open'] and facts['gripper_withdrawn'])


def validate_task(task, task_index, init_index):
    if type(task_index) is not int or type(init_index) is not int or not 0 <= task_index < 80 or not 0 <= init_index < 50:
        raise InterfaceFault("Task/init outside the two-perturbation scope")
    if task["family"] not in TASK_CAPS:
        raise InterfaceFault("Unknown base task family")
    expected = "swap" if task_index < 40 else "task"
    if task["perturbation"] != expected:
        raise InterfaceFault("Task index does not match its perturbation")
    for key in ("bddl", "init_npy"):
        if digest(task[key]) != task[key + "_sha256"]:
            raise InterfaceFault("Frozen official input changed")


def preregister_cases(tasks, seed=20261012):
    import random
    rng = random.Random(seed)
    base = rng.sample(range(40), 3)
    dimensions = [rng.randrange(2) for _ in base]
    if len(set(dimensions)) == 1:
        dimensions[-1] = 1 - dimensions[0]
    cases = []
    for b, d in zip(base, dimensions):
        idx = b + 40 * d
        cases.append({"base_task_index": b, "task_index": idx, "init_index": rng.randrange(50),
                      "dimension": "position" if d == 0 else "task", "family": tasks[idx]["family"],
                      "task_name": tasks[idx]["name"]})
    return {"seed": seed, "method": "random.sample 3 distinct bases; independently draw dimensions, force both if all equal; draw init 0..49",
            "cases": cases, "attempt_limit": 3, "diagnostic_only": True,
            "replacement_or_additional_attempts_authorized": False}

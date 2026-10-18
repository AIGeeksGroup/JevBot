"""Pure validation shared by migration, acceptance, and the formal launcher."""
import json
import math
import os
from pathlib import Path

from handoff_common import read, sha

CLOCK_MODES = ("fixed-0.96", "latency-v6")
DEFAULT_CONTROL_CLOCK = "fixed-0.96"
STRICT_CONFIDENCE_ATOL = .001
REPEAT_ATOL = .00001
CASE_IDS = [10, 50, 42, 5, 0]


def configure_cpu_renderer():
    for key in ("MUJOCO_GL", "PYOPENGL_PLATFORM"):
        value = os.environ.get(key)
        if value and value != "osmesa":
            raise RuntimeError(f"CPU evaluation requires {key}=osmesa; found {value!r}. Start a fresh CPU shell.")
    os.environ.update(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", LIBGL_ALWAYS_SOFTWARE="1",
                      GALLIUM_DRIVER="softpipe", CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="",
                      ROCR_VISIBLE_DEVICES="")


def control_protocol(mode):
    if mode not in CLOCK_MODES:
        raise ValueError("Unknown control clock")
    return dict(schema=1, mode=mode, fixed_seconds=.96 if mode == "fixed-0.96" else None,
                physics_timestep_seconds=.002, steps_per_frame=8, max_frames_per_decision=60,
                max_decisions=100, startup_steps=250, max_physics_steps=48250,
                old_scores_reusable=False, new_protocol=(mode == "fixed-0.96"))


def validate_clock(value):
    if value != control_protocol(value.get("mode")):
        raise RuntimeError("Control protocol changed or has unsupported values")
    return value


def control_frames(seconds, timestep, protocol):
    validate_clock(protocol)
    if not math.isfinite(seconds) or seconds < 0 or abs(timestep - .002) > 1e-12:
        raise RuntimeError("Non-finite decision duration or changed physics timestep")
    duration = .96 if protocol["mode"] == "fixed-0.96" else seconds
    return max(1, min(int(round(duration / (8 * timestep))), 60))


def context(root, package=None):
    root = Path(root)
    if package is None:
        package = Path(read(root / "MIGRATION_PROVENANCE.json")["package"])
    return {"source_hashes_sha256": sha(root / "source_hashes.json"),
            "model_snapshot_sha256": sha(root / "model_server_snapshot.json"),
            "model_service_sha256": read(root / "model_service_source_snapshot.json")["sha256"],
            "control_protocol_sha256": sha(root / "CONTROL_PROTOCOL.json"),
            "golden_inputs_sha256": sha(Path(package) / "shared/model_golden_queries.json")}


def validate_distribution(values, labels):
    if not labels or len(values) != len(labels):
        raise ValueError("Model probability count does not match option count")
    values = [float(x) for x in values]
    if any(not math.isfinite(x) or x < 0 or x > 1 for x in values):
        raise ValueError("Invalid/non-finite model probabilities")
    if abs(sum(values) - 1) > 1e-4:
        raise ValueError("Model probabilities do not sum to one")
    # First maximum preserves the native argmax tie rule and insertion order.
    best = max(range(len(values)), key=values.__getitem__)
    confidence = 1. if len(labels) == 1 else (values[best] - 1. / len(labels)) / (1. - 1. / len(labels))
    return dict(choice=labels[best], confidence=max(0., min(1., confidence)),
                probabilities=dict(zip(labels, values)))


def verify_weight_receipt(checkpoint):
    checkpoint = Path(checkpoint)
    verification = read(checkpoint / "WEIGHT_VERIFICATION.json")
    expected = read(checkpoint / "CHECKSUMS.json")
    names = {name for name in expected if name.endswith(".safetensors")}
    if len(names) != 12 or verification.get("status") != "PINNED_WEIGHT_HASHES_VERIFIED" or set(verification.get("weights", {})) != names:
        raise RuntimeError("Run verify_checkpoint.py before starting the repaired service")
    for name in names:
        record = verification["weights"][name]
        stat = (checkpoint / name).stat()
        if record["sha256"] != expected[name] or stat.st_size != record["size"] or stat.st_mtime_ns != record["mtime_ns"]:
            raise RuntimeError("Verified weight file changed: " + name)
    if verification["runtime_patch_sha256"] != sha(checkpoint / "AMD_RUNTIME_PATCH.json"):
        raise RuntimeError("Verified runtime patch receipt changed")
    patch = read(checkpoint / "AMD_RUNTIME_PATCH.json")
    if sha(checkpoint / "jev_fp4.py") != patch["patched_runtime_sha256"] or sha(checkpoint / "handoff_fp4_scale_decode.py") != patch["helper_sha256"]:
        raise RuntimeError("Patched runtime source changed after checkpoint verification")
    for name, expected_sha in expected.items():
        # Legal/typing files are not inference inputs. The patched loader is
        # separately bound to its declared before/after receipt above.
        if name != "jev_fp4.py" and (name.endswith(".py") or name.endswith(".json")):
            if sha(checkpoint / name) != expected_sha:
                raise RuntimeError("Pinned model code/config/tokenizer changed: " + name)
    return verification


def compare_answers(case, first, cached, repeat):
    keys=list(case['questions'])
    if any(list(response) != keys for response in (first,cached,repeat)):
        raise ValueError('Response question count/order changed')
    for response in (first,cached,repeat):
        for key,answer in response.items():
            labels=list(case['questions'][key]['criteria'])
            if list(answer['probabilities']) != labels:
                raise ValueError('Probability option count/order changed')
            decoded=validate_distribution(list(answer['probabilities'].values()),labels)
            confidence=float(answer['confidence'])
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError('Non-finite/invalid native confidence')
            if decoded['choice'] != answer['choice'] or abs(decoded['confidence']-answer['confidence']) > 1e-12:
                raise ValueError('choice/confidence inconsistent with complete probabilities')
    expected=case['expected_answers']
    cache_equal=first == cached
    # Legacy values are diagnostics only. They are not capability labels and
    # cross-device confidence or choice differences cannot deny formal launch.
    return dict(choice_match=all(first[k]['choice']==expected[k]['choice'] for k in keys),
        repeat_choice_match=all(first[k]['choice']==repeat[k]['choice'] for k in keys),
        old_confidence_max_difference=max(abs(first[k]['confidence']-expected[k]['confidence']) for k in keys),
        repeat_confidence_max_difference=max(abs(first[k]['confidence']-repeat[k]['confidence']) for k in keys),
        cache_equal=cache_equal,passed=cache_equal,legacy_comparison_gating=False)


def require_model_output_check(root):
    root=Path(root)
    if (root/'MODEL_OUTPUT_CHECK_FAILED.json').exists():
        raise RuntimeError('Unresolved model interface failure; retain this root and diagnose')
    proof=read(root/'cache_service_proof.json');expected_context=context(root)
    if proof.get('schema') != 3 or proof.get('status') != 'PASS' or proof.get('context') != expected_context:
        raise RuntimeError('Missing, failed, old or stale model output integrity check; use a new root')
    if proof.get('check_policy') != 'native_output_integrity_no_cross_device_matching' or proof.get('legacy_comparison_gating') is not False:
        raise RuntimeError('Model output integrity policy changed')
    package=Path(read(root/'MIGRATION_PROVENANCE.json')['package'])
    cases=read(package/'shared/model_golden_queries.json')['cases']
    if len(cases) != 18 or len(proof.get('cases',[])) != 18 or proof.get('http_requests') != 36 or proof.get('cache_hits') != 18:
        raise RuntimeError('Need 18 complete output/cache checks and correct request accounting')
    for i,(case,record) in enumerate(zip(cases,proof['cases'])):
        path=root/'golden_model_validation'/f'case_{i:02d}.json'
        if record.get('case') != i or record.get('receipt_sha256') != sha(path):
            raise RuntimeError('Model output receipt changed')
        receipt=read(path)
        ordered=lambda v:json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        if ordered(receipt['input']) != ordered(case) or receipt['context'] != expected_context:
            raise RuntimeError('Model input/order or source context changed')
        if not compare_answers(case,receipt['first'],receipt['cached'],receipt['repeat'])['passed']:
            raise RuntimeError('Exact cache output changed')
    return proof


def require_acceptance(root, require_final=False):
    root = Path(root)
    for name in ("ACCEPTANCE_FAULT.json", "DIAGNOSTIC_FAULT.json"):
        if (root / name).exists():
            raise RuntimeError("Unresolved acceptance infrastructure fault: " + name)
    if any((root / "alerts").glob("*.json")):
        raise RuntimeError("Unresolved saved infrastructure alert")
    clock = validate_clock(read(root / "CONTROL_PROTOCOL.json"))
    if require_final and clock['mode'] != DEFAULT_CONTROL_CLOCK:
        raise RuntimeError('This formal release requires fixed-0.96; latency-v6 is retained for historical diagnosis only')
    model_output = require_model_output_check(root)
    bound = read(root / "BINDING_PASS.json")
    receipts = bound.get("receipts", [])
    if bound.get("status") != "PASS" or bound.get("conditions") != 80 or [r["task_index"] for r in receipts] != list(range(80)):
        raise RuntimeError("80 complete ordered bindings are required")
    for entry in receipts:
        path = root / "binding_validation" / f"task_{entry['task_index']:03d}" / "result.json"
        if entry["result_sha256"] != sha(path) or not read(path).get("binding_pass"):
            raise RuntimeError("Binding receipt changed")
    proof = read(root / "runtime_validation/COMPLETE.json")
    if proof.get("status") != "PASS" or proof.get("case_count") != 5 or proof.get("context") != context(root):
        raise RuntimeError("Diagnostic-only or stale five-case evidence is not formal acceptance")
    if [c["task_index"] for c in proof.get("cases", [])] != CASE_IDS:
        raise RuntimeError("Predeclared diagnostic case list changed")
    for case in proof["cases"]:
        folder = root / "runtime_validation" / f"task_{case['task_index']:03d}"
        if Path(case["output"]).resolve() != folder.resolve() or case["result_sha256"] != sha(folder / "result.json"):
            raise RuntimeError("Episode receipt/path changed")
        result = read(folder / "result.json")
        observed = dict(case["result"])
        wall = observed.pop("queue_observed_wall_seconds", None)
        if observed != result or wall is None or not math.isfinite(wall) or wall >= 600 or result.get("worker_threads") != 1:
            raise RuntimeError("Episode result changed")
        if result.get("failure_category") in ("simulation_nan", "infrastructure_error") or any(result.get("mujoco_warnings", {}).values()):
            raise RuntimeError("Infrastructure failure cannot be accepted")
        if result.get("metadata", {}).get("control_clock") != clock["mode"]:
            raise RuntimeError("Episode control protocol changed")
    independent = read(root / "AMD_INDEPENDENT_AUDIT_PASS.json")
    video = read(root / "runtime_validation/task_000/VIDEO_QA_PASS.json")
    if independent.get("status") != "PASS" or independent.get("source_hashes_sha256") != context(root)["source_hashes_sha256"]:
        raise RuntimeError("Independent final-state audit is missing or stale")
    if [c["task_index"] for c in independent.get("cases", [])] != CASE_IDS:
        raise RuntimeError("Independent audit case coverage changed")
    for case, audit in zip(proof["cases"], independent["cases"]):
        if audit.get("status") != "PASS" or audit.get("goal_atoms_match") is not True or audit.get("native_success") != case["result"]["success"] or audit.get("success") != case["result"]["success"]:
            raise RuntimeError("Independent task scores do not match episode evidence")
    if video.get("status") != "PASS" or video.get("gpu_used") is not False:
        raise RuntimeError("CPU video QA is required")
    evidence = {"context": context(root), "model_output_proof_sha256": sha(root / "cache_service_proof.json"),
                "bindings_sha256": sha(root / "BINDING_PASS.json"),
                "episodes_sha256": sha(root / "runtime_validation/COMPLETE.json"),
                "independent_sha256": sha(root / "AMD_INDEPENDENT_AUDIT_PASS.json"),
                "video_sha256": sha(root / "runtime_validation/task_000/VIDEO_QA_PASS.json")}
    if require_final:
        marker = read(root / "AMD_ACCEPTANCE_PASS.json")
        if marker.get("schema") != 2 or marker.get("status") != "PASS" or marker.get("evidence") != evidence:
            raise RuntimeError("Formal launch requires all current acceptance evidence, not only a PASS marker")
    return evidence


def record_control(output, *, step, sim, q_now, q_goal, error, target, bad_ik, held):
    row = dict(step=step, sim_time_s=float(sim.d.time), physics_steps_before=sim.physics_steps,
               tcp_world_xyz_m=sim.tcp().tolist(), requested_target_world_xyz_m=target.tolist(),
               q_actual_before=q_now.tolist(), q_goal=q_goal.tolist(), ik_position_residual_m=float(error),
               consecutive_bad_ik=bad_ik, hold_for_grasp=bool(held),
               actuator_indices=list(map(int, sim.act)), stopping_before_execution=bad_ik >= 5)
    with (Path(output) / "control_trace.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

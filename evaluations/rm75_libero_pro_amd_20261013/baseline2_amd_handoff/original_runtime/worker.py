"""One isolated episode: fixed simulation clock, official success, fault quarantine."""
import os
for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "MAX_JOBS", "LP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_n] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", MUJOCO_GL="glfw", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import sys
import time
from protocol import InterfaceFault, PolicyFailure, TASK_CAPS, MODEL, SETTLING_STEPS, atomic_json, digest, termination, validate_task, subtask_complete
from cloud_client import TypeSafeClient, CloudFault
from jev_policy import JevPolicy


def verify_sources(root):
    manifest = json.loads((root / "source_manifest.json").read_text())
    for name, expected in manifest["hashes"].items():
        if digest(root / name) != expected:
            raise InterfaceFault("Runtime source/input drift: " + name)
    return digest(root / "source_manifest.json")


def run_episode(root, task_index, init_index, output, *, interface_only=False, control_probe=False):
    began = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    sim = oracle = client = servo = policy = None
    result = {"task_index": task_index, "init_index": init_index, "not_formal_metrics": True,
              "status": "STARTING", "metric_eligible": False, "success": False,
              "started_utc": datetime.now(timezone.utc).isoformat()}
    trajectory = []
    control_trace = output / "control_trace.jsonl"
    try:
        import numpy as np
        os.environ["BASELINE2_ROOT"] = str(root)
        manifest_hash = verify_sources(root)
        tasks = json.loads((root / "tasks.json").read_text())
        if type(task_index) is not int or not 0 <= task_index < len(tasks): raise InterfaceFault("Bad task index")
        task = tasks[task_index]
        validate_task(task, task_index, init_index)
        result.update(family=task["family"], dimension="position" if task_index < 40 else "task",
                      max_control_steps=TASK_CAPS[task["family"]], source_manifest_sha256=manifest_hash,
                      protocol_sha256=digest(root / "FROZEN_PROTOCOL.json"), official_bddl_sha256=task["bddl_sha256"],
                      official_init_sha256=task["init_npy_sha256"])
        import rm75_binding
        from rm75_adapter import configure, observe_scene, selected_relation, instantiate, facts_and_targets, motor_context, warnings, health
        np.random.seed(1000 + task_index * 50 + init_index)
        setup_began = time.monotonic()
        sim, oracle, legacy_bridge, legacy_policy, metadata = rm75_binding.build_episode(root, task, init_index, output)
        health(sim)
        servo = configure(sim, oracle)
        initial_qpos = sim.d.qpos.copy(); initial_qvel = sim.d.qvel.copy()
        initial_nonrobot_exact = True
        original = oracle.original_sim
        for j in range(original.model.njnt):
            name = original.model.joint_id2name(j)
            if name.startswith(("robot0_", "gripper0_")): continue
            dst = sim.m.joint(name)
            kind = int(original.model.jnt_type[j]); nq = {0:7,1:4,2:1,3:1}[kind]; nv = {0:6,1:3,2:1,3:1}[kind]
            aq, av = int(original.model.jnt_qposadr[j]), int(original.model.jnt_dofadr[j])
            bq, bv = int(dst.qposadr[0]), int(dst.dofadr[0])
            initial_nonrobot_exact &= np.array_equal(original.data.qpos[aq:aq+nq], sim.d.qpos[bq:bq+nq])
            initial_nonrobot_exact &= np.array_equal(original.data.qvel[av:av+nv], sim.d.qvel[bv:bv+nv])
        if not initial_nonrobot_exact: raise InterfaceFault("Nonrobot official initial state was not preserved")
        scene = observe_scene(sim, oracle.domain, metadata["language"])
        initial_view = json.dumps(scene, sort_keys=True, allow_nan=False)
        saved_goals = oracle.domain.parsed_problem["goal_state"]
        # Counterfactual audit: changing evaluator answers must not alter the
        # model observation or candidate scene. Restore before any scoring.
        oracle.domain.parsed_problem["goal_state"] = [["EVALUATOR_ONLY_SENTINEL"]]
        try:
            poison_view = json.dumps(observe_scene(sim, oracle.domain, metadata["language"]), sort_keys=True, allow_nan=False)
        finally:
            oracle.domain.parsed_problem["goal_state"] = saved_goals
        if initial_view != poison_view: raise InterfaceFault("Goal metadata affected policy observation")
        atomic_json(output / "policy_observation.json", scene)
        settling_began = time.monotonic()
        for _ in range(SETTLING_STEPS): servo.hold(settling=True)
        post_settling_time = float(sim.d.time)
        result.update(scene_setup_seconds=settling_began - setup_began, settling_wall_seconds=time.monotonic()-settling_began,
                      initial_nonrobot_exact_match=True, counterfactual_goal_leakage_check="PASS",
                      robot="RM75", integrator="implicitfast", timestep_seconds=float(sim.m.opt.timestep),
                      observed_instruction=metadata["language"], model_requests=0)
        trajectory.append((float(sim.d.time), sim.d.qpos.copy(), sim.d.qvel.copy(), sim.d.ctrl.copy()))
        if interface_only:
            # Evaluator/coverage audit is isolated from policy inputs and API.
            statuses = []
            for goal in oracle.goals:
                sim.make_operation(goal)
                statuses.append(bool(oracle.atom(goal)))
            sim.operation = None
            if control_probe:
                movable = next(x["name"] for x in scene["objects"] if x["movable"])
                # Object-suite scenes may have no named fixed fixture. A
                # different physical object is sufficient for a geometry-only
                # motor probe; never assume every scene has a fixture entry.
                targets = [x["name"] for x in scene["objects"] if not x["movable"]]
                targets += [x["name"] for x in scene["objects"] if x["name"] != movable]
                if not targets: raise InterfaceFault("No independent physical target for control probe")
                target = targets[0]
                sim.make_operation(["on", movable, target])
                probe_start = sim.tcp().copy()
                diagnostics = []
                for axis, sign in ((2,1),(2,-1),(0,1),(0,-1)):
                    before_tcp = sim.tcp().copy()
                    for _ in range(8):
                        target_tcp = sim.tcp().copy(); target_tcp[axis] += sign*.02
                        motor = {x: "stay" for x in "xyz"}; motor["xyz"[axis]] = "positive" if sign > 0 else "negative"
                        motor["fingers"] = "open"
                        info = servo.execute(target_tcp, motor, {"opening_m":float(sim.d.qpos[sim.m.joint('gripper0_finger_joint1').qposadr[0]]-sim.d.qpos[sim.m.joint('gripper0_finger_joint2').qposadr[0]])}, "approach")
                    delta = sim.tcp() - before_tcp
                    diagnostics.append({"axis":"xyz"[axis],"sign":sign,"tcp_delta_m":delta.tolist(),"last_command":info})
                # A failed sign test is an interface fault, never a policy score.
                result['servo_direction_diagnostics'] = diagnostics
                if any(v['tcp_delta_m']["xyz".index(v['axis'])] * v['sign'] <= 0.0005 for v in diagnostics):
                    raise InterfaceFault("Servo direction/scale diagnostic failed")
                grip_open = float(sim.d.qpos[sim.m.joint('gripper0_finger_joint1').qposadr[0]]-sim.d.qpos[sim.m.joint('gripper0_finger_joint2').qposadr[0]])
                servo.grip_target = np.array([sim.r1[0],sim.r2[1]])
                for _ in range(8): servo.hold()
                grip_closed = float(sim.d.qpos[sim.m.joint('gripper0_finger_joint1').qposadr[0]]-sim.d.qpos[sim.m.joint('gripper0_finger_joint2').qposadr[0]])
                if grip_closed >= grip_open - .005: raise InterfaceFault("Gripper sign diagnostic failed")
                result.update(servo_direction_diagnostics=diagnostics, gripper_open_m=grip_open, gripper_closed_m=grip_closed)
            result.update(status="INTERFACE_PASS", metric_eligible=False, goal_atoms_bound=len(statuses), goal_atom_statuses=statuses,
                          model_requests=0, control_probe=bool(control_probe))
            return result
        credential = Path('/root/autodl-tmp/baseline2_prepare_20261012/credentials/typesafe.key')
        if credential.stat().st_mode & 0o077: raise InterfaceFault("Credential file permissions are too broad")
        cap = TASK_CAPS[task["family"]]
        # Architectural maximum is bounded by 3 planning calls + 2 decision
        # calls per control interval. This transport guard cannot be scored.
        client = TypeSafeClient(MODEL, 5*cap+5, key=credential.read_text().strip(), timeout=20,
                                log_path=output/'requests.jsonl', proxy='http://127.0.0.1:17890')
        policy = JevPolicy(client, 900000 + task_index*50 + init_index)
        result['policy_option_order_seed'] = 900000 + task_index*50 + init_index
        reason = None
        with control_trace.open('w', encoding='utf-8') as trace:
            while servo.control_steps < cap:
                official = bool(oracle.check())
                if official: reason = 'official_success'; break
                if sim.operation is not None and selected_relation(oracle.domain, sim.operation['selected']):
                    completion_facts,_=facts_and_targets(sim,oracle.domain,sim.operation)
                    if subtask_complete(completion_facts):
                        if sim.operation['selected'] not in sim.completed_operations:
                            sim.completed_operations.append(list(sim.operation['selected']))
                        sim.operation = None
                if sim.operation is None:
                    sim.completed_operations = [x for x in sim.completed_operations if selected_relation(oracle.domain,x)]
                    rejected = []
                    for attempt in range(3):
                        selected = None
                        scene = observe_scene(sim, oracle.domain, metadata['language'])
                        try:
                            selected = policy.plan(scene, rejected)
                            if selected is None:
                                reason = termination(bool(oracle.check()), True, servo.control_steps, cap)
                                break
                            sim.operation = instantiate(sim, oracle.domain, selected)
                            break
                        except PolicyFailure as exc:
                            rejected.append({'model_selected':selected if 'selected' in locals() else None,'reason':str(exc)})
                            print('REJECTED_MODEL_ACTION', json.dumps(rejected[-1]), flush=True)
                    if reason: break
                    if sim.operation is None: raise PolicyFailure('No applicable operation after 3 model selections')
                    print('MODEL_SELECTED',sim.operation['selected'],flush=True)
                facts, targets = facts_and_targets(sim, oracle.domain, sim.operation)
                before_api = float(sim.d.time)
                intent = policy.intent(sim.operation, facts)
                if intent == 'subtask_done':
                    if not subtask_complete(facts):
                        reason='premature_subtask_done'; break
                    sim.completed_operations.append(list(sim.operation['selected'])); sim.operation=None
                    servo.hold()  # Transition consumes an environment action.
                    record = {'intent':intent, 'transition_hold':True}
                else:
                    target = targets[intent]
                    motor = policy.motor(intent, motor_context(sim,target,facts))
                    if float(sim.d.time) != before_api: raise InterfaceFault('API latency advanced physics')
                    record = {'selected_operation':list(sim.operation['selected']),'intent':intent,'motor':motor,
                              'target_xyz_m':target.tolist(),'observed_facts':facts,**servo.execute(target,motor,facts,intent)}
                record.update(control_step=servo.control_steps, simulation_time_s=float(sim.d.time), official_success=bool(oracle.check()))
                trace.write(json.dumps(record,allow_nan=False)+'\n'); trace.flush()
                trajectory.append((float(sim.d.time),sim.d.qpos.copy(),sim.d.qvel.copy(),sim.d.ctrl.copy()))
                live={'status':'RUNNING','task_index':task_index,'init_index':init_index,'elapsed_wall_seconds':time.monotonic()-began,
                      'control':servo.summary(),'api':client.summary(),'policy':policy.summary(),'mujoco_warnings':warnings(sim)}
                atomic_json(output/'progress.json',live)
                if servo.control_steps % 10 == 0:
                    print('CONTROL_STEP',servo.control_steps,'API_REQUESTS',client.requests,'WALL',round(time.monotonic()-began,2),flush=True)
            success=bool(oracle.check())
            reason=termination(success,reason=='premature_finish',servo.control_steps,cap) or reason or 'policy_did_not_complete'
        result.update(status='VALID_EPISODE',metric_eligible=True,success=success,termination=reason,
                      failure_category=None if success else reason, official_goal_status=oracle.status(),model_requests=client.requests)
        if abs(float(sim.d.time)-post_settling_time-servo.control_steps/20) > 1e-7:
            raise InterfaceFault('Episode simulation clock and counted actions disagree')
        return result
    except PolicyFailure as exc:
        result.update(status='VALID_EPISODE',metric_eligible=True,success=False,termination='invalid_model_selected_action',
                      failure_category='invalid_model_selected_action',error=str(exc))
        return result
    except Exception as exc:
        # Never score HTTP, numeric, input, binding, source or watchdog faults.
        result.update(status='INFRASTRUCTURE_FAULT',metric_eligible=False,success=False,
                      failure_category='infrastructure_error',error_type=type(exc).__name__,
                      error=str(exc) if isinstance(exc,(InterfaceFault,CloudFault)) else 'Unexpected implementation exception; inspect local worker log')
        if isinstance(exc,CloudFault): result['http_status']=exc.status
        import traceback
        traceback.print_exc()
        return result
    finally:
        if sim is not None:
            import numpy as np
            np.savez_compressed(output/'final_state.npz',qpos=sim.d.qpos,qvel=sim.d.qvel,ctrl=sim.d.ctrl,time=sim.d.time)
            if trajectory:
                np.savez_compressed(output/'trajectory.npz',time=np.array([x[0] for x in trajectory]),
                                    qpos=np.stack([x[1] for x in trajectory]),qvel=np.stack([x[2] for x in trajectory]),ctrl=np.stack([x[3] for x in trajectory]))
            from rm75_adapter import warnings
            result['mujoco_warnings']=warnings(sim)
        if client:
            result['api']=client.summary(); result['model_requests']=client.requests; client.close()
        if policy: result['policy']=policy.summary()
        if servo: result['control']=servo.summary()
        threads=None
        if Path('/proc/self/status').exists():
            threads=int(next(x.split()[1] for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('Threads:')))
        result.update(wall_seconds=time.monotonic()-began,worker_threads=threads,completed_utc=datetime.now(timezone.utc).isoformat())
        if threads is not None and threads != 1:
            result.update(status='INFRASTRUCTURE_FAULT',metric_eligible=False,success=False,error='Worker opened more than one thread')
        atomic_json(output/'result.json',result)
        if oracle: oracle.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True); p.add_argument('--task-index',type=int,required=True)
    p.add_argument('--init-index',type=int,required=True); p.add_argument('--output',required=True)
    p.add_argument('--interface-only',action='store_true'); p.add_argument('--control-probe',action='store_true')
    args=p.parse_args()
    def terminate_handler(signum,frame): raise InterfaceFault('Worker received stop/watchdog signal')
    signal.signal(signal.SIGTERM,terminate_handler)
    result=run_episode(Path(args.root).resolve(),args.task_index,args.init_index,Path(args.output).resolve(),
                       interface_only=args.interface_only,control_probe=args.control_probe)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)
    return 0 if result['status'] in ('VALID_EPISODE','INTERFACE_PASS') else 1


if __name__=='__main__': raise SystemExit(main())

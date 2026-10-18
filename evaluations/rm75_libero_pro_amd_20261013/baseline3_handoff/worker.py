"""Complete physical RM75 episode using native visual questions and servoing."""
import os
from common import limit_threads,read,write,append,verify_runtime,sha,episode_reason
limit_threads()
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='llvmpipe')
import argparse,base64,json,time,signal,traceback,datetime
from pathlib import Path
from policy import VisualPolicy,PolicyFailure,measured_state
from local_client import LocalClient
from resource_gate import simulation_gate
def run(root,task_index,init_index,output,interface_only=False):
    began=time.monotonic();output.mkdir(parents=True,exist_ok=False)
    result=dict(status='STARTING',metric_eligible=False,success=False,task_index=task_index,init_index=init_index,
        not_formal_metrics=interface_only or os.environ.get('BASELINE3_CAMPAIGN_MODE')!='formal',started_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    sim=oracle=views=servo=client=None;history=[];trajectory=[]
    try:
        simulation_gate();manifest_sha=verify_runtime(root)
        import numpy as np,mujoco
        os.environ['BASELINE2_ROOT']=str(root)
        from protocol import validate_task,TASK_CAPS,SETTLING_STEPS,InterfaceFault
        import rm75_binding
        from rm75_adapter import configure,health,warnings
        from controller import DeltaServo
        from rendering import Views
        tasks=read(root/'tasks.json');task=tasks[task_index];validate_task(task,task_index,init_index)
        result.update(family=task['family'],dimension='position' if task_index<40 else 'task',source_manifest_sha256=manifest_sha,
            protocol_sha256=sha(root/'FROZEN_PROTOCOL.json'),max_control_steps=TASK_CAPS[task['family']],
            official_bddl_sha256=task['bddl_sha256'],official_init_sha256=task['init_npy_sha256'])
        np.random.seed(1000+task_index*50+init_index)
        sim,oracle,_,_,meta=rm75_binding.build_episode(root,task,init_index,output);configure(sim,oracle);servo=DeltaServo(sim);health(sim)
        original=oracle.original_sim
        for j in range(original.model.njnt):
            name=original.model.joint_id2name(j)
            if name.startswith(('robot0_','gripper0_')):continue
            dst=sim.m.joint(name);kind=int(original.model.jnt_type[j]);nq={0:7,1:4,2:1,3:1}[kind];nv={0:6,1:3,2:1,3:1}[kind]
            aq,av=int(original.model.jnt_qposadr[j]),int(original.model.jnt_dofadr[j]);bq,bv=int(dst.qposadr[0]),int(dst.dofadr[0])
            if not np.array_equal(original.data.qpos[aq:aq+nq],sim.d.qpos[bq:bq+nq]) or not np.array_equal(original.data.qvel[av:av+nv],sim.d.qvel[bv:bv+nv]):raise InterfaceFault('Official nonrobot init changed')
        for _ in range(SETTLING_STEPS):servo.hold(settling=True)
        def forbidden(*args,**kwargs):raise InterfaceFault('Visual policy attempted privileged simulator geometry/affordance access')
        for name in ['bounds','center','goal_point','waypoints','contact_facts','make_operation','handle_point','articulation_target','state']:
            setattr(sim,name,forbidden)
        views=Views(sim)
        def observe():
            robot=dict(arm_joint_positions_rad=[float(sim.d.qpos[k]) for k in sim.jq],tcp_xyz_world_m=sim.tcp().tolist(),
                tcp_site_rotation_world=sim.d.site_xmat[sim.sid].reshape(3,3).tolist(),
                finger_opening_m=float(sim.d.qpos[sim.m.joint('gripper0_finger_joint1').qposadr[0]]-sim.d.qpos[sim.m.joint('gripper0_finger_joint2').qposadr[0]]))
            images,projection=views.observe()
            return measured_state(meta['language'],robot,history,servo.control_steps),images,projection
        state,images,projection=observe();saved=oracle.domain.parsed_problem['goal_state']
        oracle.domain.parsed_problem['goal_state']=[['EVALUATOR_ONLY_SENTINEL']]
        try:poison_state,poison_images,_=observe()
        finally:oracle.domain.parsed_problem['goal_state']=saved
        if state!=poison_state or images!=poison_images:raise InterfaceFault('Goal leaked into policy observation')
        (output/'initial_camera_0.png').write_bytes(base64.b64decode(images[0].split(',',1)[1]));write(output/'initial_policy_state.json',state)
        result.update(robot='RM75',integrator='implicitfast',initial_nonrobot_exact_match=True,counterfactual_goal_leakage_check='PASS',
            privileged_geometry_methods_disabled=True,observed_instruction=meta['language'],initial_projection=projection,
            scene_and_rgb_setup_seconds=time.monotonic()-began)
        trajectory.append((float(sim.d.time),sim.d.qpos.copy(),sim.d.qvel.copy(),sim.d.ctrl.copy()))
        for name in ['requests.jsonl','native_raw_responses.jsonl','commands.jsonl','control_trace.jsonl']:(output/name).touch()
        if interface_only:result.update(status='INTERFACE_PASS');return result
        client=LocalClient(output/'requests.jsonl',TASK_CAPS[task['family']]+100,manifest_sha=manifest_sha)
        policy=VisualPolicy(client,workspace_z=sim.support_z);start_sim=float(sim.d.time);reason='environment_action_limit'
        while servo.control_steps<TASK_CAPS[task['family']]:
            if oracle.check():reason='official_success';break
            state,images,projection=observe();q=sim.d.qpos.copy();v=sim.d.qvel.copy();t=float(sim.d.time)
            before=policy.snapshot();first=client.requests+1;start_step=servo.control_steps
            try:command=policy.command(state,images)
            except PolicyFailure as e:
                append(output/'commands.jsonl',dict(start_control_step=start_step,request_first=first,request_last=client.requests,
                    policy_before=before,policy_after=policy.snapshot(),policy_error=str(e),executed_steps=0,projection=projection))
                raise
            if not np.array_equal(q,sim.d.qpos) or not np.array_equal(v,sim.d.qvel) or t!=float(sim.d.time):raise InterfaceFault('Inference changed physics')
            action=command['action'];executed=0
            if action['finish']=='finish':reason=episode_reason(bool(oracle.check()),True,servo.control_steps,TASK_CAPS[task['family']])
            else:
                for repeat in range(min(command['repeat_steps'],TASK_CAPS[task['family']]-servo.control_steps)):
                    record=servo.execute_action(action);health(sim);history.append(action);executed+=1
                    record.update(control_step=servo.control_steps,simulation_time_s=float(sim.d.time),controller_action=action,
                        command_start_step=start_step,repeat_index=repeat,official_success=bool(oracle.check()))
                    append(output/'control_trace.jsonl',record)
                    trajectory.append((float(sim.d.time),sim.d.qpos.copy(),sim.d.qvel.copy(),sim.d.ctrl.copy()))
                    if oracle.check():reason='official_success';break
            append(output/'commands.jsonl',dict(start_control_step=start_step,request_first=first,request_last=client.requests,
                policy_before=before,command=command,executed_steps=executed,projection=projection))
            write(output/'progress.json',dict(task_index=task_index,init_index=init_index,elapsed_wall_seconds=time.monotonic()-began,
                control=servo.summary(),model=client.summary(),policy=policy.snapshot()))
            if reason in ('official_success','premature_finish'):break
        success=bool(oracle.check())
        if success:reason='official_success'
        if abs(float(sim.d.time)-start_sim-servo.control_steps*.05)>1e-7:raise InterfaceFault('Action/physics clock mismatch')
        result.update(status='VALID_EPISODE',metric_eligible=True,success=success,termination=reason,official_goal_status=oracle.status(),policy=policy.snapshot())
        return result
    except PolicyFailure as e:
        ok=bool(oracle.check())
        result.update(status='VALID_EPISODE',metric_eligible=True,success=ok,termination='official_success' if ok else 'visual_policy_failure',policy_error=str(e),official_goal_status=oracle.status(),policy=policy.snapshot())
        return result
    except BaseException as e:
        result.update(status='INFRASTRUCTURE_FAULT',metric_eligible=False,success=False,error_type=type(e).__name__,error=str(e));(output/'traceback.txt').write_text(traceback.format_exc());return result
    finally:
        if sim is not None:
            import numpy as np
            from rm75_adapter import warnings
            result['mujoco_warnings']=warnings(sim)
            if any(result['mujoco_warnings'].values()):result.update(status='INFRASTRUCTURE_FAULT',metric_eligible=False,success=False,error='MuJoCo warning')
            if views is not None and result['metric_eligible']:
                images,_=views.observe();(output/'final_camera_0.png').write_bytes(base64.b64decode(images[0].split(',',1)[1]))
            np.savez_compressed(output/'final_state.npz',qpos=sim.d.qpos,qvel=sim.d.qvel,ctrl=sim.d.ctrl,time=float(sim.d.time))
            if trajectory:np.savez_compressed(output/'trajectory.npz',time=np.array([v[0] for v in trajectory]),qpos=np.stack([v[1] for v in trajectory]),qvel=np.stack([v[2] for v in trajectory]),ctrl=np.stack([v[3] for v in trajectory]))
        if views is not None:views.close()
        if servo:result['control']=servo.summary()
        if client:result['model']=client.summary();client.close()
        result.update(wall_seconds=time.monotonic()-began,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());write(output/'result.json',result)
        if oracle:oracle.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--task-index',type=int,required=True);p.add_argument('--init-index',type=int,required=True);p.add_argument('--output',required=True);p.add_argument('--interface-only',action='store_true');a=p.parse_args()
    def stop(*_):raise RuntimeError('Owned worker stopped; preserve snapshot')
    signal.signal(signal.SIGTERM,stop)
    if not 0<=a.task_index<80 or not 0<=a.init_index<50:raise SystemExit('Outside two-perturbation scope')
    r=run(Path(a.root).resolve(),a.task_index,a.init_index,Path(a.output).resolve(),a.interface_only);print(json.dumps(r,indent=2));return 0 if r['status'] in ('INTERFACE_PASS','VALID_EPISODE') else 1
if __name__=='__main__':raise SystemExit(main())

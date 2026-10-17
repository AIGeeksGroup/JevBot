"""An isolated complete B4 episode; evaluator-only goals never enter the policy."""
import os
from common import limit_threads,read,write,append,verify_runtime,sha,episode_reason
limit_threads()
from rendering import configure_backend
RENDER_BACKEND=configure_backend()
import argparse,base64,io,json,signal,time,traceback,datetime
from pathlib import Path
from resource_gate import simulation_gate
from policy import VisualPolicy,measured_state,ACTION_REPEAT
from local_client import LocalClient,ModelFault
def run(root,task_index,init_index,output,interface_only=False):
    began=time.monotonic();output.mkdir(parents=True,exist_ok=False)
    result={'status':'STARTING','metric_eligible':False,'success':False,'task_index':task_index,'init_index':init_index,'not_formal_metrics':os.environ.get('BASELINE4_CAMPAIGN_MODE')!='formal','started_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    sim=oracle=renderer=servo=client=None;trajectory=[];history=[]
    try:
        simulation_gate()
        manifest_sha=verify_runtime(root)
        if read(root/'FROZEN_PROTOCOL.json')['render_backend']!=RENDER_BACKEND:raise RuntimeError('Frozen renderer differs from actual renderer')
        result.update(render_backend=RENDER_BACKEND,action_repeat=ACTION_REPEAT)
        import numpy as np,mujoco
        from protocol import validate_task,TASK_CAPS,SETTLING_STEPS,InterfaceFault
        os.environ['BASELINE2_ROOT']=str(root) # Internal compatibility of frozen RM75 binding only.
        import rm75_binding
        from rm75_adapter import configure,health,warnings
        from controller import DeltaServo
        tasks=read(root/'tasks.json');task=tasks[task_index];validate_task(task,task_index,init_index)
        result.update(family=task['family'],dimension='position' if task_index<40 else 'task',source_manifest_sha256=manifest_sha,protocol_sha256=sha(root/'FROZEN_PROTOCOL.json'),max_control_steps=TASK_CAPS[task['family']],official_bddl_sha256=task['bddl_sha256'],official_init_sha256=task['init_npy_sha256'])
        np.random.seed(1000+task_index*50+init_index)
        sim,oracle,_,_,metadata=rm75_binding.build_episode(root,task,init_index,output)
        configure(sim,oracle);servo=DeltaServo(sim);health(sim)
        # Check copied nonrobot qpos/qvel exactly before settling.
        original=oracle.original_sim
        for j in range(original.model.njnt):
            name=original.model.joint_id2name(j)
            if name.startswith(('robot0_','gripper0_')):continue
            dst=sim.m.joint(name);kind=int(original.model.jnt_type[j]);nq={0:7,1:4,2:1,3:1}[kind];nv={0:6,1:3,2:1,3:1}[kind]
            aq,av=int(original.model.jnt_qposadr[j]),int(original.model.jnt_dofadr[j]);bq,bv=int(dst.qposadr[0]),int(dst.dofadr[0])
            if not np.array_equal(original.data.qpos[aq:aq+nq],sim.d.qpos[bq:bq+nq]) or not np.array_equal(original.data.qvel[av:av+nv],sim.d.qvel[bv:bv+nv]):raise InterfaceFault('Official nonrobot init changed')
        for _ in range(SETTLING_STEPS):servo.hold(settling=True)
        result.update(robot='RM75',integrator='implicitfast',initial_nonrobot_exact_match=True,observed_instruction=metadata['language'])
        cameras=read(root/'FROZEN_PROTOCOL.json')['cameras']
        for camera in cameras:
            if mujoco.mj_name2id(sim.m,mujoco.mjtObj.mjOBJ_CAMERA,camera)<0:raise InterfaceFault('Missing frozen RGB camera '+camera)
        renderer=mujoco.Renderer(sim.m,height=256,width=256)
        def observe():
            robot={'arm_joint_positions_rad':[float(sim.d.qpos[k]) for k in sim.jq],'tcp_xyz_world_m':sim.tcp().tolist(),'tcp_site_rotation_world':sim.d.site_xmat[sim.sid].reshape(3,3).tolist(),'finger_opening_m':float(sim.d.qpos[sim.m.joint('gripper0_finger_joint1').qposadr[0]]-sim.d.qpos[sim.m.joint('gripper0_finger_joint2').qposadr[0]])}
            state=measured_state(metadata['language'],robot,history);images=[]
            from PIL import Image
            before_q=sim.d.qpos.copy();before_t=float(sim.d.time)
            for camera in cameras:
                renderer.update_scene(sim.d,camera=camera);rgb=renderer.render().copy()
                if rgb.shape!=(256,256,3) or rgb.dtype!=np.uint8:raise InterfaceFault('Bad RGB render shape/type')
                data=io.BytesIO();Image.fromarray(rgb).save(data,format='PNG');images.append('data:image/png;base64,'+base64.b64encode(data.getvalue()).decode())
            if not np.array_equal(before_q,sim.d.qpos) or before_t!=float(sim.d.time):raise InterfaceFault('Rendering changed physical state')
            return state,images
        state,images=observe();saved=oracle.domain.parsed_problem['goal_state']
        from OpenGL import GL
        gl_renderer=GL.glGetString(GL.GL_RENDERER).decode();gl_vendor=GL.glGetString(GL.GL_VENDOR).decode()
        if RENDER_BACKEND=='egl' and any(k in gl_renderer.lower() for k in ('llvmpipe','softpipe','software')):raise InterfaceFault('EGL fell back to software rendering')
        if RENDER_BACKEND=='osmesa' and 'llvmpipe' not in gl_renderer.lower():raise InterfaceFault('Declared LLVM software renderer not active')
        result.update(render_gl_renderer=gl_renderer,render_gl_vendor=gl_vendor)
        oracle.domain.parsed_problem['goal_state']=[['EVALUATOR_ONLY_SENTINEL']]
        try:poison_state,poison_images=observe()
        finally:oracle.domain.parsed_problem['goal_state']=saved
        if state!=poison_state or images!=poison_images:raise InterfaceFault('Evaluator goal influenced policy observation')
        for i,image in enumerate(images):(output/f'initial_camera_{i}.png').write_bytes(base64.b64decode(image.split(',',1)[1]))
        write(output/'initial_policy_state.json',state)
        result.update(counterfactual_goal_leakage_check='PASS',scene_and_rgb_setup_seconds=time.monotonic()-began)
        trajectory.append((float(sim.d.time),sim.d.qpos.copy(),sim.d.qvel.copy(),sim.d.ctrl.copy()))
        (output/'requests.jsonl').touch();(output/'control_trace.jsonl').touch()
        if interface_only:
            result.update(status='INTERFACE_PASS',metric_eligible=False);return result
        client=LocalClient(output/'requests.jsonl',TASK_CAPS[task['family']]+1,manifest_sha=manifest_sha)
        policy=VisualPolicy(client);start_sim=float(sim.d.time);reason='environment_action_limit'
        while servo.control_steps<TASK_CAPS[task['family']]:
            if oracle.check():reason='official_success';break
            if servo.control_steps:state,images=observe()
            before_t=float(sim.d.time);before_q=sim.d.qpos.copy()
            action=policy.action(state,images)
            if before_t!=float(sim.d.time) or not np.array_equal(before_q,sim.d.qpos):raise InterfaceFault('Inference advanced or changed physics')
            if action['finish']=='finish':reason=episode_reason(bool(oracle.check()),True,servo.control_steps,TASK_CAPS[task['family']]);break
            for repeat_index in range(min(ACTION_REPEAT,TASK_CAPS[task['family']]-servo.control_steps)):
                if oracle.check():break
                record=servo.execute_action(action);health(sim);history.append(action)
                record.update(control_step=servo.control_steps,simulation_time_s=float(sim.d.time),model_selected_action=action,official_success=bool(oracle.check()),request_index=client.requests,repeat_index=repeat_index)
                append(output/'control_trace.jsonl',record)
                trajectory.append((float(sim.d.time),sim.d.qpos.copy(),sim.d.qvel.copy(),sim.d.ctrl.copy()))
            write(output/'progress.json',{'task_index':task_index,'init_index':init_index,'elapsed_wall_seconds':time.monotonic()-began,'control':servo.summary(),'model':client.summary()})
        success=bool(oracle.check())
        if success:reason='official_success'
        if abs(float(sim.d.time)-start_sim-servo.control_steps*.05)>1e-7:raise InterfaceFault('Counted action/physics clock mismatch')
        result.update(status='VALID_EPISODE',metric_eligible=True,success=success,termination=reason,official_goal_status=oracle.status())
        _,images=observe()
        for i,image in enumerate(images):(output/f'final_camera_{i}.png').write_bytes(base64.b64decode(image.split(',',1)[1]))
        return result
    except BaseException as e:
        result.update(status='INFRASTRUCTURE_FAULT',metric_eligible=False,success=False,error_type=type(e).__name__,error=str(e));(output/'traceback.txt').write_text(traceback.format_exc());return result
    finally:
        if renderer is not None:renderer.close()
        if sim is not None:
            import numpy as np
            from rm75_adapter import warnings
            result['mujoco_warnings']=warnings(sim)
            if any(result['mujoco_warnings'].values()):result.update(status='INFRASTRUCTURE_FAULT',metric_eligible=False,success=False,error='MuJoCo warning')
            np.savez_compressed(output/'final_state.npz',qpos=sim.d.qpos,qvel=sim.d.qvel,ctrl=sim.d.ctrl,time=float(sim.d.time))
            if trajectory:np.savez_compressed(output/'trajectory.npz',time=np.array([v[0] for v in trajectory]),qpos=np.stack([v[1] for v in trajectory]),qvel=np.stack([v[2] for v in trajectory]),ctrl=np.stack([v[3] for v in trajectory]))
        if servo:result['control']=servo.summary()
        if client:result['model']=client.summary();client.close()
        result.update(wall_seconds=time.monotonic()-began,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        write(output/'result.json',result)
        if oracle:oracle.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--task-index',type=int,required=True);p.add_argument('--init-index',type=int,required=True);p.add_argument('--output',required=True);p.add_argument('--interface-only',action='store_true');a=p.parse_args()
    def stop(*_):raise RuntimeError('Worker stopped by watchdog/signal; quarantine required')
    signal.signal(signal.SIGTERM,stop)
    if not 0<=a.task_index<80 or not 0<=a.init_index<50:raise SystemExit('Task/init outside scope')
    r=run(Path(a.root).resolve(),a.task_index,a.init_index,Path(a.output).resolve(),a.interface_only);print(json.dumps(r,indent=2));return 0 if r['status'] in ('VALID_EPISODE','INTERFACE_PASS') else 1
if __name__=='__main__':raise SystemExit(main())

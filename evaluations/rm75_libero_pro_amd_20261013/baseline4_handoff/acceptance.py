"""CPU-only acceptance of all scene bindings and the real RM75 delta controller."""
import os
from common import limit_threads,read,write,verify_runtime
limit_threads()
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='softpipe')
import argparse,json,sys,time
from pathlib import Path
def interfaces(root):
    from formal import campaign_lock,run_worker
    with campaign_lock(root):
        source=verify_runtime(root);records=[]
        for t in range(80):
            output=root/'interface_acceptance'/f'task_{t:03d}_init_00'
            r=run_worker(root,t,0,output,interface_only=True)
            if r['status']!='INTERFACE_PASS' or any(r.get('mujoco_warnings',{}).values()):
                write(root/'INTERFACE_ACCEPTANCE_FAULT.json',{'task_index':t,'output':str(output),'result':r});raise RuntimeError('Full scene/interface acceptance stopped')
            records.append({'task_index':t,'family':r['family'],'counterfactual_goal_leakage_check':r['counterfactual_goal_leakage_check'],'initial_nonrobot_exact_match':r['initial_nonrobot_exact_match']})
            write(root/'INTERFACE_ACCEPTANCE_PROGRESS.json',{'completed':len(records),'planned':80,'last_task':t})
        v={'status':'PASS','conditions':80,'model_requests':0,'source_manifest_sha256':source,'records':records};write(root/'FULL_INTERFACE_AUDIT_PASS.json',v);return v
def control_probe(root):
    from resource_gate import simulation_gate
    simulation_gate();source=verify_runtime(root)
    import numpy as np,mujoco
    os.environ['BASELINE2_ROOT']=str(root)
    import rm75_binding
    from rm75_adapter import configure,health
    from controller import DeltaServo
    records=[];folder=root/'control_probe';folder.mkdir(exist_ok=False);tasks=read(root/'tasks.json')
    for t in [0,10,20,30]:
        out=folder/f'task_{t:03d}';out.mkdir();sim,oracle,_,_,_=rm75_binding.build_episode(root,tasks[t],0,out);configure(sim,oracle)
        try:
            servo=DeltaServo(sim)
            for _ in range(10):servo.hold(settling=True)
            q0=sim.d.qpos.copy();v0=sim.d.qvel.copy();ctrl0=sim.d.ctrl.copy();time0=float(sim.d.time);target_moves=0;physical_moves=0
            for axis,sign in [('z',1),('z',-1),('x',1),('x',-1)]:
                mujoco.mj_resetData(sim.m,sim.d);sim.d.qpos[:]=q0;sim.d.qvel[:]=v0;sim.d.ctrl[:]=ctrl0;sim.d.time=time0;mujoco.mj_forward(sim.m,sim.d);servo=DeltaServo(sim);before=sim.tcp().copy()
                action={x:'stay' for x in ['x','y','z','rx','ry','rz','fingers']};action.update(finish='continue');action[axis]='positive' if sign>0 else 'negative'
                record=servo.execute_action(action);health(sim);index='xyz'.index(axis)
                target=np.asarray(record['target_fk_displacement_m']);actual=sim.tcp()-before
                if record['bounded_ik_mode']!='HOLD_NO_ADMISSIBLE_TARGET':
                    if target[index]*sign<=0:raise RuntimeError('Real RM75 FK target direction mismatch')
                    if target[index]*sign<.0059:raise RuntimeError('Reachable 6mm pose command was unnecessarily attenuated')
                    target_moves+=1
                if actual[index]*sign>1e-6:physical_moves+=1
                if abs(float(sim.d.time)-time0-.05)>1e-9:raise RuntimeError('Real RM75 clock mismatch')
                records.append({'task_index':t,'family':tasks[t]['family'],'axis':axis,'sign':sign,'actual_tcp_delta':actual.tolist(),'target_delta':target.tolist(),'bounded_ik_mode':record['bounded_ik_mode']})
            if target_moves==0 or physical_moves==0:raise RuntimeError('Real RM75 control probe produced no verified motion')
            mujoco.mj_resetData(sim.m,sim.d);sim.d.qpos[:]=q0;sim.d.qvel[:]=v0;sim.d.ctrl[:]=ctrl0;sim.d.time=time0;mujoco.mj_forward(sim.m,sim.d);servo=DeltaServo(sim)
            opening=lambda:float(sim.d.qpos[sim.m.joint('gripper0_finger_joint1').qposadr[0]]-sim.d.qpos[sim.m.joint('gripper0_finger_joint2').qposadr[0]])
            before=opening();action={x:'stay' for x in ['x','y','z','rx','ry','rz']};action.update(fingers='close',finish='continue')
            for _ in range(10):servo.execute_action(action)
            if opening()>=before-.001:raise RuntimeError('Real RM75 gripper closure did not occur')
        finally:oracle.close()
    value={'status':'PASS','source_manifest_sha256':source,'families':4,'signed_cartesian_cases':len(records),'gripper_closure_families':4,'model_requests':0,'not_scored_episodes':True,'records':records};write(root/'REAL_RM75_CONTROL_PROBE_PASS.json',value);return value
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('mode',choices=['interfaces','control']);a=p.parse_args();root=Path(a.root).resolve()
    if a.mode=='interfaces':result=interfaces(root)
    else:
        from formal import campaign_lock
        with campaign_lock(root):result=control_probe(root)
    print(json.dumps(result,indent=2))

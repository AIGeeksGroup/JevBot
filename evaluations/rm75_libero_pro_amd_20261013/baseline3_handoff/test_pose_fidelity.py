"""Real RM75 reachable-pose regression, independent of policy outcomes."""
import os
from common import limit_threads,read,write,verify_runtime,sha
limit_threads()
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='softpipe')
import argparse,math
from pathlib import Path

def run(root):
    from resource_gate import simulation_gate
    simulation_gate();source=verify_runtime(root)
    import numpy as np,mujoco
    os.environ['BASELINE2_ROOT']=str(root)
    import rm75_binding
    from rm75_adapter import configure,health,warnings
    from controller import DeltaServo
    folder=root/'pose_target_probe';folder.mkdir(exist_ok=False)
    sim,oracle,_,_,_=rm75_binding.build_episode(root,read(root/'tasks.json')[0],0,folder);configure(sim,oracle);servo=DeltaServo(sim)
    try:
        for _ in range(10):servo.hold(settling=True)
        q0=sim.d.qpos.copy();v0=sim.d.qvel.copy();c0=sim.d.ctrl.copy();t0=float(sim.d.time);rows=[]
        for axis in ['x','y','z','rx','ry','rz']:
            for sign in [-1,1]:
                mujoco.mj_resetData(sim.m,sim.d);sim.d.qpos[:]=q0;sim.d.qvel[:]=v0;sim.d.ctrl[:]=c0;sim.d.time=t0;mujoco.mj_forward(sim.m,sim.d);servo=DeltaServo(sim)
                before=sim.tcp().copy();before_R=sim.d.site_xmat[sim.sid].reshape(3,3).copy()
                action={'translation_m':[0.,0.,0.],'rotation_rad':[0.,0.,0.],'fingers':'stay','finish':'continue'}
                vector='rotation_rad' if axis.startswith('r') else 'translation_m'
                action[vector]['xyz'.index(axis[-1])]=sign*(.04 if axis.startswith('r') else .006)
                record=servo.execute_action(action);health(sim)
                work=mujoco.MjData(sim.m);work.qpos[:]=q0;work.qpos[sim.jq]=record['joint_target'];mujoco.mj_forward(sim.m,work)
                point=.5*(work.geom_xpos[sim.pad_ids[0]]+work.geom_xpos[sim.pad_ids[1]]);delta=point-before
                relative=work.site_xmat[sim.sid].reshape(3,3)@before_R.T;quat=np.empty(4);mujoco.mju_mat2Quat(quat,relative.reshape(9))
                if quat[0]<0:quat*=-1
                length=float(np.linalg.norm(quat[1:]));rot=np.zeros(3) if length<1e-14 else quat[1:]/length*(2*math.atan2(length,float(quat[0])))
                assert np.linalg.norm(delta)<=.006+1e-7 and np.linalg.norm(rot)<=.04+1e-7
                assert np.max(np.abs(np.asarray(record['joint_target'])-q0[sim.jq]))<=.1+1e-9
                if axis in ['x','y','z']:
                    i='xyz'.index(axis);assert delta[i]*sign>=.0059,'A feasible 6mm target was attenuated'
                    assert np.max(np.abs(np.delete(delta,i)))<1e-6 and np.linalg.norm(rot)<1e-5
                    assert (sim.tcp()-before)[i]*sign>1e-6,'No physical motion in commanded direction'
                else:
                    i='xyz'.index(axis[1]);assert rot[i]*sign>1e-6,'Rotation target direction mismatch'
                    assert np.max(np.abs(delta))<=.00025+1e-9
                assert abs(float(sim.d.time)-t0-.05)<1e-9 and not any(warnings(sim).values())
                rows.append({'axis':axis,'sign':sign,'target_tcp_delta_m':delta.tolist(),'target_rotation_vector_rad':rot.tolist(),'physical_tcp_delta_m':(sim.tcp()-before).tolist(),'pose_solver_iterations':record['pose_solver_iterations'],'bounded_ik_mode':record['bounded_ik_mode']})
        value={'status':'PASS','source_manifest_sha256':source,'test_code_sha256':sha(Path(__file__)),'model_calls':0,'scored_episodes':0,'reachable_translation_cases':6,'total_pose_cases':12,'physics_steps_diagnostic_only':sim.physics_steps,'records':rows}
        write(root/'POSE_TARGET_FIDELITY_PASS.json',value);return value
    finally:oracle.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();print(__import__('json').dumps(run(Path(a.root).resolve()),indent=2))

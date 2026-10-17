"""Small real-physics mechanism test, explicitly not full RM75 acceptance."""
import argparse,sys,types,json,time
from pathlib import Path
from common import limit_threads,write
limit_threads()
def main():
    p=argparse.ArgumentParser();p.add_argument('--runtime',required=True);a=p.parse_args();root=Path(a.runtime).resolve();sys.path.insert(0,str(root))
    import numpy as np,mujoco
    from controller import DeltaServo
    from rm75_adapter import health
    def fixture():
        xml='<mujoco><compiler angle="radian"/><option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/><worldbody>'
        axes=['1 0 0','0 1 0','0 0 1','1 0 0','0 1 0','0 0 1','0 0 1']
        for i,axis in enumerate(axes):
            xml+=f'<body name="link{i}"><joint name="j{i}" type="{"slide" if i<3 else "hinge"}" axis="{axis}" range="-1 1" limited="true" damping="1"/><inertial pos="0 0 0" mass="0.1" diaginertia="0.01 0.01 0.01"/>'
        xml+='<site name="tcp"/>'
        xml+='<body><joint name="left" type="slide" axis="1 0 0" range="0 .04" limited="true"/><geom name="pad1" type="box" size=".002 .002 .002" mass=".001" contype="0" conaffinity="0"/></body>'
        xml+='<body><joint name="right" type="slide" axis="1 0 0" range="-.04 0" limited="true"/><geom name="pad2" type="box" size=".002 .002 .002" mass=".001" contype="0" conaffinity="0"/></body>'
        xml+='</body>'*7+'</worldbody><actuator>'
        for name in [f'j{i}' for i in range(7)]+['left','right']:xml+=f'<position joint="{name}" kp="500" kv="10"/>'
        xml+='</actuator></mujoco>'
        m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m);d.qpos[7:]=[.04,-.04];d.ctrl[7:]=[.04,-.04];mujoco.mj_forward(m,d)
        s=types.SimpleNamespace(m=m,d=d,jq=np.arange(7),jdof=np.arange(7),jlo=np.full(7,-1.),jhi=np.full(7,1.),sid=m.site('tcp').id,pad_ids=[m.geom('pad1').id,m.geom('pad2').id],r1=[0.,.04],r2=[-.04,0.],grip=np.array([7,8]),act=np.arange(7),physics_steps=0)
        s.tcp=lambda:.5*(d.geom_xpos[s.pad_ids[0]]+d.geom_xpos[s.pad_ids[1]])
        s.grav_comp=lambda:np.zeros(7)
        s._lateral_grasp_rot=lambda:np.eye(3)
        def ik(target,q0,iters):
            q=np.asarray(q0).copy();q[:3]+=target-s.tcp()
            R=s._lateral_grasp_rot()@d.site_xmat[s.sid].reshape(3,3).T;quat=np.empty(4);mujoco.mju_mat2Quat(quat,R.reshape(9));v=np.empty(3);mujoco.mju_quat2Vel(v,quat,1.);q[3:6]+=v
            return q,0.
        s.ik=ik;return s
    rows=[]
    for axis in ['x','y','z','rx','ry','rz']:
        for direction,sign in [('positive',1),('negative',-1)]:
            s=fixture();servo=DeltaServo(s);before=s.tcp().copy();action={k:'stay' for k in ['x','y','z','rx','ry','rz','fingers']};action.update(finish='continue');action[axis]=direction
            q_before=s.d.qpos.copy();record=servo.execute_action(action);health(s)
            rebuilt=mujoco.MjData(s.m);rebuilt.qpos[:]=s.d.qpos;rebuilt.qvel[:]=s.d.qvel;mujoco.mj_forward(s.m,rebuilt)
            np.testing.assert_allclose(s.d.geom_xpos[s.pad_ids],rebuilt.geom_xpos[s.pad_ids],rtol=0,atol=1e-12,err_msg='Derived pose cache must match the integrated state recorded for independent replay')
            np.testing.assert_allclose(s.d.site_xmat[s.sid],rebuilt.site_xmat[s.sid],rtol=0,atol=1e-12)
            if axis in ['x','y','z']:
                component='xyz'.index(axis);assert record['target_fk_displacement_m'][component]*sign>1e-5;assert (s.tcp()-before)[component]*sign>1e-6
            else:
                component=['rx','ry','rz'].index(axis);assert (np.asarray(record['joint_target'])[3:6]-q_before[3:6])[component]*sign>1e-4
            assert abs(float(s.d.time)-.05)<1e-12 and s.physics_steps==25 and servo.control_steps==1
            rows.append({'axis':axis,'direction':direction,'target_displacement':record['target_fk_displacement_m'],'actual_tcp_displacement':(s.tcp()-before).tolist(),'mode':record['bounded_ik_mode']})
    s=fixture();servo=DeltaServo(s);a={k:'stay' for k in ['x','y','z','rx','ry','rz']};a.update(fingers='close',finish='continue');servo.execute_action(a);assert s.d.qpos[7]-s.d.qpos[8]<.079
    v={'status':'PASS','tested_signed_axes':12,'gripper_closure_passed':True,'derived_pose_replay_cache_checked':True,'real_mujoco_steps_per_action':25,'simulation_seconds_per_action':.05,'full_rm75_scene_tested':False,'model_calls':0,'cases':rows}
    write(root/'SMALL_PHYSICS_MECHANISM_TEST.json',v);print(json.dumps(v,indent=2))
if __name__=='__main__':main()

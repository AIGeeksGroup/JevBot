"""Execute the model's 6-DOF deltas with bounded robot-only inverse kinematics."""
import time,math
import numpy as np
import mujoco
from policy import increments
from protocol import InterfaceFault
from rm75_adapter import Servo,bounded_joint_target,health
from pose_solver import refine_pose
def rotation_delta(v):
    v=np.asarray(v,float);angle=float(np.linalg.norm(v))
    if angle<1e-12:return np.eye(3)
    x,y,z=v/angle;K=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3)+math.sin(angle)*K+(1-math.cos(angle))*(K@K)
class DeltaServo(Servo):
    def _advance(self,arm_target,grip_target,settling=False):
        super()._advance(arm_target,grip_target,settling)
        # mj_step integrates qpos/qvel after computing its derived geometry.
        # Refresh measurements at the completed control boundary so live RGB,
        # proprioception, predicates and independent replay use the same state.
        sim=self.sim;q=sim.d.qpos.copy();v=sim.d.qvel.copy();t=float(sim.d.time)
        mujoco.mj_forward(sim.m,sim.d)
        if not np.array_equal(q,sim.d.qpos) or not np.array_equal(v,sim.d.qvel) or t!=float(sim.d.time):raise InterfaceFault('State-cache refresh changed integrated state or time')
        health(sim)
    def execute_action(self,action):
        sim=self.sim;delta,rot=increments(action);delta=np.asarray(delta,float)
        q=np.asarray([sim.d.qpos[k] for k in sim.jq],float)
        rotation=sim.d.site_xmat[sim.sid].reshape(3,3).copy();target_rotation=rotation_delta(rot)@rotation
        before_q=sim.d.qpos.copy();before_v=sim.d.qvel.copy();before_t=float(sim.d.time)
        began=time.monotonic()
        if np.linalg.norm(delta)<1e-12 and np.linalg.norm(rot)<1e-12:
            target=q.copy();residual=0.;solver={'pose_solver':'hold_zero_command','pose_solver_iterations':0,'pose_solver_position_error_m':0.,'pose_solver_rotation_error_rad':0.,'pose_solver_converged':True}
        else:
            target,solver=refine_pose(sim,q,sim.tcp()+delta,target_rotation,max_iterations=2000)
            residual=solver['pose_solver_position_error_m']
        if not np.array_equal(before_q,sim.d.qpos) or not np.array_equal(before_v,sim.d.qvel) or before_t!=float(sim.d.time):raise InterfaceFault('IK changed live state')
        if not np.isfinite(target).all() or not math.isfinite(residual):raise InterfaceFault('Nonfinite IK result')
        target,evidence=bounded_joint_target(sim,q,target,delta,target_rotation,allow_rotation_deferral=False)
        self.ik_wall+=time.monotonic()-began
        if evidence['bounded_ik_mode']=='HOLD_NO_ADMISSIBLE_TARGET':
            self.post_limit_holds+=1
            if np.linalg.norm(delta)>1e-12 or np.linalg.norm(rot)>1e-12:self.ik_unreachable+=1
        if evidence['local_fallback_used']:self.local_ik_fallbacks+=1
        if action['fingers']=='open':self.grip_target=np.asarray([sim.r1[1],sim.r2[0]])
        if action['fingers']=='close':self.grip_target=np.asarray([sim.r1[0],sim.r2[1]])
        began=time.monotonic();self._advance(target,self.grip_target);self.physics_wall+=time.monotonic()-began;health(sim)
        return {'requested_tcp_delta_m':delta.tolist(),'requested_rotation_vector_rad':rot,'joint_target':target.tolist(),'finger_target':self.grip_target.tolist(),'ik_position_residual_m':residual,**solver,**evidence}

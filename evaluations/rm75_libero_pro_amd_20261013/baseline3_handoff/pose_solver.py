"""Robot-only nonlinear refinement for small Cartesian pose commands.

All forward kinematics/Jacobians use scratch MjData. No object/goal data,
model requests or dynamics steps are used. A final independent FK gate in
rm75_adapter still checks bounds before the target reaches an actuator.
"""
import math
import numpy as np
import mujoco

def rotation_vector(matrix):
    quaternion=np.empty(4);mujoco.mju_mat2Quat(quaternion,np.asarray(matrix).reshape(9))
    if quaternion[0]<0:quaternion*=-1
    length=float(np.linalg.norm(quaternion[1:]))
    if length<1e-14:return np.zeros(3)
    return quaternion[1:]/length*(2*math.atan2(length,float(quaternion[0])))

def refine_pose(sim,current_q,target_position,target_rotation,*,max_iterations=2000):
    q0=np.asarray(current_q,float);target_position=np.asarray(target_position,float);target_rotation=np.asarray(target_rotation,float)
    work=mujoco.MjData(sim.m);work.qpos[:]=sim.d.qpos
    low=np.maximum(sim.jlo,q0-.1);high=np.minimum(sim.jhi,q0+.1);q=q0.copy()
    def fk(values):
        work.qpos[sim.jq]=values;mujoco.mj_forward(sim.m,work)
        point=.5*(work.geom_xpos[sim.pad_ids[0]]+work.geom_xpos[sim.pad_ids[1]])
        return point.copy(),work.site_xmat[sim.sid].reshape(3,3).copy()
    def errors(point,rotation):
        ep=target_position-point;er=rotation_vector(target_rotation@rotation.T)
        return ep,er,np.r_[ep/.006,er/.04]
    count=0
    for count in range(1,max_iterations+1):
        point,rotation=fk(q);ep,er,error=errors(point,rotation)
        if np.linalg.norm(ep)<1e-7 and np.linalg.norm(er)<1e-7:break
        jp1=np.zeros((3,sim.m.nv));jr1=np.zeros_like(jp1);jp2=jp1.copy();jr2=jp1.copy();jp=jp1.copy();jr=jp1.copy()
        mujoco.mj_jacGeom(sim.m,work,jp1,jr1,sim.pad_ids[0]);mujoco.mj_jacGeom(sim.m,work,jp2,jr2,sim.pad_ids[1]);mujoco.mj_jacSite(sim.m,work,jp,jr,sim.sid)
        jacobian=np.vstack((.5*(jp1+jp2)[:,sim.jdof]/.006,jr[:,sim.jdof]/.04))
        step=np.linalg.lstsq(jacobian,error,rcond=1e-9)[0]
        if not np.isfinite(step).all():raise ValueError('Nonfinite pose-solver increment')
        step*=min(1.,.05/max(float(np.max(np.abs(step))),1e-30));cost=float(error@error);accepted=False
        for alpha in (1.,.5,.25,.125,.0625,.03125,.015625):
            candidate=np.clip(q+alpha*step,low,high);p_next,r_next=fk(candidate);_,_,next_error=errors(p_next,r_next)
            if float(next_error@next_error)<cost-1e-15:q=candidate;accepted=True;break
        if not accepted:break
    point,rotation=fk(q);ep,er,_=errors(point,rotation)
    return q,{'pose_solver':'local_nonlinear_pose_ik','pose_solver_iterations':count,'pose_solver_position_error_m':float(np.linalg.norm(ep)),'pose_solver_rotation_error_rad':float(np.linalg.norm(er)),'pose_solver_converged':bool(np.linalg.norm(ep)<1e-7 and np.linalg.norm(er)<1e-7)}

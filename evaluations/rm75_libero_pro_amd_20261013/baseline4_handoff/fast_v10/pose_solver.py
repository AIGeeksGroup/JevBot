"""Robot-only box-constrained trust-region pose solver; scratch data only."""
import math
import numpy as np
import mujoco
from scipy.optimize import least_squares

def rotation_vector(matrix):
    q=np.empty(4);mujoco.mju_mat2Quat(q,np.asarray(matrix).reshape(9))
    if q[0]<0:q*=-1
    length=float(np.linalg.norm(q[1:]))
    return np.zeros(3) if length<1e-14 else q[1:]/length*(2*math.atan2(length,float(q[0])))

def right_inverse(v):
    x,y,z=v;K=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    theta=float(np.linalg.norm(v))
    scale=1/12 if theta<1e-5 else 1/theta**2-(1+math.cos(theta))/(2*theta*math.sin(theta))
    return np.eye(3)+.5*K+scale*(K@K)

def refine_pose(sim,current_q,target_position,target_rotation,*,max_iterations=2000):
    q0=np.asarray(current_q,float);target_position=np.asarray(target_position,float);target_rotation=np.asarray(target_rotation,float)
    warm_limit=min(24,max_iterations)
    warm_target,warm_info=local_refine(sim,current_q,target_position,target_rotation,max_iterations=warm_limit)
    warm_count=warm_info['pose_solver_iterations']
    if warm_info['pose_solver_converged'] or warm_count<warm_limit or max_iterations<=warm_limit:
        warm_info['pose_solver']='local_pose_fast_converged_or_stationary'
        return warm_target,warm_info
    work=mujoco.MjData(sim.m);work.qpos[:]=sim.d.qpos
    low=np.maximum(sim.jlo,q0-.1);high=np.minimum(sim.jhi,q0+.1)
    if not np.all(low<high):raise ValueError('No feasible joint-target box')
    cached_q=None;cached_error=None
    def fun(q):
        nonlocal cached_q,cached_error
        if cached_q is None or not np.array_equal(cached_q,q):
            work.qpos[sim.jq]=q;mujoco.mj_forward(sim.m,work)
            point=.5*(work.geom_xpos[sim.pad_ids[0]]+work.geom_xpos[sim.pad_ids[1]])
            er=rotation_vector(target_rotation@work.site_xmat[sim.sid].reshape(3,3).T)
            cached_q=q.copy();cached_error=np.r_[(target_position-point)/.006,er/.04]
        return cached_error.copy()
    def jac(q):
        error=fun(q);jp1=np.zeros((3,sim.m.nv));jr1=np.zeros_like(jp1);jp2=jp1.copy();jr2=jp1.copy();jp=jp1.copy();jr=jp1.copy()
        mujoco.mj_jacGeom(sim.m,work,jp1,jr1,sim.pad_ids[0]);mujoco.mj_jacGeom(sim.m,work,jp2,jr2,sim.pad_ids[1]);mujoco.mj_jacSite(sim.m,work,jp,jr,sim.sid)
        return -np.vstack((.5*(jp1+jp2)[:,sim.jdof]/.006,right_inverse(error[3:]*.04)@jr[:,sim.jdof]/.04))
    start=np.clip(warm_target,low,high)
    solved=least_squares(fun,start,jac=jac,bounds=(low,high),method='trf',ftol=1e-11,xtol=1e-11,gtol=1e-9,max_nfev=max(1,max_iterations-warm_count))
    error=fun(solved.x);ep=error[:3]*.006;er=error[3:]*.04
    if not np.isfinite(solved.x).all() or not np.isfinite(error).all():raise ValueError('Nonfinite bounded pose solve')
    return solved.x,{'pose_solver':'local_then_box_trust_region_pose_ik','pose_solver_iterations':warm_count+int(solved.nfev),'pose_solver_jacobian_evaluations':int(solved.njev or 0),'pose_solver_position_error_m':float(np.linalg.norm(ep)),'pose_solver_rotation_error_rad':float(np.linalg.norm(er)),'pose_solver_converged':bool(np.linalg.norm(ep)<1e-7 and np.linalg.norm(er)<1e-7),'pose_solver_optimality':float(solved.optimality),'pose_solver_status':int(solved.status)}


def local_refine(sim,current_q,target_position,target_rotation,*,max_iterations=2000):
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

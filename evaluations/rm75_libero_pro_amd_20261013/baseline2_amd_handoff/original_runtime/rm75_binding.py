"""Fixed-weight Jev FP4 / RM75 interface for official LIBERO-Pro tasks.

The policy receives simulator geometry, action affordances and the official
language instruction. Official answer goals are used only by the evaluator.
Only robot actuators change physical state after loading an official init.
"""
import os
os.environ.update({"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
    "NUMEXPR_NUM_THREADS":"1","MAX_JOBS":"1","TOKENIZERS_PARALLELISM":"false",
    "MUJOCO_GL":"glfw","LP_NUM_THREADS":"1","OPENCV_FFMPEG_THREADS":"1"})
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import time
import types
import re
import urllib.error
import numpy as np
import mujoco
import cv2
cv2.setNumThreads(1)
sys.dont_write_bytecode = True
os.environ["LIBERO_CONFIG_PATH"]=str(Path(os.environ["BASELINE2_ROOT"])/"libero_config")
sys.path.insert(0,json.loads((Path(os.environ["BASELINE2_ROOT"])/"reference.json").read_text())["official_code_root"])
from libero.libero.envs.env_wrapper import ControlEnv

class InvalidPolicyAction(Exception):
    pass

class RejectedSubtask(InvalidPolicyAction):
    def __init__(self, goal, message):
        self.goal = list(goal)
        super().__init__(message)

class SimulationFailure(Exception):
    pass

def simulation_warnings(sim):
    return {name:int(sim.d.warning[int(getattr(mujoco.mjtWarning,name))].number) for name in
            ('mjWARN_BADQPOS','mjWARN_BADQVEL','mjWARN_BADQACC','mjWARN_BADCTRL')}

def guarded_physics_step(sim):
    before=float(sim.d.time)
    mujoco.mj_step(sim.m,sim.d)
    sim.physics_steps+=1
    reset=abs(float(sim.d.time)-(before+float(sim.m.opt.timestep)))>1e-8
    if reset or any(simulation_warnings(sim).values()) or not np.isfinite(sim.d.qpos).all() or not np.isfinite(sim.d.qvel).all():
        raise SimulationFailure('MuJoCo numerical warning; terminate before using the reset or corrupted state')

def xml_body_span(text,name):
    start=re.search(r'<body\b[^>]*\bname="'+re.escape(name)+r'"[^>]*>',text)
    if start is None:raise ValueError(f'Missing robot body {name}')
    depth=0
    for token in re.finditer(r'<body\b[^>]*>|</body\s*>',text[start.start():]):
        value=token.group(0)
        if value.startswith('</'):depth-=1
        elif not value.rstrip().endswith('/>'):depth+=1
        if depth==0:return start.start(),start.start()+token.end()
    raise ValueError(f'Unclosed robot body {name}')

def load_module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

class NativeModel:
    def __init__(self, model): self.raw=model
    def __getattr__(self,name): return getattr(self.raw,name)
    def body_name2id(self,name): return self.raw.body(name).id
    def geom_name2id(self,name): return self.raw.geom(name).id
    def site_name2id(self,name): return self.raw.site(name).id
    def joint_name2id(self,name): return self.raw.joint(name).id
    def body_id2name(self,index): return self.raw.body(index).name
    def geom_id2name(self,index): return self.raw.geom(index).name
    def site_id2name(self,index): return self.raw.site(index).name
    def joint_id2name(self,index): return self.raw.joint(index).name
    def get_joint_qpos_addr(self,name):
        joint=self.raw.joint(name); start=int(joint.qposadr[0])
        size={0:7,1:4,2:1,3:1}[int(joint.type[0])]
        return start if size==1 else (start,start+size)

class NativeData:
    ALIASES={"body_xpos":"xpos","body_xquat":"xquat","body_xmat":"xmat"}
    def __init__(self,model,data): self.model,self.raw=model,data
    def __getattr__(self,name): return getattr(self.raw,self.ALIASES.get(name,name))
    def get_site_xpos(self,name): return self.raw.site_xpos[self.model.site(name).id]
    def get_site_xmat(self,name): return self.raw.site_xmat[self.model.site(name).id].reshape(3,3)

class OfficialOracle:
    """Run the installed LIBERO predicates directly on the live RM75 state."""
    def __init__(self,env,model,data):
        self.env=env; self.domain=env.env
        self.original_sim=self.domain.sim
        self.original_body_ids=self.domain.obj_body_id
        self.domain.sim=types.SimpleNamespace(model=NativeModel(model),data=NativeData(model,data))
        self.domain.obj_body_id={name:model.body(obj.root_body).id
            for table in (self.domain.objects_dict,self.domain.fixtures_dict) for name,obj in table.items()}
        self.goals=self.domain.parsed_problem["goal_state"]
    def check(self): return bool(self.env.check_success())
    def atom(self,goal): return bool(self.domain._eval_predicate(goal))
    def status(self): return [self.atom(g) for g in self.goals]
    def close(self):
        self.domain.sim=self.original_sim
        self.domain.obj_body_id=self.original_body_ids
        self.env.close()

def transfer_nonrobot_state(original,model,data):
    transfers=[]
    for index in range(original.model.njnt):
        name=original.model.joint_id2name(index)
        if name.startswith("robot0_") or name.startswith("gripper0_"): continue
        destination=model.joint(name)
        source_q=int(original.model.jnt_qposadr[index]); source_v=int(original.model.jnt_dofadr[index])
        kind=int(original.model.jnt_type[index])
        nq={0:7,1:4,2:1,3:1}[kind]; nv={0:6,1:3,2:1,3:1}[kind]
        target_q=int(destination.qposadr[0]); target_v=int(destination.dofadr[0])
        data.qpos[target_q:target_q+nq]=original.data.qpos[source_q:source_q+nq]
        data.qvel[target_v:target_v+nv]=original.data.qvel[source_v:source_v+nv]
        if not np.array_equal(data.qpos[target_q:target_q+nq],original.data.qpos[source_q:source_q+nq]):
            raise RuntimeError(f"Initial state transfer mismatch: {name}")
        transfers.append(name)
    mujoco.mj_forward(model,data)
    return transfers

def build_episode(root,task,index,output):
    source=root/"source"
    bridge=load_module("libero_bridge",source/"libero_bridge.py")
    def forbidden_local_inference(*args, **kwargs):
        raise RuntimeError("Legacy local model inference is forbidden in baseline2")
    bridge.system_one=forbidden_local_inference
    swap=load_module("swap_robot",source/"swap_robot.py")
    render=load_module("libero_rm75_render",source/"libero_rm75_render.py")
    swap.subtree=xml_body_span;render.subtree=xml_body_span
    policy=load_module("libero_rm75_policy",source/"libero_rm75_policy.py")
    env=ControlEnv(bddl_file_name=task["bddl"],use_camera_obs=False,
        has_renderer=False,has_offscreen_renderer=False,camera_heights=128,camera_widths=128)
    env.seed(index)
    env.env.reset()  # One native reset; no wrapper retry loop
    states=np.load(task["init_npy"],allow_pickle=False)
    if index>=len(states): raise IndexError("Missing unique official initialization")
    env.set_init_state(states[index])
    original=env.env.sim
    parsed=env.env.parsed_problem
    language=" ".join(parsed["language_instruction"]) if isinstance(parsed["language_instruction"],list) else parsed["language_instruction"]
    workspace=float(np.asarray(env.env.workspace_offset)[2])
    scene=output/"panda_scene.xml"; scene.write_text(original.model.get_xml())
    swap.SCENE=str(scene); swap.MOUNT=(-0.08,-0.05,workspace+0.35)
    swap.RM75_XML=str(source/"rm75.xml")
    render.SCENE=str(scene); render.OUT=str(output/"rm75_scene.xml")
    render.swap()
    model=mujoco.MjModel.from_xml_path(render.OUT)
    data=mujoco.MjData(model)
    seed=np.load(root/"input"/"env_dump.npz")["qpos"][:9].copy()
    # Panda joint numbers are not an RM75 home pose. Use the single neutral
    # RM75 configuration calibrated from fixed robot geometry, never task goals.
    reset_protocol=json.loads((root/"FROZEN_PROTOCOL.json").read_text())
    home=np.asarray(reset_protocol['rm75_neutral_home_joint_angles_rad'],float)
    if home.shape!=(7,) or not np.isfinite(home).all():
        raise RuntimeError('Invalid frozen RM75 neutral home')
    seed[:7]=home
    for joint,val in zip([f"joint_{i}" for i in range(1,8)]+["gripper0_finger_joint1","gripper0_finger_joint2"],seed):
        data.qpos[model.joint(joint).qposadr[0]]=val
    transfers=transfer_nonrobot_state(original,model,data)
    archive=output/"rm75_init.npz"; np.savez(archive,qpos=data.qpos)
    policy.OUT=render.OUT; policy.ARCHIVE=str(archive)
    Base=policy.Sim

    class TaskSim(Base):
        def __init__(self):
            self.operation=None; self.oracle=None; self.support_z=workspace
            self.completed_operations=[]
            super().__init__()
            self.m.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        def bounds(self,name):
            if name in parsed["regions"]:
                p=self.d.site_xpos[self.m.site(name).id]
                return p.copy(),p.copy()
            body=self.m.body(env.env.get_object(name).root_body).id
            corners=np.array(list(itertools.product((-1.,1.),repeat=3)))
            points=[]
            for g in range(self.m.ngeom):
                if int(self.m.geom_bodyid[g]) != body: continue
                R=self.d.geom_xmat[g].reshape(3,3); c=self.d.geom_xpos[g]
                kind=int(self.m.geom_type[g])
                if kind==int(mujoco.mjtGeom.mjGEOM_MESH):
                    mesh=int(self.m.geom_dataid[g]); adr=int(self.m.mesh_vertadr[mesh]); count=int(self.m.mesh_vertnum[mesh])
                    points.append(np.asarray(self.m.mesh_vert[adr:adr+count])@R.T+c)
                elif kind==int(mujoco.mjtGeom.mjGEOM_BOX):
                    points.append((corners*self.m.geom_size[g])@R.T+c)
                else: points.append(c+corners*float(self.m.geom_rbound[g]))
            if not points:
                p=self.d.xpos[body]; return p.copy(),p.copy()
            points=np.concatenate(points); return points.min(0),points.max(0)
        def center(self,name):
            lo,hi=self.bounds(name); return (lo+hi)/2
        def _lateral_grasp_rot(self):
            if self.operation is None: return super()._lateral_grasp_rot()
            if self.operation["kind"]=="articulate": return self.operation["rotation"]
            c=self.center(self.operation["source"])
            lo,hi=self.bounds(self.operation["source"])
            width=hi-lo
            x=c-self.d.xpos[self.m.body("rm75_base").id]; x[2]=0
            x/=np.linalg.norm(x)+1e-9
            if min(width[:2])<=float(self.r1[1]-self.r2[0]):
                x=np.array([1.,0.,0.]) if width[0]<width[1] else np.array([0.,1.,0.])
            z=np.array([0.,0.,-1.]); y=np.cross(z,x); y/=np.linalg.norm(y)+1e-9
            return np.column_stack([np.cross(y,z),y,z])
        def waypoints(self):
            c=self.center(self.operation["source"])
            lo,hi=self.bounds(self.operation["source"])
            width=hi-lo; u=c-self.d.xpos[self.m.body("rm75_base").id]; u[2]=0; u/=np.linalg.norm(u)+1e-9
            wide=bool(min(width[:2])>float(self.r1[1]-self.r2[0]))
            pinch=c.copy()
            if wide:
                pinch-=max(0.,min(width[:2])/2-.006)*u
                pinch[2]+=.14*width[2]
            return pinch+np.array([0.,0.,.06]),pinch,wide
        def _lateral_waypoints(self):
            a,p,_=self.waypoints()
            u=np.array([1.,0.,0.])
            return a-np.array([0.,0.,self.support_z]),p-np.array([0.,0.,self.support_z]),u
        def tcp(self): return .5*(self.d.geom_xpos[self.pad_ids[0]]+self.d.geom_xpos[self.pad_ids[1]])
        def contact_facts(self,name):
            obj=env.env.get_object(name)
            prefix=name
            geoms={g for g in range(self.m.ngeom) if (self.m.geom(g).name or "").startswith(prefix)}
            other=[]
            for c in self.d.contact:
                a,b=int(c.geom1),int(c.geom2)
                if a in geoms or b in geoms:
                    g=b if a in geoms else a
                    other.append(self.m.body(int(self.m.geom_bodyid[g])).name or "")
            held=any("finger_joint1" in s or "leftfinger" in s for s in other) and any("finger_joint2" in s or "rightfinger" in s for s in other)
            opening=float(self.d.qpos[self.m.joint("gripper0_finger_joint1").qposadr[0]]-
                          self.d.qpos[self.m.joint("gripper0_finger_joint2").qposadr[0]])
            return held,opening,other
        def goal_point(self):
            target=self.operation["target"]
            lo,hi=self.bounds(target); point=(lo+hi)/2
            src_lo,src_hi=self.bounds(self.operation["source"])
            if self.operation["predicate"]=="on": point[2]=hi[2]+(src_hi[2]-src_lo[2])/2
            return point
        def state(self):
            if self.operation is None: return {"task":language,"sim_time_s":float(self.d.time)}
            op=self.operation
            if op["kind"]=="place":
                a,p,wide=self.waypoints(); src=self.center(op["source"]); target=self.goal_point()
                held,opening,contacts=self.contact_facts(op["source"])
                on_goal=self.oracle.atom(op["goal"])
                lo,hi=self.bounds(op["source"])
                clamped_limit=.010 if wide else min(.075,float(min((hi-lo)[:2]))+.005)
            else:
                p=self.handle_point(op); a=p+op["approach_vector"]*.08
                wide=False; src=p; target=self.articulation_target(op)
                held,opening,contacts=self.contact_facts(op["object"])
                on_goal=self.oracle.atom(op["goal"])
                clamped_limit=.075
            tcp=self.tcp(); z=np.array([0.,0.,self.support_z])
            return {"task":language,"task_mode":"place","operation":op["kind"],
                "tcp_xyz":(tcp-z).tolist(),"cube_xyz":(src-z).tolist(),
                "goal_cube_center_xyz":(target-z).tolist(),"cube_contacts":contacts,
                "cube_on_goal":on_goal,"both_fingers_contact":bool(held),"fingers_opening_m":opening,
                "grip_clamped_limit_m":clamped_limit,
                "previous_intent":self.prev_intent,"object_wider_than_gripper":wide,
                "lateral_grasp_pt_xyz":(p-z).tolist(),"lateral_approach_pt_xyz":(a-z).tolist(),
                "lateral_approach_dir_xy":None,"sim_time_s":float(self.d.time)}
        def handle_point(self,op):
            return self.d.geom_xpos[op["handle_geom"]].copy()
        def articulation_target(self,op):
            j=op["joint_id"]; current=float(self.d.qpos[self.m.jnt_qposadr[j]])
            delta=op["joint_target"]-current
            axis=self.d.xaxis[j]; anchor=self.d.xanchor[j]; p=self.tcp()
            if int(self.m.jnt_type[j])==int(mujoco.mjtJoint.mjJNT_SLIDE):
                return p+axis*np.clip(delta,-.06,.06)
            angle=float(np.clip(delta,-.15,.15)); r=p-anchor
            return anchor+r*np.cos(angle)+np.cross(axis,r)*np.sin(angle)+axis*np.dot(axis,r)*(1-np.cos(angle))
        def make_operation(self,goal):
            predicate=goal[0].lower()
            if predicate in ("on","in"):
                op={"kind":"place","predicate":predicate,"source":goal[1],"target":goal[2],"goal":goal}
                self.operation=op
                self.support_z=float(self.bounds(goal[1])[0][2]); self.prev_intent=None
                return op
            if predicate not in ("open","close","turnon","turnoff"):
                raise ValueError(f"Unsupported official predicate: {predicate}")
            objstate=env.env.object_states_dict[goal[1]]
            objname=getattr(objstate,"parent_name",objstate.object_name)
            obj=env.env.get_object(objname)
            joints=env.env.object_sites_dict[goal[1]].joints if objstate.object_state_type=="site" else obj.joints
            if not joints: raise ValueError(f"No articulated joint: {goal}")
            j=self.m.joint(joints[0]).id
            method={"open":"is_open","close":"is_close","turnon":"turn_on","turnoff":"turn_off"}[predicate]
            fn=getattr(obj,method)
            lo,hi=self.m.jnt_range[j]; candidates=np.linspace(lo,hi,33)
            valid=[float(q) for q in candidates if bool(fn(q))]
            if not valid: raise ValueError(f"No admissible joint target: {goal}")
            current=float(self.d.qpos[self.m.jnt_qposadr[j]])
            target=min(valid,key=lambda q:abs(q-current))
            body=int(self.m.jnt_bodyid[j]); descendants={body}
            for b in range(self.m.nbody):
                if int(self.m.body_parentid[b]) in descendants: descendants.add(b)
            geoms=[g for g in range(self.m.ngeom) if int(self.m.geom_bodyid[g]) in descendants and "handle" in (self.m.geom(g).name or "").lower()]
            if not geoms: geoms=[g for g in range(self.m.ngeom) if int(self.m.geom_bodyid[g]) in descendants and
                                (int(self.m.geom_contype[g])|int(self.m.geom_conaffinity[g]))>0]
            if not geoms: raise ValueError(f"No physical manipulation geometry: {goal}")
            handle=max(geoms,key=lambda g:float(self.m.geom_rbound[g]))
            p=self.d.geom_xpos[handle]; u=self.d.xpos[self.m.body("rm75_base").id]-p
            u[2]=0; u/=np.linalg.norm(u)+1e-9
            z=-u; x=np.array([0.,0.,1.]); y=np.cross(z,x); y/=np.linalg.norm(y)+1e-9
            rotation=np.column_stack([np.cross(y,z),y,z])
            op={"kind":"articulate","predicate":predicate,"goal":goal,"object":objname,
                "joint_id":j,"joint_name":joints[0],"joint_target":target,
                "handle_geom":handle,"approach_vector":u,"rotation":rotation}
            self.operation=op; self.support_z=workspace; self.prev_intent=None
            return op

    sim=TaskSim()
    transfers=transfer_nonrobot_state(original,sim.m,sim.d)
    base=sim.d.xpos[sim.m.body('rm75_base').id]
    home_target=base+np.asarray(reset_protocol['rm75_neutral_home_base_offset_m'],float)
    home_rotation=np.asarray(reset_protocol['rm75_neutral_home_site_rotation'],float)
    home_position_error=float(np.linalg.norm(sim.tcp()-home_target))
    home_rotation_error=float(np.arccos(np.clip((np.trace(home_rotation@sim.d.site_xmat[sim.sid].reshape(3,3).T)-1)/2,-1,1)))
    if home_position_error>.005 or home_rotation_error>.05:
        raise RuntimeError('Neutral home FK differs across scenes')
    robot_bodies={sim.m.body('rm75_base').id}
    for body in range(sim.m.nbody):
        if int(sim.m.body_parentid[body]) in robot_bodies: robot_bodies.add(body)
    external_penetrations=[]
    for contact in sim.d.contact:
        a,b=int(sim.m.geom_bodyid[contact.geom1]),int(sim.m.geom_bodyid[contact.geom2])
        if (a in robot_bodies)!=(b in robot_bodies) and float(contact.dist)<-.0001:
            external_penetrations.append({'body_a':sim.m.body(a).name,'body_b':sim.m.body(b).name,'distance_m':float(contact.dist)})
    if external_penetrations:
        raise RuntimeError('Neutral robot home intersects the scene: '+json.dumps(external_penetrations))
    oracle=OfficialOracle(env,sim.m,sim.d); sim.oracle=oracle
    metadata={"language":language,"goals":parsed["goal_state"],"initial_index":index,
        "state_shape":list(states.shape),"state_transfer_joints":transfers,
        "mount":list(swap.MOUNT),"initial_success":oracle.check(),
        "robot_home_provenance":"Frozen RM75 neutral joint pose from goal-independent geometric calibration; not Panda joint-number copying",
        "robot_home_position_error_m":home_position_error,"robot_home_rotation_error_rad":home_rotation_error,
        "robot_home_external_penetrations":external_penetrations,
        "observation_protocol":"simulator_geometry_and_language_no_official_answer_goals",
        "initial_state_sha256":__import__('hashlib').sha256(states[index].tobytes()).hexdigest()}
    (output/"binding.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    return sim,oracle,bridge,policy,metadata

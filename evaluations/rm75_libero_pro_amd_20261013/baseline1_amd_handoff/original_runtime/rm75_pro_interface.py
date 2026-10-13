"""Fixed-weight Jev FP4 / RM75 interface for official LIBERO-Pro tasks.

The policy receives simulator geometry, action affordances and the official
language instruction. Official answer goals are used only by the evaluator.
Only robot actuators change physical state after loading an official init.
"""
import os
os.environ.update({"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
    "NUMEXPR_NUM_THREADS":"1","MAX_JOBS":"1","TOKENIZERS_PARALLELISM":"false",
    "MUJOCO_GL":"egl","LP_NUM_THREADS":"1","OPENCV_FFMPEG_THREADS":"1"})
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import time
import types
import re
import urllib.error
from baseline1_exact_query_cache import ExactQueryCache
import numpy as np
import mujoco
import cv2
cv2.setNumThreads(1)
sys.dont_write_bytecode = True
os.environ["LIBERO_CONFIG_PATH"]="/root/autodl-tmp/baseline1_extra3_20261011/libero_config"
sys.path.insert(0,"/root/autodl-tmp/baseline1_extra3_20261011/LIBERO_PRO")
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
    swap=load_module("swap_robot",source/"swap_robot.py")
    render=load_module("libero_rm75_render",source/"libero_rm75_render.py")
    swap.subtree=xml_body_span;render.subtree=xml_body_span
    policy=load_module("libero_rm75_policy",source/"libero_rm75_policy.py")
    env=ControlEnv(bddl_file_name=task["bddl"],use_camera_obs=False,
        has_renderer=False,has_offscreen_renderer=False,camera_heights=128,camera_widths=128)
    env.seed(index)
    env.reset()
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
    seed=np.load(root/"input"/"env_dump.npz")["qpos"][:9]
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
    oracle=OfficialOracle(env,sim.m,sim.d); sim.oracle=oracle
    metadata={"language":language,"goals":parsed["goal_state"],"initial_index":index,
        "state_shape":list(states.shape),"state_transfer_joints":transfers,
        "mount":list(swap.MOUNT),"initial_success":oracle.check(),
        "observation_protocol":"simulator_geometry_and_language_no_official_answer_goals",
        "initial_state_sha256":__import__('hashlib').sha256(states[index].tobytes()).hexdigest()}
    (output/"binding.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    return sim,oracle,bridge,policy,metadata

def choose_operation_once(sim,oracle,bridge,language,rejected):
    def instantiate(goal):
        try:
            if len(goal)==3:
                target_state=oracle.domain.object_states_dict.get(goal[2])
                parent=getattr(target_state,'parent_name',goal[2])
                if parent==goal[1]:
                    raise RejectedSubtask(goal,'An object cannot be moved into or onto itself or its own region.')
            if oracle.atom(goal):
                raise RejectedSubtask(goal,'This observed relation is already satisfied; choose a remaining subtask.')
            return sim.make_operation(goal)
        except (ValueError,KeyError,AttributeError,NotImplementedError) as exc:
            raise InvalidPolicyAction(f'{goal}: {exc}') from exc
    domain=oracle.domain
    objects=[]
    for table in (domain.objects_dict,domain.fixtures_dict):
        for name,obj in table.items():
            lo,hi=sim.bounds(name)
            objects.append({"name":name,"description":name.replace('_',' '),
                "position_xyz_m":sim.center(name).round(4).tolist(),"size_xyz_m":(hi-lo).round(4).tolist()})
    regions=[]
    articulated=[]
    for name,state in domain.object_states_dict.items():
        obj=domain.get_object(getattr(state,'parent_name',name))
        site=domain.object_sites_dict.get(name)
        joints=(getattr(site,'joints',[]) if site else getattr(obj,'joints',[])) or []
        joint_names=[j for j in joints if int(sim.m.joint(j).type[0]) in (2,3)]
        if joint_names:
            articulated.append({"name":name,"description":name.replace('_',' '),
                "joint_positions":{j:float(sim.d.qpos[sim.m.joint(j).qposadr[0]]) for j in joint_names}})
        if site:
            regions.append({"name":name,"description":name.replace('_',' '),
                "position_xyz_m":sim.d.site_xpos[sim.m.site(name).id].round(4).tolist()})
    scene={"task":language,"objects":objects,"regions":regions,"articulated_objects":articulated,
        "completed_manipulations":sim.completed_operations,
        "coordinate_axes":{"x":"forward","y":"left","z":"up"}}
    if rejected:scene['rejected_subtasks']=list(rejected)
    kinds={"on":"Move an object onto a surface, plate, or named spatial region.",
        "in":"Move an object inside a container or drawer.","open":"Open an articulated drawer or door, including before accessing its contents.",
        "close":"Close a drawer or door, after any requested placements inside it.",
        "turnon":"Turn on a stove or physical switch.","turnoff":"Turn off a stove or physical switch.",
        "finish":"The entire language instruction is already complete; no manipulation remains."}
    kind=bridge.system_one(bridge.MODEL,scene,{"operation":bridge.Choice(
        "Use only the language instruction, observed scene and completed manipulations to choose the next subtask. Do not repeat a completed subtask unless its result has been undone.",kinds)},timeout=60).choices['operation'].choice
    if kind=='finish':return None
    sources={x['name']:x['description'] for x in objects if x['name'] in domain.objects_dict} if kind in ('on','in') else {x['name']:x['description'] for x in articulated}
    if not sources:raise InvalidPolicyAction('No action affordances available for selected operation')
    selected_source=bridge.system_one(bridge.MODEL,dict(scene,selected_operation=kind),{'source':bridge.Choice(
        'Select the exact object or articulated region referred to by the language instruction for this next subtask. Resolve between/next-to/not-between using observed positions and other scene objects.',sources)},timeout=60).choices['source'].choice
    goal=[kind,selected_source]
    if kind in ('on','in'):
        targets={x['name']:x['description'] for x in objects+regions if x['name']!=selected_source}
        target=bridge.system_one(bridge.MODEL,dict(scene,selected_operation=kind,selected_source=selected_source),{'target':bridge.Choice(
            'Select the destination surface, object, container region or spatial region from the current language instruction. For a container use its named contain region.',targets)},timeout=60).choices['target'].choice
        goal.append(target)
        # A closed articulated destination is a physical prerequisite, based on
        # the model-selected destination, never the evaluator's answer goal.
        site=domain.object_sites_dict.get(target)
        state=domain.object_states_dict.get(target)
        if site and getattr(site,'joints',[]) and state is not None and not state.is_open():
            return instantiate(['open',target])
    return instantiate(goal)


def remember_completed(sim,goal):
    value=list(goal)
    if value not in sim.completed_operations:sim.completed_operations.append(value)

def choose_operation(sim,oracle,bridge,language):
    # Three planning attempts per selection, declared before the fresh run.
    # The rejected actions come from the model, never the evaluator's goals.
    sim.completed_operations=[g for g in sim.completed_operations if oracle.atom(g)]
    rejected=[]
    for attempt in range(3):
        try:return choose_operation_once(sim,oracle,bridge,language,rejected)
        except RejectedSubtask as exc:
            rejected.append({'goal':exc.goal,'reason':str(exc)})
            print('REJECTED_SUBTASK',json.dumps(rejected[-1]),flush=True)
    raise InvalidPolicyAction('No executable subtask after 3 planning attempts: '+json.dumps(rejected))

def decision(sim,oracle,bridge,language):
    state=sim.state(); op=sim.operation
    if op["kind"]=="place":
        result=bridge.evaluate(state)
        target=np.asarray(result["reference_target_xyz"])+np.array([0.,0.,sim.support_z])
        # A target above the support plane requires a correspondingly safe carry height.
        if result["intent"] in ("lift","carry"):
            target[2]=max(target[2],sim.goal_point()[2]+.16)
        return result,target,state
    p=sim.handle_point(op); tcp=sim.tcp(); held,opening,_=sim.contact_facts(op["object"])
    achieved=oracle.atom(op["goal"])
    facts={"handle_distance_m":float(np.linalg.norm(tcp-p)),"both_fingers_contact":bool(held),
           "fingers_opening_m":opening,"operation_satisfied":achieved,
           "joint_position":float(sim.d.qpos[sim.m.jnt_qposadr[op["joint_id"]]]),"joint_target":op["joint_target"]}
    criteria={"approach":"Handle farther than 3cm; approach with open fingers.",
        "grasp":"At handle within 3cm, not gripped; close fingers around handle.",
        "manipulate":"Handle gripped and operation not satisfied; move along the physical joint path.",
        "release":"Operation satisfied, fingers closed; open fingers in place.",
        "withdraw":"Operation satisfied, fingers open, still near handle; retreat.",
        "finish":"Operation satisfied, fingers open, gripper has retreated."}
    intent=bridge.system_one(bridge.MODEL,{"task":language,"operation":op["predicate"],"facts":facts},
        {"intent":bridge.Choice("Select the next intent using actual contact, distance and joint facts.",criteria)},timeout=60).choices["intent"].choice
    target={"approach":p+op["approach_vector"]*.02,"grasp":p,
        "manipulate":sim.articulation_target(op),"release":tcp,
        "withdraw":p+op["approach_vector"]*.1,"finish":tcp}[intent]
    offset=target-tcp
    questions={a:bridge.Choice(f"Move along {a} toward the target offset {offset[k]:.5f} metres. Positive=positive, negative=negative, under 7mm=stay.",
        {"positive":"Positive offset","negative":"Negative offset","stay":"Already aligned"}) for k,a in enumerate("xyz")}
    questions["fingers"]=bridge.Choice(f"Intent {intent}. grasp/manipulate=close; approach/release/withdraw/finish=open.",{"open":"Open fingers","close":"Close fingers","stay":"Hold current opening"})
    motors=bridge.system_one(bridge.MODEL,{"task":language,"facts":facts},questions,timeout=60)
    return {"intent":intent,"motor":{k:v.choice for k,v in motors.choices.items()},"api_calls":2},target,state

def run_episode(root,task,index,output,max_decisions=100,record_video=False,bind_only=False):
    output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic(); sim,oracle,bridge,policy,metadata=build_episode(root,task,index,output)
    timing={'scene_setup_seconds':time.monotonic()-started,'startup_seconds':0.,
            'model_api_seconds':0.,'control_preparation_seconds':0.,'physics_seconds':0.,
            'render_seconds':0.,'video_write_seconds':0.,'video_frames':0}
    trace=[]; renderer=writer=None; reason="decision_limit"; held_steps=0; prev_grip=None; bad_ik=0
    sim.physics_steps=0
    requests_log=None; original_system_one=bridge.system_one
    query_cache=ExactQueryCache(original_system_one)
    try:
        # The reference LIBERO eval waits ten 20 Hz control steps with an open
        # gripper after loading an init. Keep the RM75 arm at its reset pose.
        startup_began=time.monotonic()
        reset_q=np.array([sim.d.qpos[k] for k in sim.jq])
        warmup_steps=int(round(.5/sim.m.opt.timestep))
        for _ in range(warmup_steps):
            sim.d.ctrl[sim.act]=reset_q+sim.grav_comp()
            sim.d.ctrl[sim.grip]=[sim.r1[1],sim.r2[0]]
            guarded_physics_step(sim)
        metadata['startup_wait_seconds']=.5
        metadata['startup_physics_steps']=sim.physics_steps
        metadata['post_startup_success']=oracle.check()
        timing['startup_seconds']=time.monotonic()-startup_began
        metadata.update(execution_revision=6,planning_attempt_limit=3,exact_query_cache=True,controller_duration='actual_inference_time_plus_reused_HTTP_duration')
        (output/'binding.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
        # Bind and call every relevant predicate before allowing the queue to start.
        for goal in oracle.goals:
            sim.make_operation(goal); oracle.atom(goal)
            json.dumps(sim.state())
        if bind_only:
            return {"binding_pass":True,"success":False,"metadata":metadata,"wall_seconds":time.monotonic()-started}
        requests_log=(output/'model_requests.jsonl').open('w')
        def audited_system_one(model,state,questions,timeout=60):
            began=time.monotonic()
            try:
                response=query_cache(model,state,questions,timeout=min(timeout,60))
            except urllib.error.HTTPError as exc:
                body=exc.read().decode('utf-8',errors='replace')
                requests_log.write(json.dumps({'state':state,'questions':questions,'http_error':exc.code,
                    'error_body':body,'seconds':time.monotonic()-began})+'\n');requests_log.flush()
                raise RuntimeError(f'Model HTTP {exc.code}: {body[:1500]}') from exc
            requests_log.write(json.dumps({'state':state,'questions':questions,
                'answers':{k:{'choice':v.choice,'confidence':v.confidence} for k,v in response.choices.items()},
                'seconds':time.monotonic()-began,**query_cache.last})+'\n');requests_log.flush()
            timing['model_api_seconds']+=time.monotonic()-began
            return response
        bridge.system_one=audited_system_one
        if record_video:
            renderer=mujoco.Renderer(sim.m,640,640)
            writer=cv2.VideoWriter(str(output/"video.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),25,(1280,640))
            if not writer.isOpened():raise RuntimeError("Video writer could not open")
            metadata.update(video_fps=25,video_sampling='simulation_time_at_25fps',execution_revision=6)
        next_video_time=float(sim.d.time)
        sim.operation=None
        q_now=np.array([sim.d.qpos[k] for k in sim.jq])
        with (output/"decisions.jsonl").open("w") as history:
            for step in range(max_decisions):
                official=oracle.check()
                if official:reason="official_goal_reached"; break
                if sim.operation is None or oracle.atom(sim.operation["goal"]):
                    if sim.operation is not None:remember_completed(sim,sim.operation['goal'])
                    op=choose_operation(sim,oracle,bridge,metadata["language"])
                    if op is None:reason='premature_finish';break
                    print("OPERATION",op["goal"],flush=True)
                    held_steps=0; prev_grip=None
                state=sim.state(); t0=time.monotonic(); reused_before=query_cache.reused_seconds
                result,target,state=decision(sim,oracle,bridge,metadata["language"])
                actual_dt=time.monotonic()-t0; dt=actual_dt+query_cache.reused_seconds-reused_before; intent=result["intent"]; motor=result["motor"]
                record={"step":step,"operation":sim.operation["goal"],"state":state,
                        "intent":intent,"motor":motor,"target":target.tolist(),"latency_s":actual_dt,"controller_duration_s":dt,"official_success":official}
                trace.append(record); history.write(json.dumps(record)+"\n"); history.flush()
                print(f"[{step:03d}] intent={intent} operation={sim.operation['goal']} ({dt:.2f}s)",flush=True)
                if intent=="finish":
                    if oracle.atom(sim.operation["goal"]):remember_completed(sim,sim.operation["goal"]);sim.operation=None; continue
                    reason="premature_finish"; break
                clamped=state["both_fingers_contact"] and state["fingers_opening_m"]<state["grip_clamped_limit_m"]
                control_began=time.monotonic()
                held_steps=held_steps+1 if clamped else 0
                if (sim.operation["kind"]=="place" and intent=="lift" and held_steps<4) or (
                    motor["fingers"]=="close" and prev_grip is not None and abs(state["fingers_opening_m"]-prev_grip)>.002):
                    q_goal=q_now.copy(); error=0.; motor=dict(motor); motor["fingers"]="close"
                else:
                    # Use the inferred direction for each axis rather than silently overriding it.
                    offset=target-sim.tcp()
                    for k,a in enumerate("xyz"):
                        direction=motor[a]
                        offset[k]=0. if direction=="stay" else abs(offset[k])*(1 if direction=="positive" else -1)
                    q_goal,error=sim.ik(sim.tcp()+offset,q_now)
                    if error>.05:q_goal=q_now.copy(); bad_ik+=1
                    else:bad_ik=0
                    if bad_ik>=5:reason="unreachable_target"; break
                timing['control_preparation_seconds']+=time.monotonic()-control_began
                n=max(1,min(int(round(dt/(8*sim.m.opt.timestep))),60))
                for frame in range(n):
                    blend=.5-.5*np.cos(np.pi*(frame+1)/n)
                    sim.d.ctrl[sim.act]=q_now+(q_goal-q_now)*blend+sim.grav_comp()
                    if motor["fingers"]=="open":g1,g2=sim.r1[1],sim.r2[0]
                    elif motor["fingers"]=="close":g1,g2=sim.r1[0],sim.r2[1]
                    else:g1,g2=[sim.d.qpos[int(sim.m.jnt_qposadr[int(sim.m.actuator_trnid[a,0])])] for a in sim.grip]
                    sim.d.ctrl[sim.grip]=[g1,g2]
                    physics_began=time.monotonic()
                    for _ in range(8):guarded_physics_step(sim)
                    timing['physics_seconds']+=time.monotonic()-physics_began
                    if renderer and float(sim.d.time)+1e-9>=next_video_time:
                        render_began=time.monotonic()
                        frames=[]
                        for camera in ("agentview","robot0_eye_in_hand"):
                            renderer.update_scene(sim.d,camera=camera); frames.append(renderer.render())
                        timing['render_seconds']+=time.monotonic()-render_began
                        write_began=time.monotonic()
                        writer.write(cv2.cvtColor(np.concatenate(frames,axis=1),cv2.COLOR_RGB2BGR))
                        timing['video_write_seconds']+=time.monotonic()-write_began
                        timing['video_frames']+=1
                        next_video_time+=1/25
                q_now=np.array([sim.d.qpos[k] for k in sim.jq]); prev_grip=state["fingers_opening_m"]; sim.prev_intent=intent
                (output/'timing_live.json').write_text(json.dumps({'decisions_recorded':len(trace),'elapsed_seconds':time.monotonic()-started,'simulation_time_seconds':float(sim.d.time),'timing':timing,'query_cache':query_cache.summary()},indent=2))
                if not np.isfinite(sim.d.qpos).all() or not np.isfinite(sim.d.qvel).all():reason="simulation_nan";break
        success=bool(oracle.check())
        if success:reason="official_goal_reached"
        warnings=simulation_warnings(sim)
        if any(warnings.values()):success=False;reason="simulation_nan"
        np.savez(output/"final_state.npz",qpos=sim.d.qpos,qvel=sim.d.qvel,time=sim.d.time)
        return {"success":success,"failure_category":None if success else reason,"decisions":len(trace),
            "wall_seconds":time.monotonic()-started,"official_goal_status":oracle.status(),"mujoco_warnings":warnings,
            "final_sim_time_s":float(sim.d.time),"physics_steps":sim.physics_steps,
            "metadata":metadata,"timing":timing,"query_cache":query_cache.summary(),"video":str(output/"video.mp4") if record_video else None}
    except SimulationFailure as exc:
        print('SIMULATION_FAILURE',str(exc),flush=True)
        np.savez(output/'failed_state.npz',qpos=sim.d.qpos,qvel=sim.d.qvel,time=sim.d.time)
        return {'success':False,'binding_pass':False,'failure_category':'simulation_nan','error':str(exc),
            'decisions':len(trace),'wall_seconds':time.monotonic()-started,'metadata':metadata,
            'final_sim_time_s':float(sim.d.time),'physics_steps':sim.physics_steps,
            'mujoco_warnings':simulation_warnings(sim),
            'timing':timing,'query_cache':query_cache.summary(),'video':str(output/'video.mp4') if record_video else None}
    except InvalidPolicyAction as exc:
        print('INVALID_POLICY_ACTION',str(exc),flush=True)
        np.savez(output/'final_state.npz',qpos=sim.d.qpos,qvel=sim.d.qvel,time=sim.d.time)
        return {'success':False,'failure_category':'invalid_policy_action','error':str(exc),
            'decisions':len(trace),'wall_seconds':time.monotonic()-started,'metadata':metadata,
            'final_sim_time_s':float(sim.d.time),'physics_steps':sim.physics_steps,
            'official_goal_status':oracle.status(),'timing':timing,'query_cache':query_cache.summary(),'video':str(output/'video.mp4') if record_video else None}
    finally:
        bridge.system_one=original_system_one
        if requests_log:requests_log.close()
        if writer:writer.release()
        if renderer:renderer.close()
        oracle.close()

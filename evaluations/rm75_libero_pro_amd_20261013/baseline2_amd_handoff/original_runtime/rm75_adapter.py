"""Geometry whitelist and bounded actuator control. No goal-directed object selector."""
import itertools
import math
import time
import types
import numpy as np
import mujoco
from protocol import InterfaceFault, PolicyFailure, CONTROL_HZ, PHYSICS_STEPS, TIMESTEP, assert_policy_input, materialized_regions, native_json


def warnings(sim):
    return {mujoco.mjtWarning(i).name: int(sim.d.warning[i].number) for i in range(len(sim.d.warning))}


def health(sim):
    if not all(np.isfinite(x).all() for x in (sim.d.qpos, sim.d.qvel, sim.d.qacc, sim.d.ctrl)):
        raise InterfaceFault("Non-finite physics state")
    if any(warnings(sim).values()):
        raise InterfaceFault("MuJoCo warning: " + str(warnings(sim)))


def descendants(model, body):
    values = {body}
    for i in range(model.nbody):
        if int(model.body_parentid[i]) in values: values.add(i)
    return values


def world_bounds(sim, domain, name):
    if name in domain.parsed_problem["regions"]:
        site = sim.m.site(name)
        p = sim.d.site_xpos[site.id]
        return p.copy(), p.copy()
    obj = domain.get_object(name)
    bodies = descendants(sim.m, sim.m.body(obj.root_body).id)
    corners = np.array(list(itertools.product((-1., 1.), repeat=3)))
    points = []
    for g in range(sim.m.ngeom):
        if int(sim.m.geom_bodyid[g]) not in bodies: continue
        R = sim.d.geom_xmat[g].reshape(3, 3)
        c = sim.d.geom_xpos[g]
        kind = int(sim.m.geom_type[g])
        if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = int(sim.m.geom_dataid[g]); start = int(sim.m.mesh_vertadr[mesh]); n = int(sim.m.mesh_vertnum[mesh])
            points.append(np.asarray(sim.m.mesh_vert[start:start+n]) @ R.T + c)
        elif kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            points.append((corners * sim.m.geom_size[g]) @ R.T + c)
        else:
            points.append(c + corners * float(sim.m.geom_rbound[g]))
    if not points:
        p = sim.d.xpos[sim.m.body(obj.root_body).id]
        return p.copy(), p.copy()
    points = np.concatenate(points)
    return points.min(0), points.max(0)


def configure(sim, oracle):
    sim.m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if abs(float(sim.m.opt.timestep) - TIMESTEP) > 1e-12:
        raise InterfaceFault("Unexpected physics timestep")
    sim.bounds = types.MethodType(lambda self, name: world_bounds(self, oracle.domain, name), sim)
    sim.completed_operations = []
    sim.operation = None
    sim.prev_intent = None
    sim.physics_steps = 0
    return Servo(sim)


def articulated_catalog(sim, domain):
    values = []
    for name, state in sorted(domain.object_states_dict.items()):
        obj_name = getattr(state, "parent_name", name)
        obj = domain.get_object(obj_name)
        site = domain.object_sites_dict.get(name)
        joints = (getattr(site, "joints", []) if site else getattr(obj, "joints", [])) or []
        actual = [j for j in joints if int(sim.m.joint(j).type[0]) in (2, 3)]
        if actual:
            values.append({"name": name, "description": name.replace("_", " "), "object": obj_name,
                           "joint_positions": {j: float(sim.d.qpos[sim.m.joint(j).qposadr[0]]) for j in actual}})
    return values


def observe_scene(sim, domain, instruction):
    objects = []
    for table, movable in ((domain.objects_dict, True), (domain.fixtures_dict, False)):
        for name in sorted(table):
            lo, hi = sim.bounds(name)
            objects.append({"name": name, "description": name.replace("_", " "), "movable": movable,
                            "position_xyz_m": ((lo + hi) / 2).round(5).tolist(), "size_xyz_m": (hi - lo).round(5).tolist()})
    regions = []
    sites = [sim.m.site(i).name for i in range(sim.m.nsite)]
    for name in materialized_regions(domain.parsed_problem["regions"], sites):
        site = sim.m.site(name)
        regions.append({"name": name, "description": name.replace("_", " "),
                        "position_xyz_m": sim.d.site_xpos[site.id].round(5).tolist()})
    scene = {"instruction": instruction, "objects": objects, "regions": regions,
             "articulated": articulated_catalog(sim, domain),
             "completed_model_selected_operations": [list(x) for x in sim.completed_operations],
             "robot": {"tcp_xyz_m": sim.tcp().round(5).tolist(), "world_axes": {"x": "positive world x", "y": "positive world y", "z": "up"}}}
    scene=native_json(scene)
    assert_policy_input(scene)
    return scene


def selected_relation(domain, selected):
    """A model-chosen observable relation, not the task's answer predicate list."""
    return bool(domain._eval_predicate(selected))


def instantiate(sim, domain, selected):
    if selected is None: return None
    if len(selected) == 3:
        state = domain.object_states_dict.get(selected[2])
        parent = getattr(state, "parent_name", selected[2])
        if parent == selected[1]: raise PolicyFailure("Self-containment is physically invalid")
    try:
        if selected_relation(domain, selected): raise PolicyFailure("The model-selected relation is already satisfied")
        op = sim.make_operation(selected)
    except PolicyFailure:
        raise
    except (KeyError, ValueError, AttributeError, NotImplementedError) as exc:
        # A model's unsupported type/argument is a policy error. Predicate or
        # scene binding exceptions on a valid affordance are diagnosed offline.
        raise PolicyFailure("Selected operation is not physically applicable: " + type(exc).__name__) from None
    op["selected"] = list(selected)
    return op


def facts_and_targets(sim, domain, op):
    tcp = sim.tcp().copy()
    satisfied = selected_relation(domain, op["selected"])
    if op["kind"] == "place":
        approach, grasp, wide = sim.waypoints()
        destination = sim.goal_point()
        held, opening, contacts = sim.contact_facts(op["source"])
        source_center = sim.center(op["source"])
        lo, hi = sim.bounds(op["source"])
        transport_z = max(sim.support_z + 0.18, destination[2] + 0.16)
        # Destination is an object-center target. A rim grasp means TCP and
        # object center differ; compensate their currently observed offset.
        attachment_offset = source_center - tcp if held else np.zeros(3)
        carry_tcp = np.array([destination[0], destination[1], transport_z]) - attachment_offset
        lower_tcp = destination - attachment_offset
        if held and not satisfied and float(np.linalg.norm(tcp - lower_tcp)) < .008:
            # Visual and collision surfaces can differ. A bounded, local contact
            # approach continues only for the model-selected lowering intent.
            target_lo,_=sim.bounds(op['target'])
            floor=float(target_lo[2] + (hi[2]-lo[2])/2 - attachment_offset[2])
            lower_tcp[2]=max(floor,float(tcp[2])-.006)
        retreat = np.array([tcp[0],tcp[1],max(tcp[2],destination[2]+.12)])
        targets = {"approach": approach, "descend": grasp, "grasp": grasp,
                   "lift": np.array([tcp[0], tcp[1], transport_z - attachment_offset[2]]),
                   "carry": carry_tcp, "lower": lower_tcp,
                   "release": tcp.copy(), "withdraw": retreat, "subtask_done": tcp.copy()}
        facts = {"selected_relation_satisfied": satisfied, "held_by_both_fingers": bool(held),
                 "fingers_open": opening > 0.06, "opening_m": opening,
                 "near_grasp_point": float(np.linalg.norm(tcp - grasp)) < 0.008,
                 "near_approach_point": float(np.linalg.norm(tcp - approach)) < 0.025,
                 "lowering_in_progress": sim.prev_intent=='lower',
                 "previous_intent": sim.prev_intent,
                 "above_transport_height": bool(source_center[2] >= transport_z - 0.04),
                 "aligned_with_destination_xy": float(np.linalg.norm(source_center[:2] - destination[:2])) < 0.025,
                 "near_destination": float(np.linalg.norm(source_center - destination)) < 0.035,
                 "gripper_withdrawn": tcp[2] >= destination[2] + 0.09,
                 "object_wider_than_gripper": bool(wide), "actual_contact_bodies": sorted(set(contacts)),
                 "source_size_m": (hi-lo).round(5).tolist()}
    else:
        handle = sim.handle_point(op)
        held, opening, contacts = sim.contact_facts(op["object"])
        targets = {"approach": handle + op["approach_vector"] * .02, "grasp": handle,
                   "manipulate": sim.articulation_target(op), "release": tcp.copy(),
                   "withdraw": handle + op["approach_vector"] * .1, "subtask_done": tcp.copy()}
        facts = {"selected_relation_satisfied": satisfied, "held_by_both_fingers": bool(held),
                 "fingers_open": opening > .06, "opening_m": opening,
                 "near_handle": float(np.linalg.norm(tcp-handle)) < .03,
                 "gripper_withdrawn": float(np.linalg.norm(tcp-handle)) > .08,
                 "actual_contact_bodies": sorted(set(contacts))}
    facts=native_json(facts)
    assert_policy_input(facts)
    current_rotation = sim.d.site_xmat[sim.sid].reshape(3, 3)
    _, rotation_error = bounded_rotation(current_rotation, sim._lateral_grasp_rot(), .04)
    facts['gripper_aligned_with_grasp'] = bool(rotation_error < .12)
    assert_policy_input(facts)
    return facts, targets


def motor_context(sim, target, facts):
    offset = np.asarray(target) - sim.tcp()
    axes = {}
    for i, name in enumerate("xyz"):
        axes[name] = {"target_direction": "aligned" if abs(offset[i]) <= .004 else ("positive" if offset[i] > 0 else "negative"),
                      "distance_m": round(float(abs(offset[i])), 5)}
    context = {"axis_facts": axes, "observed_facts": facts}
    assert_policy_input(context)
    return context


def bounded_rotation(current, desired, max_angle):
    """Shortest stable SO(3) step, including the near-180-degree case."""
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, np.asarray(desired @ current.T).reshape(9))
    if quaternion[0] < 0: quaternion *= -1
    vector = quaternion[1:]
    length = float(np.linalg.norm(vector))
    angle = 2 * math.atan2(length, float(quaternion[0]))
    if length < 1e-10: return current.copy(), 0.0
    axis = vector / length
    step = min(angle, max_angle)
    K = np.array([[0.,-axis[2],axis[1]],[axis[2],0.,-axis[0]],[-axis[1],axis[0],0.]])
    delta = np.eye(3) + math.sin(step)*K + (1-math.cos(step))*(K@K)
    return delta @ current, angle


def bounded_joint_target(sim, current_q, ik_q, requested_offset, desired_rotation, *, allow_rotation_deferral=False):
    """Verify FK after joint limiting; local fallback preserves axis directions.

    Coordinate-wise joint clipping destroys an IK solution. Scale joint
    increments together, then check the actual pad-midpoint displacement and
    site rotation in scratch data. A position-priority differential fallback
    handles a distant IK branch without changing the model's requested axes.
    """
    work = mujoco.MjData(sim.m)
    work.qpos[:] = sim.d.qpos
    jq = np.asarray(sim.jq, dtype=int)
    jdof = np.asarray(sim.jdof, dtype=int)
    current_q = np.asarray(current_q, float)
    requested_offset = np.asarray(requested_offset, float)
    def fk(q):
        work.qpos[jq] = q
        mujoco.mj_forward(sim.m, work)
        point = .5 * (work.geom_xpos[sim.pad_ids[0]] + work.geom_xpos[sim.pad_ids[1]])
        return point.copy(), work.site_xmat[sim.sid].reshape(3,3).copy()
    point, rotation = fk(current_q)
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, np.asarray(desired_rotation @ rotation.T).reshape(9))
    if quaternion[0] < 0: quaternion *= -1
    length = float(np.linalg.norm(quaternion[1:]))
    orientation_vector = np.zeros(3) if length < 1e-12 else quaternion[1:] / length * (2 * math.atan2(length,float(quaternion[0])))
    jp = np.zeros((3,sim.m.nv)); jr = np.zeros_like(jp)
    mujoco.mj_jacSite(sim.m,work,jp,jr,sim.sid)
    r = point - work.site_xpos[sim.sid]
    skew = np.array([[0.,-r[2],r[1]],[r[2],0.,-r[0]],[-r[1],r[0],0.]])
    position_jacobian = (jp - skew @ jr)[:,jdof]
    rotation_jacobian = jr[:,jdof]
    inverse = np.linalg.pinv(position_jacobian,rcond=1e-5)
    position_delta = inverse @ requested_offset
    nullspace = np.eye(7) - inverse @ position_jacobian
    differential = position_delta + nullspace @ np.linalg.pinv(rotation_jacobian @ nullspace,rcond=1e-5) @ (orientation_vector - rotation_jacobian @ position_delta)
    candidates=[]
    offset_norm=float(np.linalg.norm(requested_offset))
    for mode,delta in (('IK_SCALED',np.asarray(ik_q,float)-current_q),('LOCAL_POSITION_PRIORITY',differential)):
        maximum=float(np.max(np.abs(delta)))
        if maximum > .1: delta = delta * (.1 / maximum)
        for alpha in (1.,.5,.25,.125,.0625,.03125,.015625):
            q = current_q + alpha * delta
            if not np.isfinite(q).all() or np.any(q < sim.jlo - 1e-9) or np.any(q > sim.jhi + 1e-9): continue
            next_point,next_rotation = fk(q)
            actual=next_point-point
            R=next_rotation@rotation.T
            angle=math.acos(float(np.clip((np.trace(R)-1)/2,-1,1)))
            active=np.abs(requested_offset)>1e-8
            if np.linalg.norm(actual) > .006 + 1e-7 or angle > .04 + 1e-7: continue
            if np.any(actual[active]*np.sign(requested_offset[active]) < -1e-5): continue
            if np.any(np.abs(actual[~active]) > .00025): continue
            if offset_norm>1e-8:
                projection=float(np.dot(actual,requested_offset)/offset_norm)
                if projection <= 1e-8: continue
                if np.linalg.norm(actual)>1e-8 and projection/np.linalg.norm(actual)<.95: continue
            else:
                projection=0.
            after=desired_rotation@next_rotation.T
            remaining=math.acos(float(np.clip((np.trace(after)-1)/2,-1,1)))
            progress=float(np.linalg.norm(orientation_vector))-remaining
            if progress < -1e-5: continue
            score=projection+.001*progress if offset_norm>1e-8 else progress
            candidates.append((score,q,actual,angle,mode,alpha))
    if not candidates and allow_rotation_deferral and offset_norm>1e-8:
        # At a joint boundary, rotating and translating simultaneously can be
        # infeasible. For a free hand only, solve the bounded position step and
        # defer attitude alignment; held grasps retain their orientation rule.
        from scipy.optimize import lsq_linear
        lower=np.maximum(sim.jlo-current_q,-.1)
        upper=np.minimum(sim.jhi-current_q,.1)
        if np.all(lower<upper):
            delta=lsq_linear(position_jacobian,requested_offset,bounds=(lower,upper),tol=1e-10,max_iter=100).x
            for alpha in (1.,.5,.25,.125,.0625,.03125,.015625):
                q=np.clip(current_q+alpha*delta,sim.jlo,sim.jhi)
                if np.max(np.abs(q-current_q))>.1+1e-9: continue
                next_point,next_rotation=fk(q); actual=next_point-point
                angle=math.acos(float(np.clip((np.trace(next_rotation@rotation.T)-1)/2,-1,1)))
                active=np.abs(requested_offset)>1e-8
                if np.linalg.norm(actual)>.006+1e-7 or angle>.04+1e-7: continue
                if np.any(actual[active]*np.sign(requested_offset[active]) < -1e-5): continue
                if np.any(np.abs(actual[~active])>.00025): continue
                projection=float(np.dot(actual,requested_offset)/offset_norm)
                if projection<=1e-8 or projection/max(float(np.linalg.norm(actual)),1e-12)<.95: continue
                candidates.append((projection,q,actual,angle,'LOCAL_BOX_POSITION',alpha))
    if not candidates:
        return current_q.copy(), {'bounded_ik_mode':'HOLD_NO_ADMISSIBLE_TARGET','target_fk_displacement_m':[0.,0.,0.],
                                  'target_rotation_increment_rad':0.,'post_limit_fk_checked':True,'local_fallback_used':False}
    _,q,actual,angle,mode,alpha=max(candidates,key=lambda x:x[0])
    return q,{'bounded_ik_mode':mode,'target_fk_displacement_m':actual.tolist(),'target_rotation_increment_rad':angle,
              'post_limit_fk_checked':True,'local_fallback_used':mode.startswith('LOCAL_'),'joint_delta_scale':alpha,
              'free_hand_rotation_deferred':mode=='LOCAL_BOX_POSITION'}


class Servo:
    def __init__(self, sim):
        self.sim = sim
        self.control_steps = 0
        self.settling_steps = 0
        self.grip_target = np.array([sim.r1[1], sim.r2[0]], float)
        self.held_seconds = 0.0
        self.previous_opening = None
        self.ik_unreachable = 0
        self.physics_wall = 0.0
        self.ik_wall = 0.0
        self.grasp_rotation = None
        self.post_limit_holds = 0
        self.local_ik_fallbacks = 0

    def _advance(self, arm_target, grip_target, settling=False):
        sim = self.sim
        before = float(sim.d.time)
        for _ in range(PHYSICS_STEPS):
            sim.d.ctrl[sim.act] = arm_target + sim.grav_comp()
            sim.d.ctrl[sim.grip] = grip_target
            t = float(sim.d.time)
            mujoco.mj_step(sim.m, sim.d)
            sim.physics_steps += 1
            if abs(float(sim.d.time) - (t + TIMESTEP)) > 1e-8:
                raise InterfaceFault("Physics clock reset")
            health(sim)
        if abs(float(sim.d.time) - before - 1 / CONTROL_HZ) > 1e-8:
            raise InterfaceFault("Control step did not advance exactly 0.05 seconds")
        if settling: self.settling_steps += 1
        else: self.control_steps += 1

    def hold(self, settling=False):
        began = time.monotonic()
        q = np.array([self.sim.d.qpos[k] for k in self.sim.jq])
        self._advance(q, self.grip_target, settling)
        self.physics_wall += time.monotonic() - began

    def execute(self, target, motor, facts, intent):
        sim = self.sim
        q = np.array([sim.d.qpos[k] for k in sim.jq])
        offset = np.asarray(target, float) - sim.tcp()
        # A bounded velocity command follows the model's chosen direction;
        # a wrong sign is neither corrected nor replaced by an oracle action.
        for i, axis in enumerate("xyz"):
            direction = motor[axis]
            distance = min(abs(float(offset[i])), .006)
            offset[i] = 0 if direction == "stay" else distance * (1 if direction == "positive" else -1)
        if np.linalg.norm(offset) > .006:
            offset *= .006 / np.linalg.norm(offset)
        held = bool(facts.get("held_by_both_fingers"))
        self.held_seconds = self.held_seconds + .05 if held else 0.0
        opening = float(facts["opening_m"])
        grip_moving = self.previous_opening is not None and abs(opening - self.previous_opening) > .002
        gate = (intent == "lift" and self.held_seconds < .10) or (motor["fingers"] == "close" and grip_moving)
        ik_began = time.monotonic()
        original_rotation = sim._lateral_grasp_rot
        desired_rotation = original_rotation()
        if held:
            if self.grasp_rotation is None: self.grasp_rotation = sim.d.site_xmat[sim.sid].reshape(3,3).copy()
            desired_rotation = self.grasp_rotation
        else:
            self.grasp_rotation = None
        current_rotation = sim.d.site_xmat[sim.sid].reshape(3,3)
        next_rotation, orientation_error = bounded_rotation(current_rotation,desired_rotation,.04)
        if gate or (np.linalg.norm(offset) < 1e-8 and orientation_error < 1e-3):
            q_goal, residual = q.copy(), 0.0
        else:
            before_q = sim.d.qpos.copy(); before_v = sim.d.qvel.copy(); before_t = float(sim.d.time)
            # Small position commands must not simultaneously require a 180deg
            # attitude change at the initial pose. Bound rotation separately.
            sim._lateral_grasp_rot = lambda: next_rotation
            try:
                q_goal, residual = sim.ik(sim.tcp() + offset, q, iters=2000)
            finally:
                sim._lateral_grasp_rot = original_rotation
            if not np.array_equal(before_q, sim.d.qpos) or not np.array_equal(before_v, sim.d.qvel) or before_t != float(sim.d.time):
                raise InterfaceFault("IK changed live physics state")
            if not np.isfinite(q_goal).all() or not math.isfinite(residual):
                raise InterfaceFault("Non-finite IK output")
            if residual > .05:
                self.ik_unreachable += 1
                q_goal = q.copy()
        hold_command=gate or residual>.05
        q_goal,limit_evidence = bounded_joint_target(sim,q,q_goal,offset if not hold_command else np.zeros(3),next_rotation if not hold_command else current_rotation,allow_rotation_deferral=not held)
        if limit_evidence['bounded_ik_mode']=='HOLD_NO_ADMISSIBLE_TARGET': self.post_limit_holds += 1
        if limit_evidence['local_fallback_used']: self.local_ik_fallbacks += 1
        self.ik_wall += time.monotonic() - ik_began
        if motor["fingers"] == "open": self.grip_target = np.array([sim.r1[1], sim.r2[0]])
        elif motor["fingers"] == "close": self.grip_target = np.array([sim.r1[0], sim.r2[1]])
        elif motor["fingers"] != "stay": raise InterfaceFault("Unknown motor enum")
        began = time.monotonic()
        self._advance(q_goal, self.grip_target)
        self.physics_wall += time.monotonic() - began
        self.previous_opening = opening
        sim.prev_intent = intent
        return {"commanded_tcp_offset_m": offset.tolist(), "ik_position_residual_m": residual,
                "grasp_stability_gate": bool(gate), "orientation_error_rad":orientation_error,"max_orientation_increment_rad":.04,
                "joint_target": q_goal.tolist(), "finger_target": self.grip_target.tolist(),**limit_evidence}

    def summary(self):
        return {"control_steps": self.control_steps, "settling_control_steps": self.settling_steps,
                "physics_steps": self.sim.physics_steps, "physics_wall_seconds": self.physics_wall,
                "ik_wall_seconds": self.ik_wall, "ik_unreachable_commands": self.ik_unreachable,
                "post_limit_holds": self.post_limit_holds, "local_ik_fallbacks": self.local_ik_fallbacks,
                "simulation_seconds_after_settling": self.control_steps / CONTROL_HZ}

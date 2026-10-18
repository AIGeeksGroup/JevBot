"""Language-conditioned visual servoing, inspired by the author's binary demo.

No object coordinates, goal predicates, task IDs, contacts, segmentation or
attachment are available here. Model answers image/semantic questions; the
controller converts them to bounded metric deltas and physical gripper commands.
"""
import copy,math
import numpy as np
TRANSLATION_M=.006
ROTATION_RAD=.04
ACTION_REPEAT=4
INITIAL_STEP=.024
ALIGN_STEP=.003
MAX_VISUAL_ITERATIONS=36
MAX_SUBTASKS=8
AXES=('x','y','z','rx','ry','rz')
class PolicyFailure(RuntimeError):pass

def validate_action(a):
    if set(a)!={'translation_m','rotation_rad','fingers','finish'}:raise ValueError('Metric action fields mismatch')
    for key,cap in [('translation_m',TRANSLATION_M),('rotation_rad',ROTATION_RAD)]:
        value=a[key]
        if len(value)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) for x in value):raise ValueError('Finite 3-vector required')
        if sum(x*x for x in value)**.5>cap+1e-12:raise ValueError('Per-control action exceeds declared norm')
    if a['fingers'] not in ('open','close','stay') or a['finish'] not in ('continue','finish'):raise ValueError('Bad finger/finish value')
def increments(a):validate_action(a);return a['translation_m'],a['rotation_rad']
def action(translation=(0.,0.,0.),rotation=(0.,0.,0.),fingers='stay',finish='continue'):
    a=dict(translation_m=list(translation),rotation_rad=list(rotation),fingers=fingers,finish=finish);validate_action(a);return a
def measured_state(instruction,robot,history,observation_step=0):
    keys={'arm_joint_positions_rad','tcp_xyz_world_m','tcp_site_rotation_world','finger_opening_m'}
    if set(robot)!=keys:raise ValueError('Proprioception schema mismatch')
    def check(x):
        if isinstance(x,(list,tuple)):
            for y in x:check(y)
        elif type(x) not in (int,float) or not math.isfinite(x):raise ValueError('Finite robot measurements required')
    for v in robot.values():check(v)
    return dict(instruction=str(instruction),robot=copy.deepcopy(robot),recent_commanded_actions=copy.deepcopy(history[-3:]),
        observation_step=int(observation_step),image_description='Left panel: actual top orthographic RGB, right is world +X, up is world +Y; black cross is measured gripper XY. Right panel: actual agentview RGB, yellow cross is measured 3D pinch center. Markers use robot calibration only; no objects are labelled.',
        control='World Z is up. A chosen geometric relation drives at most 4 intervals of 0.05 simulation seconds. Translation <=0.006m and rotation <=0.04rad per interval. No target/object coordinates are supplied.')
def question(text,criteria):return dict(type='choice',instructions=text,criteria=criteria)
class Bisection:
    def __init__(self):self.step=INITIAL_STEP;self.signs=[]
    def update(self,sign):
        if sign not in (-1,1):raise ValueError('Binary sign required')
        if self.signs and sign!=self.signs[-1]:self.step/=2
        elif len(self.signs)>=2 and self.signs[-1]==self.signs[-2]==sign:self.step=min(INITIAL_STEP,2*self.step)
        self.signs.append(sign)
        return self.step
    def snapshot(self):return dict(step=self.step,signs=list(self.signs))
def rotation_vector(R):
    import mujoco
    q=np.empty(4);mujoco.mju_mat2Quat(q,np.asarray(R).reshape(9))
    if q[0]<0:q*=-1
    n=float(np.linalg.norm(q[1:]));return np.zeros(3) if n<1e-12 else q[1:]/n*(2*math.atan2(n,float(q[0])))
ORIENTATIONS={
 'down':[[1,0,0],[0,-1,0],[0,0,-1]],
 'front':[[1,0,0],[0,0,1],[0,-1,0]],
 'from_left':[[0,0,1],[1,0,0],[0,1,0]],
 'from_right':[[0,0,-1],[-1,0,0],[0,1,0]],
}
class VisualPolicy:
    def __init__(self,client,workspace_z=0.):
        self.client=client;self.workspace_z=workspace_z;self.phase='plan';self.operation=None;self.feature=None;self.approach=None
        self.completed=[];self.subtask=0;self.target_z=None;self.axes={};self.iterations=0;self.calls=0;self.last_alignment=None
    def snapshot(self):return dict(phase=self.phase,operation=self.operation,feature=self.feature,approach=self.approach,
        completed=copy.deepcopy(self.completed),subtask=self.subtask,target_z=self.target_z,
        axes={k:v.snapshot() for k,v in self.axes.items()},iterations=self.iterations,last_alignment=self.last_alignment)
    def enter(self,phase):self.phase=phase;self.axes={};self.iterations=0;self.target_z=None
    def ask(self,state,images,qs):
        s=copy.deepcopy(state);s['visual_controller']=self.snapshot()
        r=self.client.decide(s,qs,images);return {k:v['choice'] for k,v in r['answers'].items()}
    def _chunk(self,delta=(0.,0.,0.),rot=(0.,0.,0.),fingers='stay',finish='continue',repeat=ACTION_REPEAT):
        d=np.asarray(delta,float)/max(1,repeat);n=float(np.linalg.norm(d))
        if n>TRANSLATION_M:d*=TRANSLATION_M/n
        r=np.asarray(rot,float)/max(1,repeat);n=float(np.linalg.norm(r))
        if n>ROTATION_RAD:r*=ROTATION_RAD/n
        a=action(d.tolist(),r.tolist(),fingers,finish);return dict(action=a,repeat_steps=0 if finish=='finish' else repeat,policy_after=self.snapshot())
    def _binary(self,axis,sign):
        b=self.axes.setdefault(axis,Bisection());return b.update(sign)
    def command(self,state,images):
        self.calls+=1
        # Phase transitions can share an unchanged observation. This loop has
        # a hard guard; every returned physical chunk still consumes its steps.
        for transition in range(16):
            tcp=np.asarray(state['robot']['tcp_xyz_world_m'],float)
            if self.phase=='plan':
                if self.subtask>=MAX_SUBTASKS:raise PolicyFailure('Declared 8-subtask policy budget reached')
                qs={
                 'relation':question('Using the complete instruction, actual images and earlier attempted subtasks, what relation remains to be achieved next? Resolve object identity/spatial qualifiers from the instruction and image; never assume a past attempt succeeded.',
                    dict(transport='An object still needs to be picked up and placed on/in its instructed destination.',open='A drawer or door still needs to be open.',close='A drawer or door still needs to be closed.',activate='A switch/knob still needs to be on.',deactivate='A switch/knob still needs to be off.',complete='The entire instruction appears physically complete.')),
                 'grasp_feature':question('For that next unfinished manipulation, which visible part is suitable for the two-finger gripper?',dict(rim='The near rim of a bowl or wide open container.',handle='The object handle or articulated handle/lever.',body='The sides of a small object body.')),
                 'approach':question('Which grasp approach best matches the visible feature? World axes are shown by the calibrated top image. This selects a canonical hand pose, not an object coordinate.',dict(down='Approach downwards from above.',front='Approach horizontally from the front, towards world +Y.',from_left='Approach horizontally from the left, towards world +X.',from_right='Approach horizontally from the right, towards world -X.'))}
                a=self.ask(state,images,qs)
                if a['relation']=='complete':return self._chunk(finish='finish')
                self.operation=a['relation'];self.feature=a['grasp_feature'];self.approach=a['approach'];self.subtask+=1;self.enter('orient');continue
            if self.phase=='orient':
                current=np.asarray(state['robot']['tcp_site_rotation_world'],float);target=np.asarray(ORIENTATIONS[self.approach],float)
                v=rotation_vector(target@current.T);angle=float(np.linalg.norm(v))
                if angle<.04:self.enter('source_xy');continue
                repeat=min(ACTION_REPEAT,max(1,math.ceil(angle/ROTATION_RAD)));return self._chunk(rot=v,repeat=repeat)
            if self.phase in ('source_xy','destination_xy'):
                if self.iterations>=MAX_VISUAL_ITERATIONS:
                    # As in the author's bounded servo loop, exhausting the
                    # alignment iterations advances the attempt; it does not
                    # manufacture success or discard the failed grasp.
                    self.last_alignment='36_observations_exhausted_alignment_unconfirmed'
                    self.enter('source_z' if self.phase=='source_xy' else 'destination_z');continue
                role=('the '+{'rim':'near graspable rim','handle':'graspable handle or lever','body':'graspable body center'}[self.feature]+' of the next object involved in the unfinished instruction' if self.phase=='source_xy' else 'the placement area required by the instruction for the currently held object')
                qs={'left_right':question('In the LEFT top panel, is '+role+' LEFT or RIGHT of the black gripper-XY cross? Use the instruction to distinguish similar objects.',dict(left='Left.',right='Right.')),
                    'above_below':question('In the LEFT top panel, is '+role+' ABOVE or BELOW the black gripper-XY cross?',dict(above='Above.',below='Below.'))}
                a=self.ask(state,images,qs);sx=-1 if a['left_right']=='left' else 1;sy=1 if a['above_below']=='above' else -1
                dx=self._binary('x',sx);dy=self._binary('y',sy);self.iterations+=1
                if dx<ALIGN_STEP and dy<ALIGN_STEP:
                    self.last_alignment='Binary answer flips reduced step below 3mm; not ground-truth alignment'
                    self.enter('source_z' if self.phase=='source_xy' else 'destination_z');continue
                return self._chunk((sx*dx,sy*dy,0.))
            if self.phase in ('source_z','destination_z'):
                if self.iterations>=MAX_VISUAL_ITERATIONS:
                    self.last_alignment='36_observations_exhausted_alignment_unconfirmed'
                    self.enter('grasp' if self.phase=='source_z' else 'release');continue
                if self.phase=='source_z':
                    text='In the RIGHT front/agentview panel, compare the intended graspable '+self.feature+' of the active object/handle to the yellow pinch-center cross. After horizontal alignment, is the target grasp height above, aligned with (within about 1 cm), or below the pinch center?'
                    labels=dict(above='Target grasp height above pinch center.',aligned='Grasp heights aligned.',below='Target grasp height below pinch center.');mapping={'above':1,'below':-1};next_phase='grasp'
                else:
                    text='In the RIGHT panel, compare the BOTTOM of the held object to the support/inside-placement level required by the instruction at the destination. Is its bottom still above, already at, or below that level? Use the actual image, not an assumed successful grasp.'
                    labels=dict(above='Held object bottom is above placement level.',aligned='Held object is at the placement level.',below='Held object bottom is below placement level.');mapping={'above':-1,'below':1};next_phase='release'
                a=self.ask(state,images,{'height':question(text,labels)})['height']
                if a=='aligned':self.last_alignment='Model reports height aligned';self.enter(next_phase);continue
                sign=mapping[a];distance=self._binary('z',sign);self.iterations+=1
                if distance<ALIGN_STEP:self.last_alignment='Model sign flips reduced height step below 3mm';self.enter(next_phase);continue
                dz=sign*distance
                # Calibrated station plane only; no object surface or goal is
                # inspected. Refuse to command the TCP through the table.
                if dz<0:dz=max(dz,min(0.,self.workspace_z+.015-tcp[2]))
                return self._chunk((0.,0.,dz))
            if self.phase=='grasp':
                self.enter('lift' if self.operation=='transport' else 'articulate');return self._chunk(fingers='close')
            if self.phase in ('lift','withdraw'):
                if self.target_z is None:self.target_z=float(tcp[2]+(.10 if self.phase=='lift' else .06))
                dz=self.target_z-tcp[2]
                if abs(dz)<.004:
                    if self.phase=='lift':self.enter('destination_xy')
                    else:
                        self.completed.append(dict(attempt=self.subtask,relation=self.operation,completion='Controller sequence ended; not ground-truth success'));self.enter('plan')
                    continue
                return self._chunk((0.,0.,dz))
            if self.phase=='articulate':
                qs={'condition':question('Does the actual image show that the current '+self.operation+' relation required by the instruction is already achieved?',dict(yes='The requested state is visibly achieved.',no='The requested state is not yet achieved.'))}
                for axis,words in [('x',('left','right')),('y',('below','above')),('z',('lower','higher'))]:
                    qs['endpoint_'+axis]=question('For the currently grasped handle/lever to reach the requested '+self.operation+' state, where is its intended final position relative to its current position along '+axis+'? In top view +X is right and +Y is up; +Z is physical height. Infer the mechanism from the images.',dict(negative='Final position '+words[0]+'.',aligned='No change on this coordinate.',positive='Final position '+words[1]+'.'))
                a=self.ask(state,images,qs)
                if a['condition']=='yes':self.enter('release');continue
                signs={'negative':-1,'aligned':0,'positive':1};return self._chunk([INITIAL_STEP*signs[a['endpoint_'+axis]] for axis in 'xyz'])
            if self.phase=='release':self.enter('withdraw');return self._chunk(fingers='open')
            raise RuntimeError('Unknown visual-controller phase '+self.phase)
        raise PolicyFailure('Phase-transition guard reached without physical progress')

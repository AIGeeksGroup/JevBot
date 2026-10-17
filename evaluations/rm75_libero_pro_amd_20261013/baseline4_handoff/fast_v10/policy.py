"""Declared zero-shot RGB + proprioception adaptation, using native typed choices.

This is our robot action wrapper, not an official Maincode LIBERO policy.
No object poses, scene catalogs, evaluator predicates, or geometric targets enter
the model input. The controller sees only robot kinematics and selected actions.
"""
import copy,math
AXES=('x','y','z','rx','ry','rz')
TRANSLATION_M=.006
ROTATION_RAD=.04
ACTION_REPEAT=4

def primitives():
    out={}
    for axis in AXES:
        motion='rotate' if axis.startswith('r') else 'translate'
        for name,sign in [('negative','-'),('positive','+')]:
            out[axis+'_'+name]=f'{motion} world {axis[1:] if axis.startswith("r") else axis} {sign}; other axes stay; keep finger target'
    out.update(gripper_open='hold arm position and open fingers',gripper_close='hold arm position and close fingers',hold='hold arm and finger targets',finish='end only if the entire language instruction is physically complete')
    return out

def primitive_action(name):
    if name not in primitives():raise ValueError('Unknown native action choice')
    action={axis:'stay' for axis in AXES};action.update(fingers='stay',finish='continue')
    if name=='finish':action['finish']='finish'
    elif name.startswith('gripper_'):action['fingers']=name.split('_',1)[1]
    elif name!='hold':
        axis,direction=name.split('_',1);action[axis]=direction
    validate_action(action);return action
def questions():
    return {'action':{'type':'choice','instructions':'Choose one robot action to progress on the language instruction using current RGB and measured robot state. The command repeats for up to 4 control intervals (0.20 simulation seconds), then a fresh image is taken. World z points up. Each interval translates 0.006 m or rotates 0.04 rad right-handed on the chosen axis. Gripper commands hold arm position. Finish only when the whole task is physically complete; if uncertain continue controlling.','criteria':primitives()}}
def validate_action(action):
    if not isinstance(action,dict) or set(action)!=set(AXES)|{'fingers','finish'}:raise ValueError('Action fields mismatch')
    for name in AXES:
        if action[name] not in ('negative','stay','positive'):raise ValueError('Bad motion enum')
    if action['fingers'] not in ('open','close','stay') or action['finish'] not in ('finish','continue'):raise ValueError('Bad gripper/termination enum')
def increments(action):
    validate_action(action);sign={'negative':-1.,'stay':0.,'positive':1.}
    def norm_cap(names,cap):
        v=[sign[action[n]]*cap for n in names];length=math.sqrt(sum(x*x for x in v))
        return [x*min(1.,cap/max(length,1e-30)) for x in v]
    return norm_cap(AXES[:3],TRANSLATION_M),norm_cap(AXES[3:],ROTATION_RAD)
def measured_state(instruction,robot,history):
    # Construct rather than filter a simulator scene: unknown fields cannot
    # accidentally slip into the input as tasks are added.
    keys={'arm_joint_positions_rad','tcp_xyz_world_m','tcp_site_rotation_world','finger_opening_m'}
    if set(robot)!=keys:raise ValueError('Proprioception schema mismatch')
    for value in robot.values():
        def check(x):
            if isinstance(x,list):
                for y in x:check(y)
            elif type(x) not in (int,float) or not math.isfinite(x):raise ValueError('Nonfinite robot measurement')
        check(value)
    return {'instruction':str(instruction),'robot':copy.deepcopy(robot),'recent_commanded_actions':copy.deepcopy(history[-3:]),
            'image_description':'Current agentview camera RGB, upright, from the actual RM75 scene.',
            'action_coordinates':'World frame; z up. One primitive repeats up to 4 intervals of 0.05 simulation seconds. Each interval translation <=0.006 m, right-hand rotation <=0.04 rad. Joint limits may cause a recorded hold.'}
class VisualPolicy:
    def __init__(self,client):self.client=client;self.calls=0
    def action(self,state,images):
        answers=self.client.decide(state,questions(),images)['answers']
        result=primitive_action(answers['action']['choice']);self.calls+=1;return result

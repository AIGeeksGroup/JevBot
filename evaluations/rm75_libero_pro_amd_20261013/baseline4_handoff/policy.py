"""Declared zero-shot RGB + proprioception adaptation, using native typed choices.

This is our robot action wrapper, not an official Maincode LIBERO policy.
No object poses, scene catalogs, evaluator predicates, or geometric targets enter
the model input. The controller sees only robot kinematics and selected actions.
"""
import copy,math
AXES=('x','y','z','rx','ry','rz')
TRANSLATION_M=.006
ROTATION_RAD=.04
def questions():
    out={}
    for axis in AXES:
        rotation=axis.startswith('r');direction=axis[1:] if rotation else axis
        motion=('right-hand rotation about' if rotation else 'translation along')+' world '+direction
        out[axis]={'type':'choice','instructions':f'Choose the next small end-effector {motion} to accomplish the language instruction using the current RGB image and measured robot state. All axis choices execute together. Choose stay when no change on this axis is needed.',
            'criteria':{'negative':f'Negative {motion}.','stay':'Zero increment on this axis.','positive':f'Positive {motion}.'}}
    out['fingers']={'type':'choice','instructions':'Choose the parallel gripper action for the next control interval.',
        'criteria':{'open':'Open the gripper.','close':'Close the gripper.','stay':'Keep the current finger target.'}}
    out['finish']={'type':'choice','instructions':'Has the entire instruction already been physically completed? The instruction alone is not evidence of completion. If uncertain, continue.',
        'criteria':{'continue':'Continue controlling the robot.','finish':'The whole task is already complete; end the episode.'}}
    return out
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
            'action_coordinates':'World frame, z points up. Translation vector norm <=0.006 m and right-hand rotation vector norm <=0.04 rad per 0.05 simulation seconds. Robot joint limits can cause a recorded hold.'}
class VisualPolicy:
    def __init__(self,client):self.client=client;self.calls=0
    def action(self,state,images):
        answers=self.client.decide(state,questions(),images)['answers']
        result={k:a['choice'] for k,a in answers.items()};validate_action(result);self.calls+=1;return result

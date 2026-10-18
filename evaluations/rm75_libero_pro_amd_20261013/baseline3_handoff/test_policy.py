"""Controller regression checks; synthetic vision is never scored or deployed."""
import copy,unittest,math
import numpy as np
from policy import *
def state():return measured_state('pick up the bowl and put it on the plate',dict(arm_joint_positions_rad=[0.]*7,
    tcp_xyz_world_m=[0.,0.,.3],tcp_site_rotation_world=ORIENTATIONS['down'],finger_opening_m=.08),[])
class Vision:
    def __init__(self,operation='transport'):self.n=0;self.calls=[];self.operation=operation
    def decide(self,state,qs,images):
        self.calls.append((copy.deepcopy(state),copy.deepcopy(qs)));self.n+=1;answers={}
        phase=state['visual_controller']['phase']
        for key,q in qs.items():
            if key=='relation':choice=self.operation
            elif key=='grasp_feature':choice='rim'
            elif key=='approach':choice='down'
            elif key=='left_right':choice='left' if self.n%2 else 'right'
            elif key=='above_below':choice='above' if self.n%2 else 'below'
            elif key=='height':choice='aligned'
            elif key=='condition':choice='yes'
            else:choice='aligned'
            assert choice in q['criteria'];answers[key]={'choice':choice}
        return {'answers':answers}
class Checks(unittest.TestCase):
    def test_bisection_matches_author_flip_halving_and_repeat_doubling(self):
        b=Bisection();self.assertEqual([b.update(x) for x in [1,-1,1,-1]], [.024,.012,.006,.003])
        self.assertEqual(b.update(-1),.003);self.assertEqual(b.update(-1),.006)
    def test_no_object_geometry_enters_observation(self):
        s=state();self.assertNotIn('objects',s);self.assertNotIn('goal_state',s)
        with self.assertRaises(ValueError):measured_state('x',dict(goal_state=['answer']),[])
    def test_semantic_plan_is_not_motor_command_selection(self):
        v=Vision();p=VisualPolicy(v);c=p.command(state(),['actual image supplied by worker'])
        self.assertEqual(p.operation,'transport');self.assertEqual(p.phase,'source_xy');self.assertEqual(c['repeat_steps'],4)
        self.assertEqual(set(v.calls[0][1]),{'relation','grasp_feature','approach'})
        self.assertLessEqual(max(len(q['criteria']) for q in v.calls[0][1].values()),16)
    def test_all_supported_operations_reach_real_gripper_command(self):
        for operation in ['transport','open','close','activate','deactivate']:
            v=Vision(operation);p=VisualPolicy(v);s=state();seen=[]
            for _ in range(8):
                c=p.command(s,['image']);seen.append(c['action']['fingers'])
                if 'close' in seen:break
            self.assertIn('close',seen);self.assertEqual(p.phase,'lift' if operation=='transport' else 'articulate')
    def test_z_source_and_destination_have_opposite_visual_sign_mapping(self):
        class Height(Vision):
            def decide(self,s,qs,im):return {'answers':{'height':{'choice':'above'}}}
        for phase,sign in [('source_z',1),('destination_z',-1)]:
            p=VisualPolicy(Height());p.phase=phase;p.feature='rim';p.operation='transport'
            c=p.command(state(),['image']);self.assertGreater(c['action']['translation_m'][2]*sign,0)
    def test_floor_is_hold_not_reverse_correction(self):
        class Height(Vision):
            def decide(self,s,qs,im):return {'answers':{'height':{'choice':'below'}}}
        p=VisualPolicy(Height(),workspace_z=.3);p.phase='source_z';p.feature='body';p.operation='transport'
        c=p.command(state(),['image']);self.assertEqual(c['action']['translation_m'][2],0.)
    def test_canonical_hand_frames_are_proper_rotations(self):
        for R in ORIENTATIONS.values():self.assertTrue(np.allclose(np.array(R).T@R,np.eye(3)));self.assertAlmostEqual(np.linalg.det(R),1.)
    def test_metric_diagonal_norm_and_real_repeat_budget(self):
        p=VisualPolicy(Vision());c=p._chunk((.024,.024,.024));self.assertAlmostEqual(np.linalg.norm(c['action']['translation_m']),.006)
        self.assertEqual(c['repeat_steps'],4)
    def test_model_finish_cannot_report_official_success(self):
        c=VisualPolicy(Vision('complete')).command(state(),['image']);self.assertEqual(c['action']['finish'],'finish');self.assertEqual(c['repeat_steps'],0)
    def test_subtask_budget_is_a_policy_failure(self):
        p=VisualPolicy(Vision());p.subtask=8
        with self.assertRaises(PolicyFailure):p.command(state(),['image'])
    def test_servo_limit_advances_attempt_without_declaring_alignment_success(self):
        v=Vision();p=VisualPolicy(v);p.phase='source_xy';p.iterations=36;p.operation='transport';p.feature='body'
        c=p.command(state(),['image']);self.assertEqual(c['action']['fingers'],'close')
        self.assertEqual(set(v.calls[0][1]),{'height'})
if __name__=='__main__':unittest.main(verbosity=2)

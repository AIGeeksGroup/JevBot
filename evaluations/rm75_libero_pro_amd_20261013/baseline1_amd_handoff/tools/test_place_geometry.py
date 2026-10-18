"""Actual bridge/decision functions, mocked model only; no paid requests or GPU."""
import ast
import copy
from pathlib import Path
import types
import unittest

import numpy as np
from b1_place_geometry import patch_bridge,assert_relative_frame,carrying_height

PACKAGE=Path(__file__).resolve().parents[1]
bridge=types.ModuleType('placement_test_bridge')
exec(compile(patch_bridge((PACKAGE/'original_runtime/source/libero_bridge.py').read_text(encoding='utf-8')),'patched_bridge','exec'),bridge.__dict__)


def state(origin=.8984):
    tcp=[.04,.01,.208];source=[.07,.045,.182];goal=[.0575,.0387,.06]
    world=lambda p:[p[0],p[1],p[2]+origin]
    return dict(task='move the selected object to the selected target',task_mode='place',operation='place',
        coordinate_frame='support_relative',support_origin_world_xyz_m=[0,0,origin],
        tcp_xyz=tcp,cube_xyz=source,goal_cube_center_xyz=goal,
        tcp_world_xyz_m=world(tcp),source_world_xyz_m=world(source),target_center_world_xyz_m=world(goal),
        both_fingers_contact=True,cube_on_goal=False,fingers_opening_m=.0044,cube_contacts=[],previous_intent='carry')


class PlaceTests(unittest.TestCase):
    def test_relative_frame_is_valid_above_one_metre(self):
        value=state();value['tcp_xyz'][2]=1.028;value['tcp_world_xyz_m'][2]=1.9264
        assert_relative_frame(value)

    def test_mixed_world_tcp_and_relative_objects_is_rejected(self):
        value=state();value['tcp_xyz'][2]+=.8984
        with self.assertRaisesRegex(ValueError,'Mixed world/relative'):assert_relative_frame(value)

    def test_scene_height_translation_does_not_change_relative_motor_target(self):
        for intent in ('approach','grasp','lift','carry','lower','release','withdraw','finish'):
            _,a=bridge.motor_context(state(.7),intent);_,b=bridge.motor_context(state(1.4),intent)
            np.testing.assert_array_equal(a,b)

    def test_carry_height_is_resolved_before_model_motor_request(self):
        value=state();context,target=bridge.motor_context(value,'carry')
        self.assertAlmostEqual(carrying_height(value),.22)
        self.assertAlmostEqual(target[2]-value['tcp_xyz'][2],.038)
        self.assertEqual(context['target_relative_to_gripper']['z'],'up')

    def test_lift_keeps_original_six_centimetre_limit(self):
        value=state();value['cube_xyz'][2]=.02;value['source_world_xyz_m'][2]=.9184
        _,target=bridge.motor_context(value,'lift')
        self.assertAlmostEqual(target[2]-value['tcp_xyz'][2],.06)

    def test_lower_is_bounded_and_preserves_grasp_offset(self):
        value=state();_,target=bridge.motor_context(value,'lower')
        np.testing.assert_allclose(target-np.array(value['tcp_xyz']),[-.0125,-.0063,-.03])

    def test_model_intent_and_motor_choices_are_never_replaced(self):
        calls=[]
        def call(model,state,questions,**kwargs):
            calls.append((copy.deepcopy(state),questions))
            values={'intent':'lift'} if 'intent' in questions else {'x':'stay','y':'stay','z':'negative','fingers':'close'}
            return types.SimpleNamespace(choices={k:types.SimpleNamespace(choice=v,confidence=.5) for k,v in values.items()})
        old=bridge.system_one;bridge.system_one=call
        try:result=bridge.evaluate(state())
        finally:bridge.system_one=old
        self.assertEqual(result['intent'],'lift')
        self.assertEqual(result['motor']['z'],'negative')
        self.assertEqual(len(calls),2)
        self.assertEqual(calls[1][0]['target_offset_m'],result['motor_request_state']['target_offset_m'])

    def test_generated_decision_uses_exact_model_target_with_one_frame_conversion(self):
        # Mirror the deliberate adapter patch and exercise its real function.
        text=(PACKAGE/'original_runtime/rm75_pro_interface.py').read_text(encoding='utf-8')
        old='        # A target above the support plane requires a correspondingly safe carry height.\n        if result["intent"] in ("lift","carry"):\n            target[2]=max(target[2],sim.goal_point()[2]+.16)\n'
        self.assertEqual(text.count(old),1);text=text.replace(old,'')
        tree=ast.parse(text);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='decision')
        namespace={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),'patched_decision','exec'),namespace)
        value=state();_,relative=bridge.motor_context(value,'carry')
        model_result={'reference_target_xyz':relative.tolist(),'intent':'carry'}
        sim=types.SimpleNamespace(operation={'kind':'place'},support_z=.8984,state=lambda:value,
            goal_point=lambda:(_ for _ in ()).throw(AssertionError('No post-model target adjustment')))
        result,target,_=namespace['decision'](sim,None,types.SimpleNamespace(evaluate=lambda s:model_result),'task')
        np.testing.assert_allclose(target,relative+np.array([0,0,.8984]))
        self.assertIs(result,model_result)


if __name__=='__main__':unittest.main(verbosity=2)

"""Test policy loop guards, exact cache inputs and unchanged physics control."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from baseline1_exact_query_cache import ExactQueryCache

tree=ast.parse((ROOT/'rm75_pro_interface.py').read_text())
names={'InvalidPolicyAction','RejectedSubtask','choose_operation_once','choose_operation','remember_completed'}
selected=ast.Module(body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names],type_ignores=[])
ns={'np':np,'json':json}
exec(compile(selected,'tested_interface_selection','exec'),ns)

class LoopTests(unittest.TestCase):
    def fixture(self,answers,satisfied=()):
        class Oracle:
            @property
            def goals(self):raise AssertionError('Answer goals must not reach selection')
            def atom(self,g):return tuple(g) in self.satisfied
        oracle=Oracle();oracle.satisfied=set(satisfied)
        oracle.domain=types.SimpleNamespace(objects_dict={'basket_1':object(),'soup_1':object()},fixtures_dict={},
            object_states_dict={'basket_1_contain_region':types.SimpleNamespace(parent_name='basket_1')},
            object_sites_dict={'basket_1_contain_region':types.SimpleNamespace(joints=[])},
            get_object=lambda name:types.SimpleNamespace(joints=[]))
        sim=types.SimpleNamespace(completed_operations=[],operation=None,
            bounds=lambda name:(np.zeros(3),np.ones(3)),center=lambda name:np.zeros(3),
            m=types.SimpleNamespace(site=lambda name:types.SimpleNamespace(id=0)),
            d=types.SimpleNamespace(site_xpos=np.zeros((1,3))))
        def make(goal):
            sim.operation={'goal':goal,'kind':'place'}
            return sim.operation
        sim.make_operation=make
        inputs=[];it=iter(answers)
        def call(model,state,questions,timeout):
            inputs.append(state)
            key=next(iter(questions));value=next(it)
            assert value in questions[key]['criteria'],(key,value)
            return types.SimpleNamespace(choices={key:types.SimpleNamespace(choice=value)})
        bridge=types.SimpleNamespace(MODEL='frozen',system_one=call,Choice=lambda instructions,criteria:{'instructions':instructions,'criteria':criteria})
        return sim,oracle,bridge,inputs

    def test_self_container_feedback_then_actual_action(self):
        sim,o,b,inputs=self.fixture(['in','basket_1','basket_1_contain_region','in','soup_1','basket_1'])
        op=ns['choose_operation'](sim,o,b,'move soup into basket')
        self.assertEqual(op['goal'],['in','soup_1','basket_1'])
        self.assertEqual(len(inputs),6)
        self.assertEqual(inputs[3]['rejected_subtasks'][0]['goal'],['in','basket_1','basket_1_contain_region'])

    def test_noop_bound_without_motor_calls_or_success(self):
        sim,o,b,inputs=self.fixture(['in','soup_1','basket_1']*3,[('in','soup_1','basket_1')])
        with self.assertRaisesRegex(ns['InvalidPolicyAction'],'3 planning attempts'):
            ns['choose_operation'](sim,o,b,'multi-step instruction')
        self.assertEqual(len(inputs),9)
        self.assertIsNone(sim.operation)

    def test_completion_deduplicates_and_can_be_undone(self):
        sim,o,b,inputs=self.fixture(['finish'])
        g=['in','soup_1','basket_1']
        ns['remember_completed'](sim,g);ns['remember_completed'](sim,g)
        self.assertEqual(sim.completed_operations,[g])
        self.assertIsNone(ns['choose_operation'](sim,o,b,'remaining instruction'))
        self.assertEqual(inputs[0]['completed_manipulations'],[])

class CacheTests(unittest.TestCase):
    def test_exact_inputs_copy_and_model_changes(self):
        calls=[]
        def call(model,state,questions,timeout):
            calls.append((model,state,questions))
            return {'choices':{'x':'positive'}}
        cache=ExactQueryCache(call)
        first=cache('m',{'x':1},{'x':{'positive':'a'}})
        first['choices']['x']='mutated'
        self.assertEqual(cache('m',{'x':1},{'x':{'positive':'a'}})['choices']['x'],'positive')
        cache('m',{'x':1.00000000001},{'x':{'positive':'a'}})
        cache('m2',{'x':1},{'x':{'positive':'a'}})
        cache('m',{'x':1},{'x':{'positive':'b'}})
        self.assertEqual(len(calls),4)
        self.assertEqual(cache.summary()['cache_hits'],1)

    def test_order_is_preserved_and_errors_not_cached(self):
        calls=[]
        def call(model,state,questions,timeout):
            calls.append(1)
            if state.get('bad'):raise RuntimeError('HTTP failure')
            return {}
        cache=ExactQueryCache(call)
        cache('m',{'x':1,'y':2},{})
        cache('m',{'y':2,'x':1},{})
        for _ in range(2):
            with self.assertRaises(RuntimeError):cache('m',{'bad':True},{})
        self.assertEqual(len(calls),4)
        self.assertEqual(cache.summary()['http_requests'],2)

    def test_virtual_duration_keeps_saturated_control_frames(self):
        # The first stored HTTP latency plus real lookup time restores the
        # original controller budget instead of reducing it to one frame.
        cache=ExactQueryCache(lambda *a,**k:{})
        cache('m',{},{});key=next(iter(cache.entries));cache.entries[key]=({},2.)
        before=cache.reused_seconds;cache('m',{},{});actual=.001
        effective=actual+cache.reused_seconds-before
        self.assertEqual(max(1,min(round(effective/(8*.002)),60)),60)

def physics_ast_check(old_path):
    old=ast.parse(Path(old_path).read_text())
    current=ast.parse((ROOT/'rm75_pro_interface.py').read_text())
    def main(t):return next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='run_episode')
    def frame(t):return next(n for n in ast.walk(main(t)) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='frame')
    assert ast.dump(frame(old))==ast.dump(frame(current)),'Actuator, substep or rendering loop changed'
    def guarded(t):return next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='guarded_physics_step')
    assert ast.dump(guarded(old))==ast.dump(guarded(current)),'Actual physics or numerical guard changed'
    return {'status':'PASS','actuator_physics_loop_ast_identical':True,'guarded_mj_step_ast_identical':True}

if __name__=='__main__':
    if len(sys.argv)>1:
        print(json.dumps(physics_ast_check(sys.argv.pop(1))))
    unittest.main()

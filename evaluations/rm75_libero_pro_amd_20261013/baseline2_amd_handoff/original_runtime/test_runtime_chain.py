"""Real scene inputs through the entire typed chain, using an offline fixture.

No HTTP, additional paid robot episode, dynamics progression, or score is produced.
"""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MAX_JOBS','LP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[n]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='glfw',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
import argparse
import json
from pathlib import Path
import sys
from protocol import assert_policy_input, atomic_json


def run(root):
    os.environ['BASELINE2_ROOT']=str(root)
    import numpy as np
    from rm75_adapter import configure, observe_scene, facts_and_targets, motor_context
    import rm75_binding
    from jev_policy import JevPolicy
    from cloud_client import TypeSafeClient
    from protocol import subtask_complete, native_json
    from jev_policy import PLACE_INTENTS
    import types
    exported=native_json({'contact':np.bool_(True),'position':np.float64(.25),'count':np.int32(2)})
    assert type(exported['contact']) is bool and type(exported['position']) is float and type(exported['count']) is int
    assert_policy_input(exported); json.dumps(exported,allow_nan=False)
    # Analytical counterexamples exercise progress without optimizing Pro score.
    class GeometryFixture:
        sid=0
        support_z=0.0
        prev_intent=None
        def __init__(self,held=False):
            self.held=held; self.point=np.array([0.,0.,.06])
            self.d=types.SimpleNamespace(site_xmat=np.array([np.eye(3).reshape(9)]))
        def tcp(self): return self.point.copy()
        def center(self,name): return np.array([.04,0.,.0]) if self.held else np.zeros(3)
        def bounds(self,name): return (np.array([-.05,-.05,-.02]),np.array([.05,.05,.02])) if name=='source' else (np.array([.35,.05,0.]),np.array([.45,.15,.02]))
        def waypoints(self): return np.array([0.,0.,.06]),np.zeros(3),True
        def goal_point(self): return np.array([.4,.1,.04])
        def contact_facts(self,name): return self.held,.08 if not self.held else .02,[]
        def _lateral_grasp_rot(self): return np.eye(3)
    domain=types.SimpleNamespace(_eval_predicate=lambda g:False)
    op={'kind':'place','source':'source','target':'target','selected':['on','source','target']}
    synthetic=GeometryFixture(False)
    facts,targets=facts_and_targets(synthetic,domain,op)
    assert facts['near_approach_point'] and not facts['near_grasp_point']
    assert 'descend' in PLACE_INTENTS and targets['descend'][2]<synthetic.tcp()[2]
    assert motor_context(synthetic,targets['descend'],facts)['axis_facts']['z']['target_direction']=='negative'
    synthetic=GeometryFixture(True)
    facts,targets=facts_and_targets(synthetic,domain,op)
    attachment=synthetic.center('source')-synthetic.tcp()
    assert np.allclose((targets['carry']+attachment)[:2],synthetic.goal_point()[:2])
    assert np.allclose(targets['lower']+attachment,synthetic.goal_point())
    assert not subtask_complete({'selected_relation_satisfied':True,'fingers_open':False,'gripper_withdrawn':False})
    assert subtask_complete({'selected_relation_satisfied':True,'fingers_open':True,'gripper_withdrawn':True})
    tasks=json.loads((root/'tasks.json').read_text())
    folder=root/'request_chain_validation'; folder.mkdir(exist_ok=False)
    contexts=0; fixtures=0; records=[]
    cases=[(0,0),(10,0),(20,0),(30,0),(26,14),(0,25),(43,3)]
    def fake(payload):
        # Actual wire encoding must succeed on every real scene/fact context.
        json.loads(json.dumps(payload,allow_nan=False))
        answers={}
        for name,q in payload['questions'].items():
            selected=next(iter(q['criteria']))
            if name=='intent': selected='approach'
            if name in 'xyz': selected='stay'
            if name=='fingers': selected='open'
            answers[name]={'type':'choice','choice':selected,'probabilities':{o:1.0 if o==selected else 0.0 for o in q['criteria']},'confidence':1.0}
        return {'model':'jev-1.13.0','answers':answers,'usage':{'input_tokens':0,'output_tokens':0}}
    for tid,init in cases:
        out=folder/('task_%02d_init_%02d'%(tid,init)); out.mkdir()
        sim,oracle,_,_,metadata=rm75_binding.build_episode(root,tasks[tid],init,out)
        try:
            configure(sim,oracle)
            scene=observe_scene(sim,oracle.domain,metadata['language'])
            json.loads(json.dumps(scene,allow_nan=False)); assert_policy_input(scene)
            client=TypeSafeClient('jev-1.13.0',100,transport=fake)
            policy=JevPolicy(client,7)
            try: policy.plan(scene,[])
            except Exception as exc:
                from protocol import PolicyFailure
                if not isinstance(exc,PolicyFailure): raise
            # Coverage auditor chooses declared predicates only to exercise the
            # schema. No answer metadata is supplied to the model-facing policy.
            for selected in oracle.goals:
                op=sim.make_operation(selected); op['selected']=list(selected)
                facts,targets=facts_and_targets(sim,oracle.domain,op)
                json.loads(json.dumps(facts,allow_nan=False)); assert_policy_input(facts)
                policy.intent(op,facts)
                for intent,target in targets.items():
                    context=motor_context(sim,target,facts)
                    json.loads(json.dumps(context,allow_nan=False)); assert_policy_input(context)
                    policy.motor('approach' if intent=='subtask_done' else intent,context)
                    contexts+=1
            # The original bug must be caught before any request count advances.
            before=client.requests
            try: policy.ask({'flag':np.bool_(True)},{'x':{'type':'choice','instructions':'choose','criteria':{'a':'a','b':'b'}}})
            except Exception as exc:
                from protocol import InterfaceFault
                assert isinstance(exc,InterfaceFault)
            else: raise AssertionError('NumPy scalar bypassed native JSON validation')
            assert client.requests==before
            fixtures+=client.requests
            records.append({'task_index':tid,'init_index':init,'status':'PASS','fixture_requests':client.requests,'physics_steps':sim.physics_steps})
        finally: oracle.close()
    value={'status':'PASS','real_scene_cases':len(cases),'motor_contexts_encoded':contexts,'offline_fixture_requests':fixtures,
           'cloud_requests':0,'physics_steps_during_request_chain':0,'numpy_bool_pretransport_rejection':True,
           'hover_to_descend_progress':True,'off_center_grasp_destination_compensation':True,'release_before_compound_subtask_transition':True,'cases':records}
    atomic_json(root/'REQUEST_CHAIN_VALIDATED.json',value)
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); args=p.parse_args()
    print(json.dumps(run(Path(args.root).resolve()),indent=2))

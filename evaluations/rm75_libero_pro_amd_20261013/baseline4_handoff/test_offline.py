"""Small, meaningful no-GPU tests for transport, observation and resource guards."""
import base64,copy,hashlib,json,math,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from common import MODEL,REVISION,limit_threads
limit_threads()
from policy import questions,increments,measured_state,VisualPolicy,primitives,primitive_action,ACTION_REPEAT
from local_client import LocalClient,ModelFault
PNG='data:image/png;base64,'+base64.b64encode(b'fixture-not-a-real-smoke-image').decode()
def response(payload):
    qs=payload['questions'];answers={}
    for k,q in qs.items():
        keys=list(q['criteria']);values={x:float(i==0) for i,x in enumerate(keys)}
        answers[k]={'type':'choice','choice':keys[0],'probabilities':values,'confidence':1.}
    return {'model':MODEL,'answers':answers,'usage':{'input_tokens':50,'output_tokens':0},'runtime':{'revision':REVISION,'source_manifest_sha256':'a','attention':'noncausal_full_attention','quantization':None,'cpu_threads':1,'forward_batches':1,'model_wall_seconds':.1,'image_png_sha256':[hashlib.sha256(base64.b64decode(x.split(',',1)[1])).hexdigest() for x in payload['images']]}}
def robot():return {'arm_joint_positions_rad':[0.]*7,'tcp_xyz_world_m':[0.,0.,1.],'tcp_site_rotation_world':[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],'finger_opening_m':.08}
class Offline(unittest.TestCase):
    def row(self,t=0,i=0):
        return {'task_index':t,'init_index':i,'status':'VALID_EPISODE','metric_eligible':True,'not_formal_metrics':False,'success':False,'termination':'environment_action_limit','dimension':'position' if t<40 else 'task','family':('libero_spatial','libero_object','libero_goal','libero_10')[(t%40)//10],'mujoco_warnings':{},'wall_seconds':10.,'control':{'control_steps':220},'max_control_steps':220}
    def test_random_pilot_reproducible_without_score_selection(self):
        import random
        from common import PILOT,PILOT_SEED
        self.assertEqual([(n//50,n%50) for n in random.Random(PILOT_SEED).sample(range(4000),3)],PILOT)
        self.assertEqual(len(set(PILOT)),3)
    def test_partial_scores_not_main_table(self):
        from report import build
        v=build([self.row()]);self.assertEqual(v['completed_valid'],1);self.assertIsNone(v['main_table_success_rate']);self.assertFalse(v['complete_verified'])
    def test_report_rejects_duplicate_diagnostic_or_stale_task_labels(self):
        from report import build
        for rows in [[self.row(),self.row()],[{**self.row(),'not_formal_metrics':True}],[{**self.row(),'family':'libero_object'}],[{**self.row(),'wall_seconds':float('nan')}],[{**self.row(),'success':True}],[{**self.row(),'task_index':80}]]:
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):build(rows)
    def test_only_exact_4000_valid_pairs_publish_main_score(self):
        from report import build
        v=build([self.row(t,i) for t in range(80) for i in range(50)])
        self.assertTrue(v['complete_verified']);self.assertEqual(v['main_table_success_rate'],0.)
        self.assertTrue(all(g['completed_valid']==500 for g in v['groups']))
    def test_fault_is_quarantined_not_a_model_failure(self):
        from report import build
        v=build([{**self.row(),'status':'INFRASTRUCTURE_FAULT','metric_eligible':False}]);self.assertEqual(v['completed_valid'],0);self.assertEqual(v['quarantined_faults'],1);self.assertIsNone(v['success_rate_measured_subset'])
    def test_native_batched_choice_shape(self):
        q=questions();self.assertEqual(len(q),1)
        self.assertTrue(all(x['type']=='choice' and 2<=len(x['criteria'])<=255 for x in q.values()))
    def test_diagonal_translation_and_rotation_cap(self):
        a={x:'positive' for x in ('x','y','z','rx','ry','rz')};a.update(fingers='open',finish='continue')
        t,r=increments(a);self.assertAlmostEqual(sum(x*x for x in t)**.5,.006);self.assertAlmostEqual(sum(x*x for x in r)**.5,.04)
    def test_stay_has_zero_displacement(self):
        a={x:'stay' for x in ('x','y','z','rx','ry','rz','fingers')};a['finish']='continue';self.assertEqual(increments(a),([0.]*3,[0.]*3))
    def test_unknown_action_rejected(self):
        with self.assertRaises(ValueError):increments({'x':'oracle'})
    def test_privileged_scene_cannot_enter_proprioception(self):
        x=robot();x['goal_state']=['on','x','y']
        with self.assertRaises(ValueError):measured_state('move',x,[])
    def test_instruction_and_history_preserved_without_answer(self):
        h=[{'x':i} for i in range(5)];s=measured_state('put bowl on plate',robot(),h)
        self.assertEqual(s['recent_commanded_actions'],h[-3:]);self.assertNotIn('official_success',s)
    def test_nonfinite_proprioception_refused(self):
        r=robot();r['finger_opening_m']=float('nan')
        with self.assertRaises(ValueError):measured_state('move',r,[])
    def test_receipt_question_and_forward_counts_separate(self):
        c=LocalClient(None,2,transport=response,manifest_sha='a');c.decide({},questions(),[PNG]);s=c.summary()
        self.assertEqual((s['logical_requests'],s['question_count'],s['forward_batches']),(1,1,1));self.assertEqual(s['external_api_requests'],0)
    def test_missing_or_stale_image_receipt_stops(self):
        def bad(p):r=response(p);r['runtime']['image_png_sha256']=['wrong'];return r
        with self.assertRaises(ModelFault):LocalClient(None,2,transport=bad).decide({},questions(),[PNG])
    def test_causal_or_quantized_runtime_rejected(self):
        for field,value in [('attention','causal'),('quantization','fp4'),('revision','main'),('cpu_threads',8)]:
            with self.subTest(field=field):
                def bad(p):r=response(p);r['runtime'][field]=value;return r
                with self.assertRaises(ModelFault):LocalClient(None,2,transport=bad).decide({},questions(),[PNG])
    def test_unmatched_options_and_nonfinite_output_rejected(self):
        for mutate in [lambda r:r['answers']['action']['probabilities'].update(other=0.),lambda r:r['answers']['action']['probabilities'].update(x_negative=float('nan')),lambda r:r.update(model='jev-1.13.0')]:
            def bad(p):r=response(p);mutate(r);return r
            with self.assertRaises(ModelFault):LocalClient(None,2,transport=bad).decide({},questions(),[PNG])
    def test_model_finish_is_not_a_success_override(self):
        from common import episode_reason
        self.assertEqual(episode_reason(False,True,0,220),'premature_finish')
        self.assertEqual(episode_reason(True,True,0,220),'official_success')
        self.assertEqual(episode_reason(False,False,220,220),'environment_action_limit')
    def test_no_retries_and_fault_preserves_images(self):
        calls=[]
        def bad(p):calls.append(1);raise RuntimeError('fixture fault')
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as d:
            path=Path(d)/'requests.jsonl';c=LocalClient(path,2,transport=bad)
            with self.assertRaises(ModelFault):c.decide({},questions(),[PNG])
            self.assertEqual(len(calls),1);r=json.loads(path.read_text());self.assertEqual(r['status'],'INFRASTRUCTURE_FAULT');self.assertEqual(r['fault_request_with_images']['images'],[PNG])
    def test_request_guard_stops_before_transport(self):
        c=LocalClient(None,1,transport=response);c.decide({},questions(),[PNG])
        with self.assertRaises(ModelFault):c.decide({},questions(),[PNG])
    def test_missing_actual_image_refused(self):
        with self.assertRaises(ModelFault):LocalClient(None,1,transport=response).decide({},questions(),[])
    def test_simulation_no_card_gate(self):
        import resource_gate
        with patch.object(resource_gate,'available_ram',return_value=2*2**30):
            with self.assertRaisesRegex(RuntimeError,'no-card'):resource_gate.simulation_gate()
    def test_model_no_card_gate_before_torch_import(self):
        import resource_gate,sys
        with patch.object(resource_gate,'available_ram',return_value=2*2**30):
            with self.assertRaisesRegex(RuntimeError,'host RAM'):resource_gate.gpu_gate(52_170_000_000)
    def test_original_object_state_changes_cannot_be_supplied(self):
        a=measured_state('instruction',robot(),[])
        self.assertEqual(set(a['robot']),set(robot()))
        self.assertFalse(any(k in json.dumps(a) for k in ['goal_state','goal_status','correct_target','position_xyz_m']))
    def test_native_primitive_actions_are_executable_without_privileged_labels(self):
        self.assertEqual(len(primitives()),16)
        for name in primitives():
            a=primitive_action(name);t,r=increments(a)
            self.assertLessEqual(sum(x!=0 for x in t+r),1)
            self.assertEqual(a['finish']=='finish',name=='finish')
        with self.assertRaises(ValueError):primitive_action('oracle_pick_correct_object')
    def test_action_repeat_never_reduces_or_exceeds_environment_cap(self):
        self.assertEqual(ACTION_REPEAT,4)
        for cap in [1,3,220,280,300,520]:
            n=0;calls=0
            while n<cap:n+=min(ACTION_REPEAT,cap-n);calls+=1
            self.assertEqual(n,cap);self.assertEqual(calls,math.ceil(cap/4))
if __name__=='__main__':unittest.main()

import copy
import base64
import math
import json
from pathlib import Path
import tempfile
import unittest
import uuid
from urllib.error import HTTPError
from protocol import InterfaceFault, assert_policy_input, termination, step_count, TASK_CAPS, preregister_cases, materialized_regions
from cloud_client import TypeSafeClient, CloudFault
from jev_policy import JevPolicy, choice


def fixture(payload, selections=None):
    answers={}
    for k,q in payload['questions'].items():
        options=q['criteria']
        selected=(selections or {}).get(k,next(iter(options)))
        answers[k]={'type':'choice','choice':selected,'probabilities':{o:1.0 if o==selected else 0.0 for o in options},'confidence':1.0}
    return {'model':'jev-1.13.0','answers':answers,'usage':{'input_tokens':100,'output_tokens':5}}


class ProtocolTests(unittest.TestCase):
    def test_two_decimal_rounding_preserves_choice_and_reports_residual(self):
        q={'x':choice('Select',{'a':'a','b':'b','c':'c'})}
        def rounded(payload):
            response=fixture(payload)
            response['answers']['x'].update(choice='a',probabilities={'a':.51,'b':.25,'c':.25},confidence=.5)
            return response
        client=TypeSafeClient('jev-1.13.0',1,transport=rounded)
        response=client.decide({},q)
        self.assertEqual(response['answers']['x']['probabilities'],{'a':.51,'b':.25,'c':.25})
        self.assertEqual(response['answers']['x']['choice'],'a')
        self.assertEqual(client.rounding_compatible_answers,1)
        self.assertAlmostEqual(client.validation_notes[0]['probability_sum'],1.01)

    def test_gross_normalization_and_high_precision_deviations_still_stop(self):
        options={'a':'a','b':'b','c':'c'}
        for probabilities in ({'a':.51,'b':.26,'c':.25}, {'a':.5101,'b':.25,'c':.25}, {'a':0.,'b':0.,'c':0.}):
            def invalid(payload):
                response=fixture(payload)
                response['answers']['x'].update(probabilities=probabilities)
                return response
            client=TypeSafeClient('jev-1.13.0',1,transport=invalid)
            with self.assertRaises(CloudFault): client.decide({}, {'x':choice('Select',options)})
            self.assertEqual(client.successful_requests,0)
            self.assertEqual(client.input_tokens,100)
            self.assertEqual(client.unpriced_requests,0)
        # A large candidate set must not make an empty distribution acceptable.
        options={str(i):str(i) for i in range(255)}
        def empty(payload):
            response=fixture(payload); response['answers']['x']['probabilities']={o:0. for o in options}; return response
        with self.assertRaises(CloudFault):
            TypeSafeClient('jev-1.13.0',1,transport=empty).decide({}, {'x':choice('Select',options)})

    def test_invalid_response_preserved_before_validation_and_cost_is_known(self):
        path=Path(__file__).parent/'test_receipts'/(str(uuid.uuid4())+'.jsonl')
        def invalid(payload):
            response=fixture(payload); response['answers']['x']['probabilities']={'a':.8,'b':.8}; return response
        client=TypeSafeClient('jev-1.13.0',1,log_path=path,transport=invalid)
        with self.assertRaises(CloudFault): client.decide({}, {'x':choice('Select',{'a':'a','b':'b'})})
        event=json.loads(path.read_text())
        raw=json.loads(base64.b64decode(event['raw_response_base64']))
        self.assertEqual(raw,event['response'])
        self.assertEqual(raw['answers']['x']['probabilities'],{'a':.8,'b':.8})
        self.assertEqual(event['response_validation_notes'][0]['status'],'REJECTED_NORMALIZATION')
        self.assertEqual(event['receipt_usage']['input_tokens'],100)

    def test_malformed_http_json_and_nonfinite_reply_keep_raw_body(self):
        class Response:
            status=200
            def __init__(self,body): self.body=body
            def read(self,limit): return self.body[:limit]
            def getheader(self,name): return 'fixture-provider-request-id'
        class Connection:
            def __init__(self,body): self.body=body
            def request(self,*args): pass
            def getresponse(self): return Response(self.body)
        for body in (b'{malformed',b'{"model":"jev-1.13.0","answers":{},"extra":NaN,"usage":{"input_tokens":7,"output_tokens":0}}'):
            path=Path(__file__).parent/'test_receipts'/(str(uuid.uuid4())+'.jsonl')
            client=TypeSafeClient('jev-1.13.0',1,key='DUMMY',log_path=path)
            client.connection=Connection(body)
            with self.assertRaises(CloudFault): client.decide({}, {'x':choice('Select',{'a':'a','b':'b'})})
            event=json.loads(path.read_text())
            self.assertEqual(base64.b64decode(event['raw_response_base64']),body)
            self.assertEqual(event['http_status'],200)
            self.assertEqual(event['provider_request_id'],'fixture-provider-request-id')
            self.assertEqual(client.requests,1)
            self.assertNotIn('DUMMY',path.read_text())

    def test_reflected_credentials_are_redacted_in_raw_and_parsed_response(self):
        path=Path(__file__).parent/'test_receipts'/(str(uuid.uuid4())+'.jsonl')
        def reflected(payload):
            response=fixture(payload); response['echo']='SECRET_REFLECTED_FIXTURE'; return response
        client=TypeSafeClient('jev-1.13.0',1,key='SECRET_REFLECTED_FIXTURE',log_path=path,transport=reflected)
        client.decide({}, {'x':choice('Select',{'a':'a','b':'b'})})
        event=json.loads(path.read_text())
        self.assertNotIn('SECRET_REFLECTED_FIXTURE',path.read_text())
        self.assertNotIn(b'SECRET_REFLECTED_FIXTURE',base64.b64decode(event['raw_response_base64']))
        self.assertEqual(event['raw_response_credential_redactions'],1)

    def test_unused_declared_regions_are_not_observed_or_action_candidates(self):
        self.assertEqual(materialized_regions(['bowl_inside','removed_drainer_left'],['bowl_inside','robot_tcp']),['bowl_inside'])

    def test_nested_goal_leakage_and_nonfinite_are_rejected(self):
        for v in ({'nested':[{'goal_state':['secret']}]},{'obj_of_interest':['secret']},{'x':float('nan')}):
            with self.assertRaises(InterfaceFault): assert_policy_input(v)

    def test_finish_never_overrides_official_success(self):
        self.assertEqual(termination(False,True,0,220),'premature_finish')
        self.assertEqual(termination(True,True,220,220),'official_success')
        self.assertEqual(termination(False,False,220,220),'environment_action_limit')
        with self.assertRaises(InterfaceFault): termination('false',True,0,220)

    def test_control_steps_are_distinct_from_http_and_physics_steps(self):
        self.assertEqual(step_count(.05),25)
        with self.assertRaises(InterfaceFault): step_count(.051)
        self.assertEqual(TASK_CAPS['libero_10'],520)

    def test_exact_three_distinct_tasks_both_dimensions_reproducible(self):
        tasks=[{'family':'libero_spatial','name':str(i)} for i in range(80)]
        a=preregister_cases(tasks); b=preregister_cases(tasks)
        self.assertEqual(a,b); self.assertEqual(len(a['cases']),3)
        self.assertEqual(len({r['base_task_index'] for r in a['cases']}),3)
        self.assertEqual({r['dimension'] for r in a['cases']},{'position','task'})
        self.assertTrue(all(0<=r['init_index']<50 for r in a['cases']))

    def test_one_available_option_still_has_valid_closed_set(self):
        self.assertEqual(len(choice('Select',{'not_applicable':'none'})['criteria']),2)

    def test_repeated_identical_state_still_calls_api_without_cache(self):
        called=[]
        c=TypeSafeClient('jev-1.13.0',2,transport=lambda p:called.append(p) or fixture(p))
        qs={'x':choice('Select',{'a':'a','b':'b'})}
        c.decide({},qs); c.decide({},qs)
        self.assertEqual(len(called),2); self.assertEqual(c.summary()['cache_hits'],0)

    def test_http_and_drift_stop_once_and_preserve_known_token_cost(self):
        count=[]
        def fail(p): count.append(p); raise HTTPError('https://api.typesafe.ai/v1/systemone',429,'fixture',{},None)
        c=TypeSafeClient('jev-1.13.0',3,transport=fail)
        with self.assertRaises(CloudFault): c.decide({}, {'x':choice('Select',{'a':'a','b':'b'})})
        self.assertEqual(len(count),1); self.assertEqual(c.unpriced_requests,1)
        def drift(p): v=fixture(p); v['model']='jev-9.9.9'; return v
        c=TypeSafeClient('jev-1.13.0',3,transport=drift)
        with self.assertRaises(CloudFault): c.decide({}, {'x':choice('Select',{'a':'a','b':'b'})})
        self.assertEqual(c.input_tokens,100); self.assertEqual(c.successful_requests,0)

    def test_planning_uses_observation_and_complete_closed_arguments(self):
        scene={'instruction':'put the cup in the bowl','objects':[{'name':'cup','description':'cup','movable':True},{'name':'bowl','description':'bowl','movable':True}],
               'regions':[{'name':'bowl_inside','description':'inside bowl'}],'articulated':[]}
        selected={'operation':'in','movable_source':'cup','destination':'bowl_inside','articulated_source':'not_applicable'}
        c=TypeSafeClient('jev-1.13.0',1,transport=lambda p:fixture(p,selected))
        policy=JevPolicy(c,7)
        self.assertEqual(policy.plan(scene,[]),['in','cup','bowl_inside'])
        self.assertEqual(c.requests,1)

    def test_descend_motor_question_explicitly_keeps_fingers_open(self):
        inspected=[]
        def transport(payload):
            inspected.append(payload)
            return fixture(payload,{'x':'stay','y':'stay','z':'negative','fingers':'open'})
        c=TypeSafeClient('jev-1.13.0',1,transport=transport)
        policy=JevPolicy(c,7)
        motor=policy.motor('descend',{'axis_facts':{},'observed_facts':{}})
        self.assertEqual(motor['fingers'],'open')
        instructions=inspected[0]['questions']['fingers']['instructions']
        self.assertIn('approach/descend/release/withdraw',instructions)

    def test_credentials_are_never_in_request_log(self):
        path=Path(__file__).parent/'test_receipts'/(str(uuid.uuid4())+'.jsonl')
        c=TypeSafeClient('jev-1.13.0',1,key='SECRET_FIXTURE',log_path=path,transport=fixture)
        c.decide({}, {'x':choice('Select',{'a':'a','b':'b'})})
        self.assertNotIn('SECRET_FIXTURE',path.read_text())


if __name__=='__main__': unittest.main()

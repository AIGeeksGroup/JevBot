"""Integrity and drift tests for offline comparison, without model calls."""
import copy
from pathlib import Path
import tempfile
import unittest

from handoff_common import read, write, sha
from b1_runtime_contract import validate_distribution
from compare_numeric_evidence import compare, calibration


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        import os
        self.temp=tempfile.TemporaryDirectory(dir=os.environ.get('B1_TEST_TEMP_DIR'))
        self.root=Path(self.temp.name)
        self.a=self.root/'nvidia';self.b=self.root/'amd'
        for folder in (self.a,self.b):
            rows=[]
            for i in range(18):
                answer=validate_distribution([.8,.2],['yes','no'])
                value=dict(input=dict(state={'case':i},questions={'x':dict(instructions='test',criteria={'yes':'a','no':'b'})},
                    expected_answers={'x':dict(choice=answer['choice'],confidence=answer['confidence'])}),
                    response={'answers':{'x':answer}})
                for which in ('first','repeat'):write(folder/f'case_{i:02d}_{which}.json',value)
                rows.append(dict(case=i,**{w+'_sha256':sha(folder/f'case_{i:02d}_{w}.json') for w in ('first','repeat')}))
            write(folder/'COLLECTION.json',dict(status='DIAGNOSTIC_COLLECTION_COMPLETE_NOT_ACCEPTANCE',input_sha256='fixed-input',cases=rows,http_requests=36))

    def tearDown(self):self.temp.cleanup()

    def mutate(self, case, which, action):
        file=self.b/f'case_{case:02d}_{which}.json';value=read(file);action(value);write(file,value)
        manifest=read(self.b/'COLLECTION.json');manifest['cases'][case][which+'_sha256']=sha(file);write(self.b/'COLLECTION.json',manifest)

    def test_equal_complete_collections_never_authorize_formal(self):
        result=compare(self.a,self.b)
        self.assertTrue(result['cross_platform_within_existing_confidence_tolerance'])
        self.assertTrue(result['both_match_legacy_golden']);self.assertFalse(result['formal_authorized'])

    def test_confidence_drift_and_repeat_instability_are_reported(self):
        self.mutate(10,'first',lambda v:v['response']['answers'].update(x=validate_distribution([.82,.18],['yes','no'])))
        result=compare(self.a,self.b)
        self.assertFalse(result['cross_platform_within_existing_confidence_tolerance'])
        self.assertFalse(result['both_match_legacy_golden'])
        self.assertGreater(result['max_confidence_delta'],.001)

    def test_missing_cases_or_changed_receipt_are_rejected(self):
        file=self.b/'case_17_repeat.json';file.write_bytes(file.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'hash changed'):compare(self.a,self.b)
        manifest=read(self.b/'COLLECTION.json');manifest['cases'].pop();write(self.b/'COLLECTION.json',manifest)
        with self.assertRaisesRegex(ValueError,'18 original'):compare(self.a,self.b)

    def test_unchanged_values_with_different_input_order_are_rejected(self):
        def reorder(v):
            v['input']['questions']['x']['criteria']={'no':'b','yes':'a'}
            v['response']['answers']['x']['probabilities']={'no':.2,'yes':.8}
        for which in ('first','repeat'):self.mutate(2,which,reorder)
        with self.assertRaisesRegex(ValueError,'insertion order changed'):compare(self.a,self.b)

    def test_invalid_native_confidence_cannot_be_treated_as_kernel_drift(self):
        self.mutate(0,'first',lambda v:v['response']['answers']['x'].update(confidence=.99))
        with self.assertRaisesRegex(ValueError,'inconsistent'):compare(self.a,self.b)

    def test_independent_calibration_check_distinguishes_softmax_from_backbone(self):
        import math
        response=dict(answers={'x':validate_distribution([.8,.2],['yes','no'])},
            diagnostics=dict(runtime={'runtime':{'calibration_temperature':1.5353518467887404}},
                runs=[{'readout_logits':[[math.log(p)*1.5353518467887404 for p in [.8,.2]]]}]))
        self.assertTrue(calibration(response)['consistent_with_float32_softmax'])
        response['diagnostics']['runs'][0]['readout_logits'][0][0]+=.1
        self.assertFalse(calibration(response)['consistent_with_float32_softmax'])


if __name__=='__main__':unittest.main(verbosity=2)

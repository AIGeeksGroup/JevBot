"""Original saved inputs and option ordering; no robot episode or score tuning."""
import argparse
import json
from pathlib import Path
import sys
import urllib.request
from handoff_common import limit_threads,read,write
limit_threads()
p=argparse.ArgumentParser();p.add_argument('--run-root',required=True);p.add_argument('--package',required=True)
args=p.parse_args();root=Path(args.run_root).resolve();package=Path(args.package).resolve()
sys.path.insert(0,str(root));sys.path.insert(0,str(root/'source'))
import libero_bridge as bridge
from baseline1_exact_query_cache import ExactQueryCache
cases=read(package/'shared/model_golden_queries.json')['cases'];results=[]
for index,item in enumerate(cases):
    cache=ExactQueryCache(bridge.system_one)
    first=cache(bridge.MODEL,item['state'],item['questions'],timeout=120)
    second=cache(bridge.MODEL,item['state'],item['questions'],timeout=120)
    repeat=bridge.system_one(bridge.MODEL,item['state'],item['questions'],timeout=120)
    choices=lambda answer:{key:value.choice for key,value in answer.choices.items()}
    expected={key:value['choice'] for key,value in item['expected_answers'].items()}
    describe=lambda answer:{key:{'choice':value.choice,'confidence':value.confidence} for key,value in answer.choices.items()}
    write(root/'golden_model_validation'/f'case_{index:02d}.json',{'input':item,'first':describe(first),
        'cached':describe(second),'repeat':describe(repeat),'not_formal_metrics':True})
    assert choices(first)==choices(second)==choices(repeat)==expected,'Golden choice changed; stop and diagnose backend/order, never tune task scores'
    difference=max(abs(first.choices[k].confidence-repeat.choices[k].confidence) for k in first.choices)
    assert difference<=1e-5,'Repeated inference confidence is not stable enough for exact caching'
    old_difference=max(abs(first.choices[k].confidence-item['expected_answers'][k]['confidence']) for k in first.choices)
    assert old_difference<=.001,'Golden confidence drift exceeds predeclared .001; preserve outputs and diagnose the backend'
    results.append({'case':index,'keys':list(item['questions']),'old_choice_match':True,
                    'old_confidence_max_difference':old_difference,'repeat_confidence_max_difference':difference,**cache.summary()})
write(root/'cache_service_proof.json',{'status':'PASS','live_cases':len(results),'http_requests':2*len(results),
                                      'not_formal_metrics':True,'cases':results,'old_golden_source':'archived NVIDIA V6 requests'})
print(json.dumps({'status':'PASS','golden_cases':len(results),'new_robot_episodes':0}))

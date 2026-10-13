"""Live, capped single-process check of stateless exact-query reuse."""
import os
os.environ.update({n:'1' for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MAX_JOBS','LP_NUM_THREADS')})
from pathlib import Path
import hashlib,json,sys,time
root=Path(sys.argv[1]).resolve();old=Path('/root/autodl-tmp/baseline1_50ep_v5_20261011')
sys.path.insert(0,str(root));sys.path.insert(0,str(root/'source'))
import libero_bridge as bridge
from baseline1_v3_integrity import verify_sources,verify_model
from baseline1_exact_query_cache import ExactQueryCache
verify_sources(root);verify_model(root)
history=[json.loads(s) for s in (old/'phases/phase1_position_task/episodes.jsonl').read_text().splitlines()]
sample=next(r for r in history if r['task_index']==10)
requests=[json.loads(s) for s in (Path(sample['output'])/'model_requests.jsonl').read_text().splitlines()]
cases=[]
for r in requests[:5]:
    def call(model,state,questions,timeout):return bridge.system_one(model,state,questions,timeout=timeout)
    cached=ExactQueryCache(call);began=time.monotonic()
    a=cached(bridge.MODEL,r['state'],r['questions']);b=cached(bridge.MODEL,r['state'],r['questions'])
    c=bridge.system_one(bridge.MODEL,r['state'],r['questions'],timeout=60)
    def choices(v):return {k:x.choice for k,x in v.choices.items()}
    assert choices(a)==choices(b)==choices(c)=={k:x['choice'] for k,x in r['answers'].items()}
    cases.append({'keys':list(r['questions']),'choices_match_original_and_live_repeat':True,
                  'confidence_max_difference':max(abs(a.choices[k].confidence-c.choices[k].confidence) for k in a.choices),
                  'wall_seconds':time.monotonic()-began,**cached.summary()})
snapshot=json.loads((root/'model_server_snapshot.json').read_text())
server_cwd=(Path('/proc')/str(snapshot['pid'])/'cwd').resolve()
server=server_cwd/'model_server.py';content=server.read_text()
assert 'best = int(np.argmax(p))' in content and 'outs = MODEL.predict(rows)' in content
checkpoint=Path(snapshot['checkpoint'])
model_sources=[]
for p in checkpoint.glob('jev_fp4*.py'):
    model_sources.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                          'predict_excerpt':p.read_text()[p.read_text().find('def predict'):][:6000]})
proof={'status':'PASS','live_cases':len(cases),'http_requests':10,'cases':cases,
       'service_uses_argmax_without_sampling':True,'server_source_sha256':hashlib.sha256(server.read_bytes()).hexdigest(),
       'model_predict_sources':model_sources,'not_formal_metrics':True}
(root/'cache_service_proof.json').write_text(json.dumps(proof,indent=2))
print(json.dumps({k:v for k,v in proof.items() if k!='model_predict_sources'},indent=2))

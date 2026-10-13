"""Separate binding, complete-episode, and video acceptance; never starts formal work."""
import argparse
import json
from pathlib import Path
import sys
from handoff_common import limit_threads,read,write,run_worker,sha
limit_threads()
p=argparse.ArgumentParser();p.add_argument('--run-root',required=True);p.add_argument('--stage',choices=('bindings','episodes','finalize'),required=True)
args=p.parse_args();root=Path(args.run_root).resolve();sys.path.insert(0,str(root))
from baseline1_v3_integrity import verify_sources,verify_model,verify_task,verify_official_code
verify_sources(root);verify_official_code(root);verify_model(root)
tasks=read(root/'tasks.json')
assert len(tasks)==80
def execute(tid,output,*,binding=False,video=False):
    verify_task(tasks[tid])
    command=[sys.executable,str(root/'rm75_pro_worker.py'),'--root',str(root),'--task-index',str(tid),'--init-index','0','--output',str(output),'--max-decisions','100']
    if binding:command.append('--bind-only')
    if video:command.append('--video')
    result=run_worker(root,output,command,600)
    if result.get('status')=='INFRASTRUCTURE_FAULT' or result.get('failure_category') in ('simulation_nan','infrastructure_error') or any(result.get('mujoco_warnings',{}).values()):
        write(root/'ACCEPTANCE_FAULT.json',{'output':str(output),'result':result});raise RuntimeError('Acceptance fault saved; stop, diagnose, and use a new output/version')
    assert result.get('worker_threads')==1
    json.dumps(result,allow_nan=False)
    return result
if args.stage=='bindings':
    receipts=[]
    for tid in range(80):
        folder=root/'binding_validation'/f'task_{tid:03d}'
        result=execute(tid,folder,binding=True)
        assert result.get('binding_pass')
        receipts.append({'task_index':tid,'result_sha256':sha(folder/'result.json')})
        write(root/'BINDING_PROGRESS.json',{'completed':len(receipts),'total':80})
    write(root/'BINDING_PASS.json',{'status':'PASS','conditions':80,'model_requests':0,'receipts':receipts})
elif args.stage=='episodes':
    assert read(root/'BINDING_PASS.json')['status']=='PASS'
    assert read(root/'cache_service_proof.json')['status']=='PASS'
    records=[]
    for case in read(root/'v6_validation_plan.json')['cases']:
        tid=case['task_index'];output=root/'runtime_validation'/f'task_{tid:03d}'
        result=execute(tid,output,video=case.get('video',False))
        assert result['metadata']['integrator_id']==3 and result['metadata']['physics_timestep_seconds']==.002
        if tid in (10,50):assert not(result['decisions']==100 and result['physics_steps']==250),'No-op completed-subtask loop'
        records.append({'task_index':tid,'output':str(output),'result':result,'not_formal_metrics':True})
        write(root/'runtime_validation/progress.json',{'status':'VALIDATING','cases':records})
        verify_model(root);verify_sources(root)
    write(root/'runtime_validation/COMPLETE.json',{'status':'PASS','cases':records,'case_count':5,'not_formal_metrics':True,
                                                  'source_hashes_sha256':sha(root/'source_hashes.json')})
else:
    proof=read(root/'runtime_validation/COMPLETE.json')
    assert proof['case_count']==5 and proof['source_hashes_sha256']==sha(root/'source_hashes.json')
    video=read(root/'runtime_validation/task_000/VIDEO_QA_PASS.json');assert video['status']=='PASS' and video['gpu_used'] is False
    independent=read(root/'AMD_INDEPENDENT_AUDIT_PASS.json')
    assert independent['status']=='PASS' and independent['source_hashes_sha256']==sha(root/'source_hashes.json')
    write(root/'AMD_ACCEPTANCE_PASS.json',{'status':'PASS','source_hashes_sha256':sha(root/'source_hashes.json'),
                                         'five_complete_diagnostic_episodes':True,'video_qa':True,'formal_started':False})
print(json.dumps({'status':'PASS','stage':args.stage,'formal_episodes_started':0}))


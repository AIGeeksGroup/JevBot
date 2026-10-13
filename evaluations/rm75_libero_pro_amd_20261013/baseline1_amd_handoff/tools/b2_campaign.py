"""Serial pilot/formal runner with acceptance, cost, uniqueness, and fault gates."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
from handoff_common import limit_threads,read,write,sha,run_worker,append,completed_cost,require_budget
limit_threads()
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',MUJOCO_GL='glfw')

def summarize(rows,planned):
    valid=[row for row in rows if row.get('metric_eligible') is True and row.get('status')=='VALID_EPISODE']
    return {'planned':planned,'valid_completed':len(valid),'successes':sum(bool(row['success']) for row in valid),
            'known_spend_usd':completed_cost(rows),'mean_complete_wall_seconds':sum(row['wall_seconds'] for row in valid)/len(valid) if valid else None,
            'mean_complete_queue_wall_seconds':sum(row.get('queue_observed_wall_seconds',row['wall_seconds']) for row in valid)/len(valid) if valid else None,
            'mean_complete_cost_usd':completed_cost(valid)/len(valid) if valid else None,
            'unpriced_requests':sum(row.get('api',{}).get('unpriced_requests',0) for row in rows)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',required=True);p.add_argument('--mode',choices=('pilot','formal'),required=True)
    p.add_argument('--max-spend-usd',type=float,required=True);p.add_argument('--owner-reviewed-budget-estimate',action='store_true')
    args=p.parse_args();root=Path(args.run_root).resolve();sys.path.insert(0,str(root))
    from worker import verify_sources
    from queue import b1_health
    from protocol import TASK_CAPS
    verify_sources(root)
    validation=read(root/'INTERFACE_VALIDATED.json')
    assert validation['status']=='PASS' and validation['source_manifest_sha256']==sha(root/'source_manifest.json')
    chain=read(root/'REQUEST_CHAIN_VALIDATED.json')
    assert chain['status']=='PASS' and chain['source_manifest_sha256']==sha(root/'source_manifest.json')
    assert args.max_spend_usd>0
    lock=(root/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pilot=args.mode=='pilot';folder=root/('pilot' if pilot else 'formal');folder.mkdir(exist_ok=True)
    if (folder/'UNRESOLVED_FAULT.json').exists():raise RuntimeError('Saved unresolved fault; no automatic restart')
    if pilot:
        if (root/'PILOT_ATTEMPTS.jsonl').exists():raise RuntimeError('Pilot already attempted; preserve every attempt and diagnose before a new campaign/version')
        cases=read(root/'PILOT_PREREGISTERED.json')['cases'];planned=3
    else:
        audit=read(root/'INDEPENDENT_AUDIT_PASS.json');assert audit['status']=='PASS'
        assert audit['source_manifest_sha256']==sha(root/'source_manifest.json')
        assert read(root/'SERVO_TARGET_AUDIT_PASS.json')['status']=='PASS'
        for i in range(1,4):
            video=read(root/'pilot'/f'case_{i:02d}'/'VIDEO_QA_PASS.json')
            assert video['status']=='PASS' and video['gpu_used'] is False
        pilot_summary=read(root/'PILOT_SUMMARY.json')
        assert pilot_summary['valid_completed']==3 and pilot_summary['unpriced_requests']==0
        require_budget(args.max_spend_usd,pilot_summary['mean_complete_cost_usd']*4000*1.25,
                       allow_estimate_override=args.owner_reviewed_budget_estimate)
        tasks=read(root/'tasks.json');cases=[{'task_index':tid,'init_index':init,'family':tasks[tid]['family']}
              for init in range(50) for offset in range(10) for family in range(4) for base in (0,40)
              for tid in [base+family*10+offset]];planned=4000
    history=folder/'episodes.jsonl'
    rows=[json.loads(line) for line in history.read_text().splitlines()] if history.exists() else []
    done={(row['task_index'],row['init_index']) for row in rows}
    assert len(done)==len(rows) and all(row.get('metric_eligible') and row.get('status')=='VALID_EPISODE' for row in rows)
    for i,case in enumerate(cases):
        key=(case['task_index'],case['init_index'])
        if key in done:continue
        verify_sources(root);b1_health(root)
        remaining=args.max_spend_usd-completed_cost(rows)
        if remaining<=.003:
            write(root/'BUDGET_LIMIT.json',{'remaining_usd':remaining,'status':'OWNER_BUDGET_STOP','metric_failure':False})
            return 2
        output=folder/(f'case_{i+1:02d}' if pilot else f'task_{key[0]:03d}_init_{key[1]:02d}')
        if output.exists():
            write(folder/'UNRESOLVED_FAULT.json',{'case':case,'output':str(output),'metric_eligible':False,
                  'reason':'Existing uncompleted attempt after interruption; preserve and inspect before any recovery'})
            raise RuntimeError('An interrupted output exists; no automatic replacement attempt')
        journal=root/'PILOT_ATTEMPTS.jsonl' if pilot else folder/'attempts.jsonl'
        append(journal,{'attempt':i+1,'case':case,'output':str(output),'source_manifest_sha256':sha(root/'source_manifest.json')})
        os.environ['BASELINE2_EPISODE_SPEND_LIMIT_USD']=str(remaining)
        os.environ['BASELINE2_CAMPAIGN_MODE']=args.mode
        command=[sys.executable,str(root/'worker.py'),'--root',str(root),'--task-index',str(key[0]),'--init-index',str(key[1]),'--output',str(output)]
        result=run_worker(root,output,command,TASK_CAPS[case['family']]*110+180)
        if result.get('status')!='VALID_EPISODE' or not result.get('metric_eligible') or result.get('api',{}).get('unpriced_requests',0):
            write(folder/'UNRESOLVED_FAULT.json',{'case':case,'output':str(output),'result':result,
                  'metric_eligible':False,'known_spend_usd_including_fault':completed_cost(rows+[result])})
            raise RuntimeError('Infrastructure/budget/receipt fault saved; not a model failure and no replacement run')
        assert key==(result['task_index'],result['init_index']) and 0<=key[0]<80 and 0<=key[1]<50
        append(history,result);rows.append(result);done.add(key)
        summary=summarize(rows,planned);write(root/('PILOT_SUMMARY.json' if pilot else 'FORMAL_SUMMARY.json'),summary)
        print(json.dumps(summary),flush=True)
    expected={(case['task_index'],case['init_index']) for case in cases}
    assert done==expected and len(rows)==planned
    final={**summarize(rows,planned),'status':'COMPLETE','source_manifest_sha256':sha(root/'source_manifest.json'),
           'results_not_formal_metrics':pilot}
    write(root/('PILOT_COMPLETE.json' if pilot else 'COMPLETE_TWO_PERTURBATIONS.json'),final)
    if not pilot:(root/'COMPLETE').write_text('4000 unique valid RM75 position/task episodes\n')
    return 0

if __name__=='__main__':raise SystemExit(main())


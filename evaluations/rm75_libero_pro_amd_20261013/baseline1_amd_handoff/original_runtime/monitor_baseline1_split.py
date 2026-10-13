"""Narrow, logged supervisor for the two owned baseline1 phases."""
import os
os.environ.update({name:'1' for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                   'NUMEXPR_NUM_THREADS','MAX_JOBS','LP_NUM_THREADS')})
from datetime import datetime,timezone,timedelta
import argparse,hashlib,json
from pathlib import Path
import signal,time

from baseline1_v3_integrity import verify_sources,verify_model,verify_official_code
from baseline1_split_schedule import PHASES,phase_folder,history_rows,time_estimate,require_complete,timing_reference_rows

parser=argparse.ArgumentParser()
parser.add_argument('root');parser.add_argument('--enforce',action='store_true')
args=parser.parse_args();root=Path(args.root).resolve()


def owned():
    result=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            argv=[a.decode() for a in (proc/'cmdline').read_bytes().split(b'\0') if a]
            if str(root) not in argv:continue
            role=next((r for r in ('rm75_pro_queue.py','rm75_pro_worker.py','coordinate_split_v3.py')
                       if any(a.endswith(r) for a in argv)),None)
            if not role:continue
            raw=(proc/'stat').read_text();parts=raw[raw.rfind(')')+2:].split()
            threads=next(int(s.split(':')[1]) for s in (proc/'status').read_text().splitlines() if s.startswith('Threads:'))
            result.append({'pid':int(proc.name),'role':role,'argv':argv,'start_ticks':parts[19],
                           'threads':threads,'state':parts[0]})
        except (OSError,StopIteration):pass
    return result


def same(record):
    return any(p['pid']==record['pid'] and p['argv']==record['argv'] and
               p['start_ticks']==record['start_ticks'] for p in owned())


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


issues=[];processes=owned();state=read_json(root/'run_status.json') or {}
for check,label in [(verify_sources,'frozen_source_integrity'),(verify_official_code,'official_code_integrity'),
                    (verify_model,'model_service')]:
    try:check(root)
    except Exception as exc:issues.append({'category':'infrastructure_error','check':label,'error':f'{type(exc).__name__}: {exc}'})
alerts=[]
for path in sorted((root/'alerts').glob('*.json')):
    alerts.append({'path':str(path),'alert':read_json(path)})
if alerts:issues.append({'category':'saved_infrastructure_alert','count':len(alerts)})
phases=[]
for phase in PHASES:
    folder=phase_folder(root,phase);summary=read_json(folder/'summary.json')
    rows=history_rows(folder)
    invalid_path=folder/'invalid_episodes.jsonl'
    invalid=[json.loads(line) for line in invalid_path.read_text().splitlines()] if invalid_path.exists() else []
    if invalid:issues.append({'category':'numerical_or_interface_failure','phase':phase['id'],'episodes':invalid})
    if any(not row.get('metric_eligible') for row in rows):
        issues.append({'category':'invalid_metric_denominator','phase':phase['id']})
    keys=[(row['task_index'],row['init_index']) for row in rows]
    if len(keys)!=len(set(keys)) or any(t not in phase['indices'] or i not in range(50) for t,i in keys):
        issues.append({'category':'invalid_metric_denominator','phase':phase['id'],'error':'Duplicate or wrong-phase history'})
    phases.append({'id':phase['id'],'dimensions':phase['dimensions'],'planned':phase['planned'],
                   'status':summary['status'] if summary else 'WAITING_FOR_PHASE1_COMPLETION',
                   'completed':len(rows),'success':sum(bool(r['success']) for r in rows),
                   'invalid_episodes':len(invalid),'summary':summary,
                   'time_estimate':time_estimate(phase,rows,timing_reference_rows(root,phase))})
if len(PHASES)>1 and state.get('active_phase')==PHASES[1]['id']:
    try:require_complete(root,PHASES[0])
    except RuntimeError as exc:issues.append({'category':'phase_order_violation','error':str(exc)})
if state.get('status','').startswith('RUNNING_') or state.get('status')=='VALIDATING_CORRECTED_EXECUTION':
    if not any(p['role']=='coordinate_split_v3.py' for p in processes):
        issues.append({'category':'infrastructure_error','error':'Active coordinator process missing'})
    if state.get('status','').startswith('RUNNING_') and not any(p['role']=='rm75_pro_queue.py' for p in processes):
        # Allow an ordinary, very short transition between the two phase processes.
        updated=datetime.fromisoformat(state['updated_utc'])
        if (datetime.now(timezone.utc)-updated).total_seconds()>30:
            issues.append({'category':'infrastructure_error','error':'Active phase queue process missing'})
active_episodes=[]
for proc in processes:
    if proc['threads']!=1:
        issues.append({'category':'thread_limit_violation','pid':proc['pid'],'threads':proc['threads']})
    if proc['role']=='rm75_pro_worker.py':
        argv=proc['argv'];output=Path(argv[argv.index('--output')+1])
        if int(argv[argv.index('--task-index')+1]) not in range(80):
            issues.append({'category':'scope_violation','pid':proc['pid'],'error':'Task index outside 0..79'})
        allowed=output.is_relative_to(root/'phases') or (state.get('status')=='VALIDATING_CORRECTED_EXECUTION' and output.is_relative_to(root/'runtime_validation'))
        if not allowed:
            issues.append({'category':'infrastructure_error','error':'Worker output outside owned phase or declared regression folders'})
            continue
        logfile=output.parent/(output.name+'.log')
        decisions=output/'decisions.jsonl';requests=output/'model_requests.jsonl'
        episode={'pid':proc['pid'],'output':str(output),'log':str(logfile),
                 'decisions_recorded':len(decisions.read_text().splitlines()) if decisions.exists() else 0,
                 'model_responses_recorded':len(requests.read_text().splitlines()) if requests.exists() else 0}
        age=float(Path('/proc/uptime').read_text().split()[0])-int(proc['start_ticks'])/os.sysconf('SC_CLK_TCK')
        episode['worker_age_seconds']=age
        active_episodes.append(episode)
        if age>650:
            issues.append({'category':'infrastructure_error','pid':proc['pid'],'error':'Worker exceeded the frozen deadline plus shutdown allowance'})
        if logfile.exists():
            tail=logfile.read_text(errors='replace').splitlines()[-20:]
            fault=next((line for line in tail if 'SIMULATION_FAILURE' in line or 'Model HTTP' in line
                        or 'WARNING: Nan, Inf' in line or 'Traceback (most recent call last)' in line),None)
            if fault:issues.append({'category':'numerical_or_interface_failure','pid':proc['pid'],
                                    'output':str(output),'log':str(logfile),'error':fault,'log_tail':tail})
snapshot={'checked_beijing':datetime.now(timezone(timedelta(hours=8))).isoformat(),'root':str(root),
          'run_status':state,'phases':phases,'processes':processes,'issues':issues,'saved_alerts':alerts,
          'active_episodes':active_episodes,
          'healthy':not issues,'automatic_restart':False,'planned_episodes':4000,'only_position_and_task':True}
folder=root/'monitoring';folder.mkdir(exist_ok=True)
stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
path=folder/(stamp+'.json');path.write_text(json.dumps(snapshot,indent=2))
if issues and args.enforce:
    # Confirm argv and process start time again, then stop only this owned queue.
    queues=[p for p in processes if p['role']=='rm75_pro_queue.py']
    stopped=[]
    for queue in queues:
        if same(queue):os.kill(queue['pid'],signal.SIGINT);stopped.append(queue['pid'])
    if state.get('status')=='VALIDATING_CORRECTED_EXECUTION':
        for proc in processes:
            if proc['role'] in ('rm75_pro_worker.py','coordinate_split_v3.py') and same(proc):
                os.kill(proc['pid'],signal.SIGINT);stopped.append(proc['pid'])
    snapshot['enforced_queue_stop_pids']=stopped
    alert={'category':'supervisor_detected_failure','utc':datetime.now(timezone.utc).isoformat(),
           'issues':issues,'snapshot':str(path),'stopped_queue_pids':stopped,'metric_eligible':False}
    alert_folder=root/'alerts';alert_folder.mkdir(exist_ok=True)
    if stopped or not alerts:
        (alert_folder/(stamp+'_supervisor.json')).write_text(json.dumps(alert,indent=2))
path.write_text(json.dumps(snapshot,indent=2))
tmp=folder/'latest.json.tmp';tmp.write_text(json.dumps(snapshot,indent=2));tmp.replace(folder/'latest.json')
print(json.dumps(snapshot,indent=2))

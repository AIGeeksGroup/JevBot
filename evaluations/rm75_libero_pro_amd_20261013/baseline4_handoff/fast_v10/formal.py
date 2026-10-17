"""Explicit formal 4000-episode launcher; no automatic retry after a fault."""
import argparse,contextlib,datetime,json,os,signal,subprocess,sys,time,shutil
from pathlib import Path
from common import read,write,append,verify_runtime,limit_threads,sha
from report import export
limit_threads()
@contextlib.contextmanager
def campaign_lock(root):
    import fcntl
    with (root/'campaign.lock').open('a') as f:
        try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another owned campaign is active')
        try:yield
        finally:fcntl.flock(f.fileno(),fcntl.LOCK_UN)
def health(root):
    import urllib.request
    with urllib.request.urlopen('http://127.0.0.1:8904/health',timeout=10) as r:v=json.load(r)
    if v.get('status')!='READY' or v.get('source_manifest_sha256')!=verify_runtime(root):raise RuntimeError('Native model service is not healthy or its freeze differs')
def owned_stop(p,start):
    if p.poll() is not None:return
    stat=Path('/proc')/str(p.pid)/'stat'
    if not stat.exists() or stat.read_text().rsplit(')',1)[1].split()[19]!=start or os.getpgid(p.pid)!=p.pid:raise RuntimeError('Worker identity changed; refusing signal')
    os.killpg(p.pid,signal.SIGTERM)
    try:p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        if stat.exists() and stat.read_text().rsplit(')',1)[1].split()[19]==start:os.killpg(p.pid,signal.SIGKILL);p.wait()
def run_worker(root,t,i,output,*,interface_only=False):
    if output.exists():raise RuntimeError('Prior attempt exists; never overwrite/retry automatically')
    output.parent.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,str(root/'worker.py'),'--root',str(root),'--task-index',str(t),'--init-index',str(i),'--output',str(output)]
    if interface_only:command.append('--interface-only')
    with output.with_suffix('.log').open('x') as log:
        p=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        start=(Path('/proc')/str(p.pid)/'stat').read_text().rsplit(')',1)[1].split()[19]
        write(root/'active_worker.json',{'pid':p.pid,'start_ticks':start,'task_index':t,'init_index':i,'output':str(output)})
        try:code=p.wait(timeout=read(root/'FROZEN_PROTOCOL.json')['pilot_watchdog_seconds'])
        except BaseException:owned_stop(p,start);raise
        finally:write(root/'active_worker.json',{'state':'NONE','last_worker_exit':p.poll(),'last_output':str(output)})
    result=read(output/'result.json') if (output/'result.json').exists() else {'status':'INFRASTRUCTURE_FAULT','metric_eligible':False,'success':False,'task_index':t,'init_index':i,'error':'Missing result'}
    if code:result.update(status='INFRASTRUCTURE_FAULT',metric_eligible=False,worker_exit=code)
    return result
def admit(root):
    source=verify_runtime(root)
    for name in ['INDEPENDENT_AUDIT_PASS.json','FULL_INTERFACE_AUDIT_PASS.json','REAL_RM75_CONTROL_PROBE_PASS.json','POSE_TARGET_FIDELITY_PASS.json']:
        v=read(root/name)
        if v.get('status')!='PASS' or v.get('source_manifest_sha256')!=source:raise RuntimeError('Current-freeze acceptance missing: '+name)
    if (root/'FORMAL_STOPPED_FAULT.json').exists():raise RuntimeError('Unresolved prior infrastructure fault; diagnose before recovery')
    pilot=read(root/'PILOT_SUMMARY.json')
    if pilot['valid_complete_episodes']!=3:raise RuntimeError('Three complete pilot episodes required')
    # Project each observed request/step to the longest declared episode;
    # early finish must not make a 4000-episode storage estimate look tiny.
    # Never expand paid storage automatically.
    folders=[root/'pilot'/f'case_{i:02d}' for i in range(1,4)]
    projections=[]
    for p in folders:
        r=read(p/'result.json');steps=r['control']['control_steps'];requests=r['model']['logical_requests']
        fixed=sum(x.stat().st_size for x in p.iterdir() if x.is_file() and x.name not in {'trajectory.npz','requests.jsonl','control_trace.jsonl'})
        variable=(p/'trajectory.npz').stat().st_size*521/max(1,steps+1)+(p/'requests.jsonl').stat().st_size*521/max(1,requests)+(p/'control_trace.jsonl').stat().st_size*520/max(1,steps)
        projections.append(fixed+variable)
    existing=[json.loads(x) for x in (root/'FORMAL_RESULTS.jsonl').read_text().splitlines()] if (root/'FORMAL_RESULTS.jsonl').exists() else []
    export(root,existing,'ADMISSION_CHECK') # Validate existing rows before dispatch.
    required=max(projections)*max(0,4000-len(existing))*1.25+5*2**30
    if shutil.disk_usage(root).free<required:raise RuntimeError('Data disk cannot fit pilot-based output projection plus reserve. Expand/move storage before formal launch. Required free bytes='+str(int(required)))
    health(root);return {'source_manifest_sha256':source,'estimated_required_output_free_bytes':int(required)}
def launch(root,*,resume=False,wall_budget_hours=None):
    from resource_gate import simulation_gate
    simulation_gate()
    with campaign_lock(root):
        admission=admit(root);ledger=root/'FORMAL_RESULTS.jsonl';rows=[]
        if ledger.exists():
            if not resume:raise RuntimeError('Formal ledger exists; explicit --resume required')
            rows=[json.loads(x) for x in ledger.read_text().splitlines()]
        from report import build
        build(rows)
        seen={(r['task_index'],r['init_index']) for r in rows}
        if len(seen)!=len(rows):raise RuntimeError('Duplicate ledger pair')
        if any(r.get('source_manifest_sha256')!=admission['source_manifest_sha256'] for r in rows):raise RuntimeError('Old results belong to a different source freeze')
        os.environ['BASELINE4_CAMPAIGN_MODE']='formal';began=time.monotonic();write(root/'FORMAL_LAUNCH.json',{**admission,'explicit_command_line_launch':True,'resume':resume,'wall_budget_hours':wall_budget_hours,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
        try:
            for i in range(50):
                for t in range(80):
                    if (t,i) in seen:continue
                    if wall_budget_hours is not None and time.monotonic()-began>=wall_budget_hours*3600:
                        export(root,rows,'DECLARED_WALL_BUDGET_REACHED');return
                    if shutil.disk_usage(root).free<5*2**30:raise RuntimeError('Disk free-space reserve reached')
                    health(root);output=root/'formal'/f'task_{t:03d}'/f'init_{i:02d}'
                    r=run_worker(root,t,i,output)
                    if r['status']!='VALID_EPISODE' or not r.get('metric_eligible') or r.get('not_formal_metrics',True):
                        write(root/'FORMAL_STOPPED_FAULT.json',{'task_index':t,'init_index':i,'output':str(output),'result':r,'source_manifest_sha256':admission['source_manifest_sha256']});raise RuntimeError('Infrastructure fault quarantined; campaign stopped')
                    append(ledger,r);rows.append(r);seen.add((t,i));export(root,rows)
            v=export(root,rows,'COMPLETE')
            if not v['complete_verified'] or seen!={(t,i) for t in range(80) for i in range(50)}:raise RuntimeError('4000 unique valid episodes not verified')
            write(root/'COMPLETE_TWO_PERTURBATIONS.json',{'status':'PASS','unique_valid_episodes':4000,'source_manifest_sha256':admission['source_manifest_sha256']});(root/'COMPLETE').write_text('4000 unique valid episodes; position/task only\n')
        except BaseException as e:
            export(root,rows,'STOPPED')
            if not (root/'FORMAL_STOPPED_FAULT.json').exists():write(root/'FORMAL_STOPPED_FAULT.json',{'error_type':type(e).__name__,'error':str(e),'source_manifest_sha256':admission['source_manifest_sha256']})
            raise
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--resume',action='store_true');p.add_argument('--wall-budget-hours',type=float);a=p.parse_args()
    if a.wall_budget_hours is not None and a.wall_budget_hours<=0:raise SystemExit('Positive wall budget required')
    launch(Path(a.root).resolve(),resume=a.resume,wall_budget_hours=a.wall_budget_hours)
if __name__=='__main__':main()

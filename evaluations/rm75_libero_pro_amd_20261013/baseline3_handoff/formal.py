"""Explicit 4000-episode campaign with per-episode independent audit."""
import argparse,contextlib,datetime,json,os,signal,subprocess,sys,time,shutil
from pathlib import Path
from common import read,write,append,sha,verify_runtime,limit_threads
from report import build,export,load_ledger
from process_control import identity,stop_child
limit_threads()
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='')
@contextlib.contextmanager
def campaign_lock(root):
    import fcntl
    with (root/'campaign.lock').open('a') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another campaign is active in this runtime')
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)
def health(root):
    from local_client import verify_server
    verify_server(root,check_weights=True)
    import urllib.request
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:8003/health',timeout=5) as response:
        if response.status!=200:raise RuntimeError('Native model is not healthy')
def run_owned(root,argv,log_path,*,kind,task=None,init=None):
    log_path.parent.mkdir(parents=True,exist_ok=True)
    with log_path.open('xb',buffering=0) as log:
        process=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        record=identity(process.pid);record.update(kind=kind,task_index=task,init_index=init,log_path=str(log_path),output=str(log_path.parent if kind=='audit' else log_path.with_suffix('')))
        write(root/'active_worker.json',record)
        try:return process.wait(timeout=read(root/'FROZEN_PROTOCOL.json')['pilot_watchdog_seconds'])
        except BaseException:stop_child(process,record);raise
        finally:write(root/'active_worker.json',dict(state='NONE',last_worker_exit=process.poll(),last_kind=kind,last_log=str(log_path)))
def verify_row_artifacts(root,row):
    folder=Path(row['output']).resolve();folder.relative_to(root/'formal');proof=row['independent_audit'];audit_path=Path(proof['path']).resolve();audit_path.relative_to(folder)
    if sha(audit_path)!=proof['sha256'] or sha(folder/'result.json')!=proof['result_sha256']:raise RuntimeError('Formal evidence changed')
    audit=read(audit_path)
    if audit['status']!='PASS' or audit['source_manifest_sha256']!=row['source_manifest_sha256'] or audit['audited_result_sha256']!=proof['result_sha256']:raise RuntimeError('Audit/result mismatch')
    original=read(folder/'result.json')
    for key in original:
        if original[key]!=row[key]:raise RuntimeError('Ledger differs from closed worker result: '+key)
    for name,want in audit['audited_files_sha256'].items():
        if sha(folder/name)!=want:raise RuntimeError('Audited artifact changed: '+name)
def audit_closed_episode(root,folder):
    audit_dir=folder/'independent_audit'
    if audit_dir.exists():raise RuntimeError('Audit output already exists; inspect it without overwriting')
    argv=[sys.executable,str(root/'audit.py'),'--root',str(root),'--episode',str(folder),'--output',str(audit_dir)]
    began=time.monotonic();code=run_owned(root,argv,folder/'independent_audit.log',kind='audit')
    if code:raise RuntimeError('Independent episode audit failed; preserve result, never reissue model requests')
    proof=read(audit_dir/'AUDIT_PASS.json')
    if proof['status']!='PASS' or proof['additional_model_calls'] or proof['additional_physics_steps']:raise RuntimeError('Invalid independent audit receipt')
    return dict(status='PASS',path=str(audit_dir/'AUDIT_PASS.json'),sha256=sha(audit_dir/'AUDIT_PASS.json'),result_sha256=sha(folder/'result.json'),source_manifest_sha256=verify_runtime(root)),time.monotonic()-began
def storage_projection(root,remaining):
    if remaining<=0:return 0
    projected=[]
    for number in range(1,4):
        p=root/'pilot'/f'case_{number:02d}';r=read(p/'result.json');n=r['control']['control_steps'];req=r['model']['logical_requests'];cap=520
        variable={'trajectory.npz':(cap+1)/max(1,n+1),'requests.jsonl':(cap+100)/max(1,req),'native_raw_responses.jsonl':4*(cap+100)/max(1,r['model']['native_http_requests']),'commands.jsonl':(cap+100)/max(1,len((p/'commands.jsonl').read_text().splitlines())),'control_trace.jsonl':cap/max(1,n)}
        total=sum(x.stat().st_size*variable.get(x.name,1) for x in p.iterdir() if x.is_file())
        projected.append(total+1024*1024) # Two independent-scoring XMLs and receipts.
    return int(max(projected)*remaining*1.5+5*2**30)
def admit(root):
    source=verify_runtime(root)
    for name in ['PRECHECKS_PASS.json','PILOT_ACCEPTED.json','INDEPENDENT_AUDIT_PASS.json','NATIVE_SMOKE_PASS.json']:
        value=read(root/name)
        if value.get('status')!='PASS' or value.get('source_manifest_sha256')!=source:raise RuntimeError('Current-target acceptance missing: '+name)
    if read(root/'PILOT_ACCEPTED.json')['valid_episodes']!=3:raise RuntimeError('Three complete audited episodes required; success count may be zero')
    if read(root/'PRECHECKS_PASS.json')['real_scene_conditions']!=80 or read(root/'PRECHECKS_PASS.json')['initial_states_checked']!=4000:raise RuntimeError('Full input/interface check required')
    if (root/'FORMAL_STOPPED_FAULT.json').exists():raise RuntimeError('Unresolved infrastructure fault; preserve and diagnose before recovery')
    rows=load_ledger(root);build(rows)
    for row in rows:
        if row['source_manifest_sha256']!=source:raise RuntimeError('Prior result belongs to another source freeze')
        verify_row_artifacts(root,row)
    seen={(r['task_index'],r['init_index']) for r in rows}
    for folder in (root/'formal').glob('task_*/init_*') if (root/'formal').exists() else []:
        if folder.is_dir():
            pair=(int(folder.parent.name.split('_')[1]),int(folder.name.split('_')[1]))
            if pair not in seen:raise RuntimeError('Unlogged attempt exists: '+str(folder)+'. Inspect/adopt completed evidence; never overwrite or reroll it.')
    required=storage_projection(root,4000-len(rows))
    if shutil.disk_usage(root).free<required:raise RuntimeError('Insufficient storage including reserve. Required currently free bytes='+str(required))
    if len(rows)<4000:health(root)
    return dict(source_manifest_sha256=source,estimated_required_free_bytes=required)
def launch(root,*,resume=False,wall_budget_hours=None):
    from resource_gate import simulation_gate
    simulation_gate()
    with campaign_lock(root):
        admission=admit(root);rows=load_ledger(root)
        if rows and not resume:raise RuntimeError('Existing formal ledger requires explicit --resume')
        seen={(r['task_index'],r['init_index']) for r in rows};os.environ['BASELINE3_CAMPAIGN_MODE']='formal';began=time.monotonic()
        write(root/'formal_queue_identity.json',identity(os.getpid()))
        write(root/'FORMAL_LAUNCH.json',dict(**admission,resume=resume,explicit_command_line_launch=True,wall_budget_hours=wall_budget_hours,started_beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()))
        try:
            for i in range(50):
                for t in range(80):
                    if (t,i) in seen:continue
                    if wall_budget_hours is not None and time.monotonic()-began>=wall_budget_hours*3600:
                        export(root,rows,'DECLARED_WALL_BUDGET_REACHED');return
                    if shutil.disk_usage(root).free<5*2**30:raise RuntimeError('Storage reserve reached; no new episode started')
                    verify_runtime(root);health(root);folder=root/'formal'/f'task_{t:03d}'/f'init_{i:02d}'
                    if folder.exists():raise RuntimeError('Prior attempt exists; no overwrite')
                    episode_began=time.monotonic()
                    argv=[sys.executable,str(root/'worker.py'),'--root',str(root),'--task-index',str(t),'--init-index',str(i),'--output',str(folder)]
                    code=run_owned(root,argv,folder.with_suffix('.log'),kind='episode',task=t,init=i)
                    if not (folder/'result.json').exists():raise RuntimeError('Worker exit without result receipt')
                    result=read(folder/'result.json')
                    if code or result['status']!='VALID_EPISODE' or not result.get('metric_eligible') or result.get('not_formal_metrics',True):raise RuntimeError('Worker fault; preserve and quarantine this episode')
                    proof,audit_seconds=audit_closed_episode(root,folder)
                    row={**result,'output':str(folder),'independent_audit':proof,'audit_wall_seconds':audit_seconds,'queue_wall_seconds':time.monotonic()-episode_began}
                    build(rows+[row]);verify_row_artifacts(root,row);append(root/'FORMAL_RESULTS.jsonl',row);rows.append(row);seen.add((t,i));export(root,rows)
            verify_runtime(root)
            for row in rows:verify_row_artifacts(root,row)
            summary=export(root,rows,'COMPLETE')
            if not summary['complete_verified']:raise RuntimeError('4000 unique valid audited pairs not verified')
            write(root/'COMPLETE_TWO_PERTURBATIONS.json',dict(status='PASS',unique_valid_episodes=4000,source_manifest_sha256=admission['source_manifest_sha256'],all_episodes_independently_audited=True))
            (root/'COMPLETE').write_text('4000 unique valid audited episodes; position/task only\n')
        except BaseException as error:
            write(root/'FORMAL_STOPPED_FAULT.json',dict(error_type=type(error).__name__,error=str(error),last_task_index=locals().get('t'),last_init_index=locals().get('i'),output=str(locals().get('folder','')),valid_completed=len(rows),source_manifest_sha256=admission['source_manifest_sha256'],stopped_beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()))
            export(root,rows,'STOPPED')
            raise
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--resume',action='store_true');p.add_argument('--admission-only',action='store_true');p.add_argument('--wall-budget-hours',type=float);a=p.parse_args();root=Path(a.root).resolve()
    if a.wall_budget_hours is not None and a.wall_budget_hours<=0:raise SystemExit('Positive wall budget required')
    if a.admission_only:
        with campaign_lock(root):print(json.dumps(admit(root),indent=2))
    else:
        def stop(*args):raise RuntimeError('Operator requested stop; preserve active attempt before explicit recovery')
        signal.signal(signal.SIGTERM,stop);launch(root,resume=a.resume,wall_budget_hours=a.wall_budget_hours)
if __name__=='__main__':main()

"""Explicit recovery preserving valid failures; never issues model requests."""
import argparse,json,datetime,shutil,sys,time
from pathlib import Path
from common import read,write,append,sha,verify_runtime,limit_threads
from process_control import active
from formal import campaign_lock,run_owned,verify_row_artifacts
from report import build,export,load_ledger
limit_threads()
def inactive(root):
    for name in ['formal_queue_identity.json','active_worker.json']:
        p=root/name
        if p.exists() and 'pid' in read(p) and active(read(p)):raise RuntimeError('Owned campaign/worker still active; no recovery mutation allowed')
def orphans(root,rows):
    seen={(r['task_index'],r['init_index']) for r in rows};out=[]
    for p in sorted((root/'formal').glob('task_*/init_*')) if (root/'formal').exists() else []:
        if p.is_dir():
            pair=(int(p.parent.name.split('_')[1]),int(p.name.split('_')[1]))
            if pair not in seen:out.append(p)
    return out
def archive_fault_marker(root,reason):
    marker=root/'FORMAL_STOPPED_FAULT.json'
    if marker.exists():
        folder=root/'fault_history';folder.mkdir(exist_ok=True)
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        target=folder/('RESOLVED_'+stamp+'.json');marker.rename(target)
        write(folder/('RESOLUTION_'+stamp+'.json'),dict(reason=reason,old_fault=str(target),automatic_restart=False))
def recover(root,mode,reason=None,confirm=False):
    source=verify_runtime(root);rows=load_ledger(root);build(rows);pending=orphans(root,rows)
    if mode=='inspect':return dict(source_manifest_sha256=source,valid_completed=len(rows),fault=read(root/'FORMAL_STOPPED_FAULT.json') if (root/'FORMAL_STOPPED_FAULT.json').exists() else None,unlogged_attempts=[dict(path=str(p),result_status=read(p/'result.json').get('status') if (p/'result.json').exists() else 'INCOMPLETE') for p in pending])
    if not reason or not confirm:raise RuntimeError('Mutation requires --reason and --confirmed-infrastructure-only; diagnose first')
    with campaign_lock(root):
        inactive(root)
        for row in rows:verify_row_artifacts(root,row)
        if mode=='adopt-completed':
            for folder in pending:
                p=folder/'result.json'
                if not p.exists():continue
                r=read(p)
                if r.get('status')!='VALID_EPISODE' or not r.get('metric_eligible'):continue
                if r.get('not_formal_metrics',True) or r.get('source_manifest_sha256')!=source:raise RuntimeError('Orphan is not a current-freeze formal episode')
                stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
                out=folder/('recovery_audit_'+stamp);began=time.monotonic()
                argv=[sys.executable,str(root/'audit.py'),'--root',str(root),'--episode',str(folder),'--output',str(out)]
                if run_owned(root,argv,folder/('recovery_audit_'+stamp+'.log'),kind='audit_recovery'):raise RuntimeError('Completed evidence did not audit; keep original result, do not reroll')
                receipt=out/'AUDIT_PASS.json';a=read(receipt)
                proof=dict(status='PASS',path=str(receipt),sha256=sha(receipt),result_sha256=sha(p),source_manifest_sha256=source)
                seconds=time.monotonic()-began
                row={**r,'output':str(folder),'independent_audit':proof,'audit_wall_seconds':seconds,'queue_wall_seconds':r['wall_seconds']+seconds,'recovery_reason':reason,'queue_time_basis':'Closed worker wall plus recovery audit; downtime excluded, original process-start overhead unavailable'}
                build(rows+[row]);verify_row_artifacts(root,row);append(root/'FORMAL_RESULTS.jsonl',row);rows.append(row)
        elif mode=='quarantine-incomplete':
            for folder in pending:
                p=folder/'result.json';r=read(p) if p.exists() else {}
                if r.get('status')=='VALID_EPISODE' and r.get('metric_eligible'):raise RuntimeError('A valid completed result must be adopted, never quarantined/rerolled')
            for folder in pending:
                stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
                target=root/'quarantine'/folder.parent.name/(folder.name+'_'+stamp);target.parent.mkdir(parents=True,exist_ok=True)
                folder.resolve().relative_to((root/'formal').resolve());target.resolve().relative_to(root.resolve())
                if target.exists():raise RuntimeError('Quarantine target already exists')
                shutil.move(str(folder),str(target));log=folder.with_suffix('.log')
                if log.exists():shutil.move(str(log),str(target/'original_worker.log'))
                write(target/'QUARANTINE_REASON.json',dict(reason=reason,excluded_from_model_failure_rate=True,source_manifest_sha256=source))
        if not orphans(root,rows):archive_fault_marker(root,reason)
        value=export(root,rows,'RECOVERY_REQUIRES_EXPLICIT_RESUME');value['remaining_unlogged_attempts']=[str(x) for x in orphans(root,rows)]
        return value
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('mode',choices=['inspect','adopt-completed','quarantine-incomplete']);p.add_argument('--reason');p.add_argument('--confirmed-infrastructure-only',action='store_true');a=p.parse_args()
    print(json.dumps(recover(Path(a.root).resolve(),a.mode,a.reason,a.confirmed_infrastructure_only),indent=2))

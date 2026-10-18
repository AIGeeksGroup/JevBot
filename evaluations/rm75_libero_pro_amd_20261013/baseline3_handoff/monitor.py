"""Read-only progress/fault snapshot. Never restarts, stops or changes a job."""
import argparse,json,datetime,shutil
from pathlib import Path
from common import read,verify_runtime,limit_threads
from process_control import active
from report import load_ledger,build
limit_threads()
def snapshot(root):
    out=dict(checked_beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),runtime=str(root),jobs={},faults=[])
    try:out['source_manifest_sha256']=verify_runtime(root)
    except Exception as error:out['faults'].append(dict(kind='SOURCE_DRIFT',error=str(error)))
    for name in ['formal_queue_identity.json','active_worker.json','native_server_identity.json']:
        file=root/name
        if file.exists():
            d=read(file);d['active']=active(d) if 'pid' in d else False;out['jobs'][name]=d
    for name in ['FORMAL_STOPPED_FAULT.json','PILOT_STOPPED.json','PRECHECK_FAULT.json','INTERFACE_FAULT.json']:
        if (root/name).exists():out['faults'].append(dict(kind=name,evidence=read(root/name)))
    for name in ['PRECHECKS_PASS.json','PILOT_ACCEPTED.json','PILOT_SUMMARY.json','COMPLETE_TWO_PERTURBATIONS.json']:
        if (root/name).exists():out[name]=read(root/name)
    try:out['formal']=build(load_ledger(root))
    except Exception as error:out['faults'].append(dict(kind='LEDGER',error=str(error)))
    queue_active=out['jobs'].get('formal_queue_identity.json',{}).get('active',False)
    if queue_active and out.get('formal',{}).get('completed_valid',0)<4000 and not out['jobs'].get('native_server_identity.json',{}).get('active',False):out['faults'].append(dict(kind='NATIVE_SERVER_EXITED'))
    if (root/'FORMAL_LAUNCH.json').exists() and not queue_active and not out.get('formal',{}).get('complete_verified') and not out['faults']:
        f=root/'reports/FINAL_SUMMARY.json';lifecycle=read(f).get('lifecycle') if f.exists() else None
        if lifecycle not in ['DECLARED_WALL_BUDGET_REACHED','RECOVERY_REQUIRES_EXPLICIT_RESUME']:out['faults'].append(dict(kind='QUEUE_EXITED_WITHOUT_COMPLETION_OR_DECLARED_BUDGET'))
    worker=out['jobs'].get('active_worker.json',{});path=Path(worker.get('output','/MISSING'))
    if path.is_dir() and (path/'progress.json').exists():out['worker_progress']=read(path/'progress.json')
    out['disk_free_bytes']=shutil.disk_usage(root).free
    for name in ['memory.max','memory.current','cpu.max']:
        p=Path('/sys/fs/cgroup')/name
        if p.exists():out[name]=p.read_text().strip()
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();value=snapshot(Path(a.root).resolve());print(json.dumps(value,indent=2));raise SystemExit(2 if value['faults'] else 0)

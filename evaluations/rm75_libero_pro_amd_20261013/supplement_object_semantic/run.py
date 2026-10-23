"""Explicitly dispatch the unchanged baseline-specific formal engine, then merge."""
import argparse,os,signal,subprocess,sys
from pathlib import Path
from sup_common import *

def command(root,baseline,*,resume=False,max_spend_usd=None,wall_budget_hours=None):
    if baseline==1:
        if wall_budget_hours is not None:raise ValueError('B1 has no wall-budget switch; use the original controlled stop procedure')
        return [sys.executable,str(root/'coordinate_split_v3.py'),str(root)]
    if baseline==2:
        if max_spend_usd is None or not 0<max_spend_usd<float('inf'):raise ValueError('B2 requires an explicit finite total ceiling for THIS supplemental runtime')
        if wall_budget_hours is not None:raise ValueError('B2 uses its original funds/time guards')
        return [sys.executable,str(root/'operator_package/tools/b2_campaign.py'),'--run-root',str(root),'--mode','formal','--max-spend-usd',str(max_spend_usd)]
    result=[sys.executable,str(root/'formal.py'),'--root',str(root)]
    if resume:result.append('--resume')
    if wall_budget_hours is not None:
        if not 0<wall_budget_hours<float('inf'):raise ValueError('Positive finite wall budget required')
        result+=['--wall-budget-hours',str(wall_budget_hours)]
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--resume',action='store_true');p.add_argument('--max-spend-usd',type=float);p.add_argument('--wall-budget-hours',type=float);a=p.parse_args();root=Path(a.root).resolve()
    from table import linked_stages,export
    baseline,before,after=linked_stages(root)
    if after['rows'] and not a.resume:raise RuntimeError('Existing supplement ledger requires explicit --resume')
    os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='')
    def stop(signum,frame):raise KeyboardInterrupt('Operator stopped the supplemental dispatcher')
    signal.signal(signal.SIGTERM,stop)
    import fcntl
    with (root/'supplement_dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        argv=command(root,baseline,resume=a.resume,max_spend_usd=a.max_spend_usd,wall_budget_hours=a.wall_budget_hours)
        process=subprocess.Popen(argv,cwd=root,start_new_session=True)
        stat=Path('/proc')/str(process.pid)/'stat'
        start=stat.read_text().rsplit(')',1)[1].split()[19]
        try:code=process.wait()
        except BaseException:
            if process.poll() is None and stat.exists() and stat.read_text().rsplit(')',1)[1].split()[19]==start and os.getpgid(process.pid)==process.pid:
                os.killpg(process.pid,signal.SIGINT)
                try:process.wait(timeout=30)
                except subprocess.TimeoutExpired:raise RuntimeError('Owned driver is still stopping; inspect it before any restart')
            raise
        if code:raise RuntimeError('Supplement stopped; preserve fault evidence. No automatic retry.')
        value=export(root)
        print(json.dumps(dict(status='ALL_FOUR_PERTURBATIONS_COMPLETE' if value['complete_verified'] else 'SUPPLEMENT_PARTIAL',completed_valid=value['completed_valid'],reports=str(root/'reports/four_perturbations')),ensure_ascii=False,indent=2))

if __name__=='__main__':main()

"""Serial offline audit and exactly three preregistered complete cloud episodes."""
import os
for n in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","MAX_JOBS","LP_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[n]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='glfw',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from protocol import atomic_json, digest, TASK_CAPS, InterfaceFault


def b1_health(root):
    ref=json.loads((root/'reference.json').read_text())
    b1=Path(ref['baseline1_root'])
    if digest(b1/'manifest.json') != ref['baseline1_manifest_sha256']:
        raise InterfaceFault('Baseline1 manifest changed')
    proc=subprocess.run([sys.executable,str(b1/'monitor_baseline1_split.py'),str(b1)],capture_output=True,text=True,timeout=40)
    if proc.returncode != 0: raise InterfaceFault('Baseline1 health monitor unavailable')
    health=json.loads(proc.stdout)
    if not health.get('healthy'): raise InterfaceFault('Baseline1 monitor reports a fault; protect its active run')
    return {'healthy':True,'checked_utc':datetime.now(timezone.utc).isoformat()}


def identity(pid):
    p=Path('/proc/%s/stat'%pid)
    if not p.exists(): return None
    fields=p.read_text().rsplit(')',1)[1].split()
    return {'pid':pid,'start_ticks':fields[19]}


def stop_owned(process, expected):
    if process.poll() is not None: return
    current=identity(process.pid)
    if current != expected or os.getpgid(process.pid) != process.pid:
        raise InterfaceFault('Worker identity differs; refuse to signal unrelated process')
    os.killpg(process.pid,signal.SIGTERM)
    try: process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        if identity(process.pid) != expected: raise InterfaceFault('Identity changed during stop')
        os.killpg(process.pid,signal.SIGKILL); process.wait()


def run_case(root, folder, tid, init, *, offline=False, control_probe=False, deadline=120):
    command=[sys.executable,str(root/'worker.py'),'--root',str(root),'--task-index',str(tid),'--init-index',str(init),'--output',str(folder)]
    if offline: command.append('--interface-only')
    if control_probe: command.append('--control-probe')
    began=time.monotonic()
    with folder.with_suffix('.log').open('w') as log:
        process=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        expected=identity(process.pid)
        atomic_json(root/'active_worker.json',dict(expected,argv=command,output=str(folder),started_utc=datetime.now(timezone.utc).isoformat(),deadline_seconds=deadline))
        try: code=process.wait(timeout=deadline)
        except subprocess.TimeoutExpired:
            stop_owned(process,expected); code=124
        except BaseException:
            stop_owned(process,expected); raise
    value=json.loads((folder/'result.json').read_text()) if (folder/'result.json').exists() else {'status':'INFRASTRUCTURE_FAULT','error':'Missing worker result','metric_eligible':False}
    if code != 0: value.update(status='INFRASTRUCTURE_FAULT',metric_eligible=False,worker_exit=code)
    value['queue_observed_complete_wall_seconds']=time.monotonic()-began
    atomic_json(root/'active_worker.json',{'state':'NONE','last_output':str(folder),'last_worker_exit':code})
    return value


def offline(root, reuse=None):
    folder=root/'offline_validation'
    folder.mkdir(exist_ok=False)
    unit=subprocess.run([sys.executable,'-m','unittest','-v','test_protocol'],cwd=root,capture_output=True,text=True,timeout=30)
    (folder/'unit_tests.txt').write_text(unit.stdout+unit.stderr)
    if unit.returncode: raise InterfaceFault('Offline contract tests failed')
    records=[]
    b1_health(root)
    import numpy as np
    tasks=json.loads((root/'tasks.json').read_text())
    for task in tasks:
        states=np.load(task['init_npy'],allow_pickle=False)
        if len(states)!=50 or len({r.tobytes() for r in states})!=50 or not np.isfinite(states).all():
            raise InterfaceFault('Official initial-state inventory failed')
    if reuse:
        import ast
        reuse=Path(reuse).resolve()
        old=json.loads((reuse/'source_manifest.json').read_text())['hashes']
        current=json.loads((root/'source_manifest.json').read_text())['hashes']
        for name in old:
            if name not in ('worker.py','queue.py','test_protocol.py') and current.get(name)!=old[name]:
                raise InterfaceFault('Cannot reuse bindings after a relevant source/input change: '+name)
        class StripDiagnosticBranch(ast.NodeTransformer):
            def visit_If(self,node):
                if isinstance(node.test,ast.Name) and node.test.id=='interface_only': return ast.Pass()
                return self.generic_visit(node)
        def production_ast(path):
            return ast.dump(StripDiagnosticBranch().visit(ast.parse(path.read_text())),include_attributes=False)
        if production_ast(reuse/'worker.py')!=production_ast(root/'worker.py'):
            raise InterfaceFault('Production worker changed; complete binding rerun required')
    for tid in range(80):
        if reuse:
            result=json.loads((reuse/'offline_validation'/('binding_%02d'%tid)/'result.json').read_text())
            if result['task_index']!=tid or result['init_index']!=0 or not result.get('initial_nonrobot_exact_match') or result.get('counterfactual_goal_leakage_check')!='PASS':
                raise InterfaceFault('Historical binding receipt does not prove this case')
            if any(result['mujoco_warnings'].values()): raise InterfaceFault('Historical binding warning')
        else:
            result=run_case(root,folder/('binding_%02d'%tid),tid,0,offline=True)
        records.append({'task_index':tid,'status':result['status'],'wall_seconds':result.get('wall_seconds'),'goal_atoms_bound':result.get('goal_atoms_bound')})
        atomic_json(root/'OFFLINE_PROGRESS.json',{'stage':'binding','completed':len(records),'total':80,'records':records})
        if result['status']!='INTERFACE_PASS':
            atomic_json(root/'OFFLINE_FAULT.json',{'case':tid,'result':result,'artifact':str(folder/('binding_%02d'%tid))})
            raise InterfaceFault('Binding test failed: %s'%tid)
        if tid%10==9: b1_health(root)
    controls=[]
    for tid in (0,10,20,30):
        result=run_case(root,folder/('control_%02d'%tid),tid,0,offline=True,control_probe=True,deadline=180)
        controls.append({'task_index':tid,'result':result})
        if result['status']!='INTERFACE_PASS':
            atomic_json(root/'OFFLINE_FAULT.json',{'case':tid,'result':result,'artifact':str(folder/('control_%02d'%tid))})
            raise InterfaceFault('Control test failed: %s'%tid)
    report={'status':'PASS','checked_utc':datetime.now(timezone.utc).isoformat(),'bindings_checked':80,'control_probe_families':4,
            'goal_leakage_counterfactual_cases':80,'model_requests':0,'unit_tests_passed':True,
            'source_manifest_sha256':digest(root/'source_manifest.json'),'bindings':records,'control_diagnostics':controls,'baseline1':b1_health(root)}
    report['binding_validation_mode']='SOURCE_EQUIVALENT_REUSE_ONLY_DIAGNOSTIC_BRANCH_CHANGED' if reuse else 'COMPLETE_FRESH_BINDING_RUN'
    report['binding_evidence_history']=str(reuse) if reuse else None
    atomic_json(root/'INTERFACE_VALIDATED.json',report)
    return {'status':'PASS','bindings_checked':80,'control_probe_families':4,'model_requests':0}


def summarize(root):
    rows=[]
    pilot=root/'pilot'
    for file in sorted(pilot.glob('case_*/result.json')) if pilot.exists() else []:
        rows.append(json.loads(file.read_text()))
    valid=[x for x in rows if x.get('metric_eligible')]
    if not valid: return {'episodes_completed':0,'episodes_attempted':len(rows),'results':rows}
    walls=[x['wall_seconds'] for x in valid]
    input_tokens=sum(x.get('api',{}).get('input_tokens',0) for x in rows)
    requests=sum(x.get('api',{}).get('http_requests',0) for x in rows)
    return {'episodes_completed':len(valid),'episodes_attempted':len(rows),'successes':sum(x['success'] for x in valid),
            'mean_complete_episode_wall_seconds':sum(walls)/len(walls),'min_complete_episode_wall_seconds':min(walls),'max_complete_episode_wall_seconds':max(walls),
            'total_http_requests':requests,'total_input_tokens':input_tokens,'estimated_total_cost_usd':input_tokens*.042/1e6,
            'unpriced_requests':sum(x.get('api',{}).get('unpriced_requests',0) for x in rows),
            'mean_estimated_episode_cost_usd':sum(x.get('api',{}).get('estimated_cost_usd',0) for x in valid)/len(valid),
            'not_formal_metrics':True,'sample_size_warning':'Three samples cover only sampled families and cannot establish full 4000-episode runtime/cost.',
            'results':rows}


def pilot(root):
    protocol=json.loads((root/'FROZEN_PROTOCOL.json').read_text())
    if protocol.get('cloud_resume_authorized') is False:
        if not (root/'USER_CLOUD_RESUME_AUTHORIZED.json').exists():
            raise InterfaceFault('Cloud pilot remains stopped until user explicitly authorizes recovery after the saved fault')
    validation=json.loads((root/'INTERFACE_VALIDATED.json').read_text())
    if validation.get('status')!='PASS' or validation['source_manifest_sha256']!=digest(root/'source_manifest.json'):
        raise InterfaceFault('No matching complete offline validation')
    prereg=json.loads((root/'PILOT_PREREGISTERED.json').read_text())
    if len(prereg['cases'])!=3 or prereg['attempt_limit']!=3: raise InterfaceFault('Three-episode scope violated')
    if (root/'PILOT_ATTEMPTS.jsonl').exists(): raise InterfaceFault('Pilot already attempted; no automatic rerun or extra episodes')
    (root/'pilot').mkdir(exist_ok=False)
    before=digest(root/'source_manifest.json')
    for i,case in enumerate(prereg['cases']):
        b1_health(root)
        folder=root/'pilot'/('case_%02d'%(i+1))
        row={'attempt':i+1,'case':case,'output':str(folder),'source_manifest_sha256':before,'started_utc':datetime.now(timezone.utc).isoformat()}
        with (root/'PILOT_ATTEMPTS.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n'); f.flush(); os.fsync(f.fileno())
        # This generous infrastructure watchdog is separate from the fixed
        # environment action budget and never generates a policy failure.
        deadline=TASK_CAPS[case['family']]*110+180
        result=run_case(root,folder,case['task_index'],case['init_index'],deadline=deadline)
        if result['status']!='VALID_EPISODE' or not result.get('metric_eligible'):
            atomic_json(root/'STOPPED_FOR_INFRASTRUCTURE.json',{'case':case,'artifact':str(folder),'result':result,'stopped_utc':datetime.now(timezone.utc).isoformat()})
            atomic_json(root/'PILOT_SUMMARY.json',summarize(root))
            raise InterfaceFault('Cloud pilot fault; queue stopped without replacement')
        if digest(root/'source_manifest.json')!=before: raise InterfaceFault('Manifest changed during pilot')
        atomic_json(root/'PILOT_SUMMARY.json',summarize(root))
    value=summarize(root)
    value.update(status='THREE_COMPLETE_EPISODES_DONE_FORMAL_NOT_STARTED',completed_utc=datetime.now(timezone.utc).isoformat(),baseline1=b1_health(root))
    atomic_json(root/'PILOT_COMPLETE.json',value)
    atomic_json(root/'PILOT_SUMMARY.json',value)
    return {k:v for k,v in value.items() if k!='results'}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--mode',choices=('offline','pilot','summary'),required=True)
    p.add_argument('--reuse-bindings-from')
    args=p.parse_args(); root=Path(args.root).resolve()
    try:
        value=offline(root,args.reuse_bindings_from) if args.mode=='offline' else pilot(root) if args.mode=='pilot' else summarize(root)
        print(json.dumps(value,indent=2,allow_nan=False),flush=True); return 0
    except Exception as exc:
        import traceback; traceback.print_exc()
        value={'status':'STOPPED','stage':args.mode,'error_type':type(exc).__name__,'error':str(exc),'when_utc':datetime.now(timezone.utc).isoformat()}
        atomic_json(root/('QUEUE_FAULT_%s.json'%args.mode),value)
        print(json.dumps(value,indent=2),flush=True); return 1


if __name__=='__main__': raise SystemExit(main())

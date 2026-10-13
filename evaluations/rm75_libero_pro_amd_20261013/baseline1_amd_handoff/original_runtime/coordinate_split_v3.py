"""Fresh 4000-episode two-axis evaluation after declared full-episode checks."""
import os
os.environ.update({n:'1' for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MAX_JOBS','LP_NUM_THREADS')})
os.environ.update(MUJOCO_GL='egl',TOKENIZERS_PARALLELISM='false')
from datetime import datetime,timezone
import fcntl,json,math,signal,subprocess,sys,time,traceback
from pathlib import Path
from baseline1_v3_integrity import verify_sources,verify_model,verify_task,verify_official_code
from baseline1_split_schedule import PHASES,require_complete

root=Path(sys.argv[1]).resolve();proc=None
lock=(root/'coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def state(status,**details):
    value={'status':status,'root':str(root),'updated_utc':datetime.now(timezone.utc).isoformat(),
           'physics_protocol_version':3,'execution_revision':6,'planned_episodes':4000,
           'integrator':'implicitfast','phase_order':['phase1_position_task'],**details}
    tmp=root/'run_status.json.tmp';tmp.write_text(json.dumps(value,indent=2));tmp.replace(root/'run_status.json')
    print('V6_STATE',json.dumps(value),flush=True)

def finite(x):
    if isinstance(x,float):return math.isfinite(x)
    if isinstance(x,dict):return all(finite(v) for v in x.values())
    if isinstance(x,list):return all(finite(v) for v in x)
    return True

try:
    verify_sources(root);verify_official_code(root);verify_model(root)
    tasks=json.loads((root/'tasks.json').read_text());assert len(tasks)==80 and len(PHASES)==1
    for task in tasks:verify_task(task)
    assert json.loads((root/'cache_service_proof.json').read_text())['status']=='PASS'
    plan=json.loads((root/'v6_validation_plan.json').read_text());folder=root/'runtime_validation';folder.mkdir(exist_ok=True)
    records=[]
    for case in plan['cases']:
        tid=case['task_index'];output=folder/f'task_{tid:03d}';logfile=folder/(output.name+'.log')
        state('VALIDATING_CORRECTED_EXECUTION',case=case,active_phase=None,not_formal_metrics=True)
        assert not output.exists(),'Do not reuse a partial or old validation'
        command=[sys.executable,'-u',str(root/'rm75_pro_worker.py'),'--root',str(root),
                 '--task-index',str(tid),'--init-index','0','--output',str(output)]
        if case.get('video'):command.append('--video')
        began=time.monotonic()
        with logfile.open('w') as log:
            proc=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:code=proc.wait(timeout=600)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                raise RuntimeError(f'Validation task {tid} exceeded 600s; saved and stopped, no formal queue launched')
        wall=time.monotonic()-began;proc=None
        result=json.loads((output/'result.json').read_text())
        requests=[json.loads(s) for s in (output/'model_requests.jsonl').read_text().splitlines()]
        assert code==0 and result.get('failure_category') not in ('simulation_nan','infrastructure_error')
        assert not any(result.get('mujoco_warnings',{}).values()) and finite(result)
        assert result['worker_threads']==1 and all('answers' in r and finite(r) for r in requests)
        assert result['metadata']['integrator_id']==3 and result['metadata']['physics_timestep_seconds']==.002
        if tid in (10,50):
            assert not (result['decisions']==100 and result['physics_steps']==250),'No-op loop remains'
        rec={'task_index':tid,'init_index':0,'record_video':bool(case.get('video')),
             'wall_seconds':wall,'output':str(output),'result':result,'not_formal_metrics':True,
             'logical_requests':len(requests),'http_requests':sum(not r['cache_hit'] for r in requests)}
        records.append(rec)
        (folder/'progress.json').write_text(json.dumps({'status':'VALIDATING','cases':records},indent=2))
        print('VALIDATION_CASE_PASS',json.dumps(rec),flush=True)
        verify_sources(root);verify_model(root)
    proof={'status':'PASS','not_formal_metrics':True,'cases':records,'case_count':len(records)}
    (folder/'COMPLETE.json').write_text(json.dumps(proof,indent=2))
    state('RUNNING_PHASE_1',active_phase=PHASES[0]['id'],active_dimensions=['position','task'],validation='PASS')
    subprocess.run([sys.executable,'-u',str(root/'rm75_pro_queue.py'),'--root',str(root),
                    '--stage','evaluation','--episodes','50','--phase',PHASES[0]['id']],cwd=root,check=True)
    complete=require_complete(root,PHASES[0]);verify_sources(root);verify_model(root)
    (root/'COMPLETE_TWO_PERTURBATIONS.json').write_text(json.dumps(complete,indent=2))
    (root/'COMPLETE').write_text(datetime.now(timezone.utc).isoformat())
    state('COMPLETE',active_phase=None,completed=4000,success=complete['success'])
except BaseException as exc:
    if proc is not None and proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    traceback.print_exc();alerts=root/'alerts';alerts.mkdir(exist_ok=True)
    value={'utc':datetime.now(timezone.utc).isoformat(),'category':'infrastructure_error','error':str(exc),
           'metric_eligible':False,'traceback':traceback.format_exc()}
    path=alerts/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_coordinator.json')
    path.write_text(json.dumps(value,indent=2))
    state('PAUSED_FOR_INFRASTRUCTURE_DIAGNOSIS',active_phase=None,error=str(exc),alert=str(path))
    raise

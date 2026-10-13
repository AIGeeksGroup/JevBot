"""Frozen v3 physics, split scheduling, and first-fault metric gates."""
import os
os.environ.update({name:'1' for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                   'NUMEXPR_NUM_THREADS','MAX_JOBS','LP_NUM_THREADS')})
os.environ.update(MUJOCO_GL='egl',TOKENIZERS_PARALLELISM='false')
import argparse
from datetime import datetime,timezone
import fcntl,hashlib,json,signal,subprocess,sys,time,traceback
from pathlib import Path
from baseline1_v3_integrity import verify_sources,verify_task,verify_model,verify_official_code
from baseline1_split_schedule import PHASES,phase_folder,require_complete,time_estimate,task_order,record_video_for,timing_reference_rows

parser=argparse.ArgumentParser()
parser.add_argument('--root',required=True)
parser.add_argument('--stage',choices=['evaluation'],required=True)
parser.add_argument('--episodes',type=int,choices=[50],default=50)
parser.add_argument('--phase',choices=[p['id'] for p in PHASES],required=True)
args=parser.parse_args();root=Path(args.root).resolve()
phase=next(p for p in PHASES if p['id']==args.phase)
tasks=json.loads((root/'tasks.json').read_text())
stage=phase_folder(root,phase);stage.mkdir(parents=True,exist_ok=True)
lock=(stage/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
history=stage/'episodes.jsonl';rows={};proc=None;current=None

def stamp():return datetime.now(timezone.utc).isoformat()

def summary(status,current_value=None):
    grouped={}
    for row in rows.values():
        slot=grouped.setdefault(row['suite'],{'completed':0,'success':0,'failures':{}})
        slot['completed']+=1;slot['success']+=bool(row['success'])
        if not row['success']:
            reason=row.get('failure_category') or 'other'
            slot['failures'][reason]=slot['failures'].get(reason,0)+1
    value={'stage':'evaluation','phase':phase['id'],'dimensions':phase['dimensions'],
           'status':status,'planned':phase['planned'],'completed':len(rows),
           'success':sum(bool(r['success']) for r in rows.values()),'current':current_value,
           'suites':grouped,'updated_utc':stamp(),'official_success_predicates':True,
           'time_estimate':time_estimate(phase,list(rows.values()),timing_reference_rows(root,phase))}
    tmp=stage/'summary.json.tmp';tmp.write_text(json.dumps(value,indent=2));tmp.replace(stage/'summary.json')
    return value

def durable_append(path,value):
    with path.open('a') as file:
        file.write(json.dumps(value)+'\n');file.flush();os.fsync(file.fileno())

def alert(value):
    folder=root/'alerts';folder.mkdir(exist_ok=True)
    value.update(utc=stamp(),phase=phase['id'],metric_eligible=False)
    path=folder/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_queue.json')
    path.write_text(json.dumps(value,indent=2));return path

try:
    if (stage/'invalid_episodes.jsonl').exists() and (stage/'invalid_episodes.jsonl').read_text().strip():
        raise RuntimeError('Unresolved infrastructure failure: automatic restart refused')
    if history.exists():
        for line in history.read_text().splitlines():
            row=json.loads(line);key=(row['task_index'],row['init_index'])
            if key in rows or key[0] not in phase['indices'] or key[1] not in range(50) or row.get('metric_eligible') is not True:
                raise RuntimeError('Invalid, duplicate, or wrong-phase history')
            rows[key]=row
    print('QUEUE_START '+json.dumps(summary('RUNNING')),flush=True)
    for init_index in range(50):
        for task_index in task_order(phase):
            if (task_index,init_index) in rows:continue
            task=tasks[task_index]
            current={'task_index':task_index,'task':task['suite']+'/'+task['name'],'init_index':init_index}
            verify_sources(root);verify_task(task);verify_model(root);verify_official_code(root)
            summary('RUNNING',current)
            base=stage/f'{task_index:02d}_{task["suite"]}';base.mkdir(exist_ok=True)
            attempt=1
            while (base/f'init_{init_index:02d}_attempt_{attempt}').exists():attempt+=1
            output=base/f'init_{init_index:02d}_attempt_{attempt}'
            logfile=base/(output.name+'.log')
            command=[sys.executable,'-u',str(root/'rm75_pro_worker.py'),'--root',str(root),
                     '--task-index',str(task_index),'--init-index',str(init_index),'--output',str(output)]
            record_video=record_video_for(task_index,init_index)
            if record_video:command+=['--video']
            current.update(output=str(output),log=str(logfile))
            print('EP_START '+json.dumps(current),flush=True)
            started=time.monotonic();gpu=[];timed_out=False
            with logfile.open('w') as log:
                proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=base,start_new_session=True)
                current['worker_pid']=proc.pid
                (base/'current.pid').write_text(str(proc.pid));summary('RUNNING',current)
                while proc.poll() is None:
                    if time.monotonic()-started>600:
                        timed_out=True;os.killpg(proc.pid,signal.SIGTERM)
                        try:proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL)
                        break
                    try:
                        sample=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu',
                                                       '--format=csv,noheader,nounits'],text=True,timeout=10)
                        memory,use=[int(s.strip()) for s in sample.strip().split(',')]
                        gpu.append({'utc':stamp(),'total_gpu_used_mib':memory,'utilization_percent':use})
                    except Exception as exc:print(f'GPU_SAMPLE_ERROR {exc}',flush=True)
                    time.sleep(2)
                proc.wait()
            result_file=output/'result.json'
            result=json.loads(result_file.read_text()) if result_file.exists() else {
                'success':False,'failure_category':'infrastructure_error','decisions':0,
                'error':'Worker produced no final result; cannot credit a model failure before diagnosis'}
            category=result.get('failure_category')
            if any(result.get('mujoco_warnings',{}).values()):category='simulation_nan'
            elif category not in ('simulation_nan','infrastructure_error') and (proc.returncode!=0 or timed_out):
                category='infrastructure_error'
                result['error']='Worker deadline or abnormal exit; preserved for interface/backend diagnosis'
            elif category not in ('simulation_nan','infrastructure_error'):
                metadata=result.get('metadata',{})
                if result.get('worker_threads')!=1 or metadata.get('integrator_id')!=3 or metadata.get('physics_timestep_seconds')!=.002:
                    category='infrastructure_error';result['error']='Runtime protocol or thread count differs from validated v3'
            if output.exists():
                (output/'gpu.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in gpu))
            row={'task_index':task_index,'suite':task['suite'],'task':task['name'],'init_index':init_index,
                 'attempt':attempt,'exit_code':proc.returncode,'success':bool(result['success']),
                 'failure_category':category,'decisions':result.get('decisions'),
                 'physics_steps':result.get('physics_steps'),'final_sim_time_s':result.get('final_sim_time_s'),
                 'wall_seconds':time.monotonic()-started,
                 'gpu_peak_total_used_mib':max((s['total_gpu_used_mib'] for s in gpu),default=None),
                 'output':str(output),'log':str(logfile),'error':result.get('error'),'utc':stamp(),
                 'mujoco_warnings':result.get('mujoco_warnings'),
                 'record_video':record_video,'timing':result.get('timing'),'query_cache':result.get('query_cache'),
                 'metric_eligible':category not in ('simulation_nan','infrastructure_error')}
            if not row['metric_eligible']:
                row['success']=False;row['deadline_triggered']=timed_out
                durable_append(stage/'invalid_episodes.jsonl',row)
                alert({'category':category,'invalid_episode':row,'raw_result':result,
                       'result_sha256':hashlib.sha256(result_file.read_bytes()).hexdigest() if result_file.exists() else None})
                raise RuntimeError('Numerical/interface episode invalid: saved, excluded, and stopped')
            durable_append(history,row);rows[(task_index,init_index)]=row
            summary('RUNNING');print('EP_END '+json.dumps(row),flush=True)
            proc=None
    state=summary('COMPLETE')
    (stage/'COMPLETE.json').write_text(json.dumps(state,indent=2))
    require_complete(root,phase)
    print('QUEUE_COMPLETE '+json.dumps(state),flush=True)
except BaseException as exc:
    # A supervisor interruption stops only this queue's worker and retains its partial files.
    if proc is not None and proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    controlled_stop=isinstance(exc,KeyboardInterrupt) and (root/'USER_REQUESTED_STOP.json').exists()
    if controlled_stop:
        summary('PAUSED_BY_USER',{'current':current})
    else:
        path=alert({'category':'infrastructure_error','error':f'{type(exc).__name__}: {exc}',
                    'current':current,'traceback':traceback.format_exc()})
        summary('PAUSED_FOR_INFRASTRUCTURE_DIAGNOSIS',{'current':current,'alert':str(path)})
    raise

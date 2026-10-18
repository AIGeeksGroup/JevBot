"""Small migration helpers; no model, environment, or paid work on import."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

THREAD_VARS = ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MAX_JOBS','LP_NUM_THREADS','NUMBA_NUM_THREADS','RAYON_NUM_THREADS','TORCHINDUCTOR_COMPILE_THREADS')
def limit_threads():
    for name in THREAD_VARS: os.environ[name] = '1'
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
    sys.dont_write_bytecode = True

def sha(path):
    with Path(path).open('rb') as file: return hashlib.file_digest(file, 'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.flush(); os.fsync(file.fileno())
    tmp.replace(path)

def freeze(root, baseline):
    root = Path(root)
    names = [p for p in root.rglob('*') if p.is_file() and
             (p.parent == root or p.is_relative_to(root/'source') or p.is_relative_to(root/'input') or p.is_relative_to(root/'libero_config'))]
    dynamic = {'source_hashes.json','source_manifest.json','run_status.json','cache_service_proof.json','active_worker.json',
               'INTERFACE_VALIDATED.json','PILOT_COMPLETE.json','PILOT_SUMMARY.json','INDEPENDENT_AUDIT_PASS.json',
               'SERVO_TARGET_AUDIT_PASS.json','BUDGET_LIMIT.json','USER_CLOUD_RESUME_AUTHORIZED.json'}
    names = [p for p in names if p.suffix in ('.py','.json','.xml','.npz','.yaml') and p.name not in dynamic]
    hashes = {str(p.relative_to(root)):sha(p) for p in sorted(names)}
    write(root/('source_hashes.json' if baseline == 1 else 'source_manifest.json'),
          hashes if baseline == 1 else {'hashes':hashes,'frozen_before_pilot':True})

def identity(pid):
    try:
        fields = (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
        return {'pid':pid,'start_ticks':fields[19]}
    except FileNotFoundError: return None

def stop_owned(process, expected, *, soft_signal=signal.SIGTERM):
    if process.poll() is not None: return
    if identity(process.pid) != expected or os.getpgid(process.pid) != process.pid:
        raise RuntimeError('Refusing to signal a process whose identity/group changed')
    os.killpg(process.pid,soft_signal)
    try: process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        if identity(process.pid) != expected: raise RuntimeError('Process identity changed during stop')
        os.killpg(process.pid,signal.SIGKILL); process.wait()

def run_worker(root, output, command, deadline, on_poll=None, poll_seconds=15):
    root = Path(root); output = Path(output)
    if output.exists(): raise RuntimeError('Never overwrite an earlier episode: '+str(output))
    output.parent.mkdir(parents=True,exist_ok=True)
    began = time.monotonic(); code = None
    with output.with_suffix('.log').open('x') as log:
        process = subprocess.Popen(command,cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        expected = identity(process.pid)
        if expected is None: raise RuntimeError('Worker identity unavailable; inspect before continuation')
        write(root/'active_worker.json',dict(expected,output=str(output),argv=command,deadline_seconds=deadline))
        try:
            while code is None:
                left=deadline-(time.monotonic()-began)
                if left<=0: stop_owned(process,expected); code=124; break
                try: code=process.wait(timeout=min(poll_seconds,left))
                except subprocess.TimeoutExpired:
                    if on_poll is not None:on_poll()
        except BaseException:
            stop_owned(process,expected); raise
        finally:
            write(root/'active_worker.json',{'state':'NONE','last_worker_exit':process.poll(),'last_output':str(output)})
    present=(output/'result.json').exists()
    result = read(output/'result.json') if present else {}
    result['queue_observed_wall_seconds'] = time.monotonic()-began
    if code or not present:
        result.update(status='INFRASTRUCTURE_FAULT',metric_eligible=False,error='Missing result, abnormal exit, or watchdog',worker_exit=code)
    return result


def append(path, row):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as file: file.write(json.dumps(row,allow_nan=False)+'\n'); file.flush(); os.fsync(file.fileno())

def completed_cost(rows):
    return sum(row.get('api',{}).get('estimated_cost_usd',0) for row in rows)

def require_budget(remaining, estimate, *, allow_estimate_override=False):
    if remaining <= 0: raise RuntimeError('No explicit remaining budget')
    if estimate > remaining and not allow_estimate_override:
        raise RuntimeError('Pilot-based estimate exceeds the explicit budget; stop for owner decision')


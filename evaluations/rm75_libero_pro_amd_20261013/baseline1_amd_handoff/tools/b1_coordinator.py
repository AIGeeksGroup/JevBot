"""Run only after a separate AMD acceptance gate; no implicit validation launch."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MAX_JOBS','LP_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[name]='1'
os.environ.update(PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
from datetime import datetime,timezone
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
root=Path(sys.argv[1]).resolve()
package=Path(json.loads((root/'MIGRATION_PROVENANCE.json').read_text())['package'])
sys.path.insert(0,str(package/'tools'))
from handoff_common import read,write,sha,identity,stop_owned
from b1_runtime_contract import configure_cpu_renderer,require_acceptance,validate_clock
configure_cpu_renderer()
clock=validate_clock(read(root/'CONTROL_PROTOCOL.json'))
from evaluation_report import generate
from baseline1_v3_integrity import verify_sources,verify_model,verify_official_code
from baseline1_split_schedule import PHASES,require_complete
lock=(root/'coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
process=None;expected=None;lifecycle="STOPPED";failure=None
def state(status,**detail):
    write(root/'run_status.json',{'status':status,'root':str(root),'updated_utc':datetime.now(timezone.utc).isoformat(),
          'planned_episodes':4000,'execution_revision':8 if clock['new_protocol'] else 6,
          'platform_revision':'AMD_PLACE_REPAIR_V8_20261018','control_clock':clock['mode'],'integrator':'implicitfast',
          'active_phase':PHASES[0]['id'] if status=='RUNNING_PHASE_1' else None,**detail})
def interrupt(signum,frame):raise KeyboardInterrupt('Owner stopped the handoff coordinator')
signal.signal(signal.SIGTERM,interrupt)
try:
    accepted=read(root/'AMD_ACCEPTANCE_PASS.json')
    assert accepted['status']=='PASS' and accepted['source_hashes_sha256']==sha(root/'source_hashes.json')
    require_acceptance(root,require_final=True)
    verify_sources(root);verify_official_code(root);verify_model(root)
    state('RUNNING_PHASE_1',validation='PASS',active_dimensions=['position','task'])
    process=subprocess.Popen([sys.executable,str(root/'rm75_pro_queue.py'),'--root',str(root),
        '--stage','evaluation','--episodes','50','--phase',PHASES[0]['id']],cwd=root,start_new_session=True)
    expected=identity(process.pid)
    while process.poll() is None:
        verify_sources(root)
        generate(root,1,lifecycle='RUNNING')
        try:process.wait(timeout=30)
        except subprocess.TimeoutExpired:pass
    if process.returncode!=0:raise RuntimeError('Owned queue exited with a fault; retain its alert/partial files')
    proof=require_complete(root,PHASES[0]);verify_sources(root);verify_model(root)
    write(root/'COMPLETE_TWO_PERTURBATIONS.json',proof)
    (root/'COMPLETE').write_text(datetime.now(timezone.utc).isoformat())
    state('COMPLETE',completed=4000,success=proof['success'])
    lifecycle='COMPLETE'
except BaseException as exc:
    failure=type(exc).__name__+": "+str(exc)
    if process is not None:stop_owned(process,expected,soft_signal=signal.SIGINT)
    state('STOPPED_DO_NOT_AUTOMATICALLY_RESTART',error=type(exc).__name__+': '+str(exc))
    raise

finally:
    try:generate(root,1,lifecycle=lifecycle,error=failure)
    except Exception as report_error:
        write(root/'REPORT_GENERATION_FAULT.json',{'error':str(report_error),'original_error':failure,'metric_failure':False})

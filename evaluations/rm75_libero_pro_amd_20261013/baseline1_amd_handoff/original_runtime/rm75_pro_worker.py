import argparse
import json
from pathlib import Path
import time
import traceback

parser=argparse.ArgumentParser()
parser.add_argument('--root',required=True)
parser.add_argument('--task-index',type=int,required=True)
parser.add_argument('--init-index',type=int,default=0)
parser.add_argument('--output',required=True)
parser.add_argument('--bind-only',action='store_true')
parser.add_argument('--video',action='store_true')
parser.add_argument('--max-decisions',type=int,default=100)
args=parser.parse_args()
root=Path(args.root); output=Path(args.output)
started=time.monotonic()
try:
    import rm75_pro_interface as interface
    from baseline1_v3_integrity import instrument_interface, verify_sources, verify_task, own_thread_count
    verify_sources(root)
    instrument_interface(interface)
    run_episode=interface.run_episode
    task=json.loads((root/'tasks.json').read_text())[args.task_index]
    verify_task(task)
    result=run_episode(root,task,args.init_index,output,max_decisions=args.max_decisions,record_video=args.video,bind_only=args.bind_only)
    result["worker_threads"]=own_thread_count()
except BaseException as exc:
    traceback.print_exc()
    output.mkdir(parents=True,exist_ok=True)
    result={'success':False,'binding_pass':False,'failure_category':'infrastructure_error',
            'error':f'{type(exc).__name__}: {exc}','decisions':0,'wall_seconds':time.monotonic()-started}
(output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('WORKER_RESULT '+json.dumps(result,ensure_ascii=False),flush=True)
raise SystemExit(1 if result.get('failure_category')=='infrastructure_error' else 0)

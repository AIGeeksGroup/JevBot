"""All80 real scenes and50-init files; no policy calls and no scored episodes."""
import os
from common import limit_threads,read,write,verify_runtime
limit_threads();os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='')
import argparse,datetime,traceback
from pathlib import Path
import numpy as np
from worker import run
SUPPORTED={'on':'transport','in':'transport','open':'open','close':'close','turnon':'activate','turnoff':'deactivate'}
def main(root):
    manifest=verify_runtime(root);out=root/'interface_all80';out.mkdir(exist_ok=False);records=[];types=set()
    try:
        for task_index,task in enumerate(read(root/'tasks.json')):
            data=np.load(task['init_npy'],allow_pickle=False)
            assert len(data)==50 and np.isfinite(data).all() and len({x.tobytes() for x in data})==50
            folder=out/f'task_{task_index:02d}';r=run(root,task_index,0,folder,interface_only=True)
            assert r['status']=='INTERFACE_PASS' and not any(r['mujoco_warnings'].values()),r
            goals=read(folder/'binding.json')['goals']
            for g in goals:
                assert g[0].lower() in SUPPORTED,g;types.add(g[0].lower())
            assert all(0<=v<384 for k,xy in r['initial_projection'].items() if k.endswith('_pixel') for v in xy),'Neutral robot marker outside fixed view'
            records.append(dict(task_index=task_index,init_index=0,family=r['family'],goal_predicates_evaluator_only=[g[0] for g in goals],status='PASS'))
            write(root/'INTERFACE_PROGRESS.json',dict(completed=len(records),planned=80,model_calls=0,scored_episodes=0,latest=records[-1]))
        write(root/'INTERFACES_ALL80_PASS.json',dict(status='PASS',conditions=80,unique_inits_validated=4000,real_scene_checks=records,
            supported_predicates=sorted(types),goal_to_capability_check_is_evaluator_only=True,goals_not_passed_to_policy=True,model_calls=0,scored_episodes=0,source_manifest_sha256=manifest))
    except BaseException as e:
        write(root/'INTERFACE_FAULT.json',dict(status='FAULT',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),completed=len(records)));raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();main(Path(a.root).resolve())

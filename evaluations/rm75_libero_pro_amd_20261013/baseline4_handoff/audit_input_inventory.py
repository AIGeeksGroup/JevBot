"""Validate all 80 frozen conditions and 50 distinct official inits per condition."""
import argparse,hashlib,json,sys
from pathlib import Path
from common import read,write,limit_threads,sha
limit_threads()
def main():
    p=argparse.ArgumentParser();p.add_argument('--runtime',required=True);a=p.parse_args();root=Path(a.runtime).resolve();sys.path.insert(0,str(root))
    import numpy as np
    from protocol import validate_task
    tasks=read(root/'tasks.json');assert len(tasks)==80;rows=[]
    for t,task in enumerate(tasks):
        validate_task(task,t,0);validate_task(task,t,49)
        states=np.load(task['init_npy'],allow_pickle=False,mmap_mode='r')
        assert states.ndim==2 and states.shape[0]>=50 and np.isfinite(states[:50]).all()
        unique={hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in states[:50]};assert len(unique)==50
        rows.append({'task_index':t,'initial_states':50,'unique_initial_states':50,'dimension':'position' if t<40 else 'task','family':task['family'],'bddl_sha256':sha(task['bddl']),'init_npy_sha256':sha(task['init_npy'])})
    v={'status':'PASS','conditions':80,'unique_task_init_pairs':4000,'full_scene_binding_completed':False,'gpu_inference_tested':False,'rows':rows}
    write(root/'INPUT_INVENTORY_PASS.json',v);print(json.dumps({k:v for k,v in v.items() if k!='rows'}))
if __name__=='__main__':main()

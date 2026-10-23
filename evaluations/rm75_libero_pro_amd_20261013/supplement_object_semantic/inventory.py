"""Check actual supplemental inputs without loading models or stepping physics."""
import argparse,json
from pathlib import Path
from sup_common import *

def check(root):
    import numpy as np
    root=Path(root).resolve();p=read(root/'SUPPLEMENT_PROVENANCE.json');source=verify_frozen(root,p['baseline']);tasks=read(root/'tasks.json');rows=[]
    if len(tasks)!=80:raise ValueError('80 supplemental conditions required')
    for t,task in enumerate(tasks):
        dimension='object' if t<40 else 'semantic'
        if task['dimension']!=dimension or task['family']!=FAMILIES[(t%40)//10] or task['perturbation']!=('object' if t<40 else 'lan'):raise ValueError('Wrong real supplemental condition')
        for key in ('bddl','init_original','init_npy'):
            if sha(task[key])!=task[key+'_sha256']:raise ValueError('Official input digest changed')
        states=np.load(task['init_npy'],allow_pickle=False,mmap_mode='r')
        if states.ndim!=2 or len(states)!=50 or not np.isfinite(states).all() or len(np.unique(states,axis=0))!=50:raise ValueError('50 finite distinct official states required')
        rows.append(dict(task_index=t,dimension=dimension,family=task['family'],initial_states=50,unique_initial_states=50,bddl_sha256=task['bddl_sha256'],init_npy_sha256=task['init_npy_sha256']))
    value=dict(status='PASS',conditions=80,unique_task_init_pairs=4000,source_manifest_sha256=source,rows=rows,full_scene_binding_completed=False,gpu_inference_tested=False,model_requests=0)
    write(root/'INPUT_INVENTORY_PASS.json',value)
    return {k:v for k,v in value.items() if k!='rows'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();print(json.dumps(check(Path(a.root)),indent=2))

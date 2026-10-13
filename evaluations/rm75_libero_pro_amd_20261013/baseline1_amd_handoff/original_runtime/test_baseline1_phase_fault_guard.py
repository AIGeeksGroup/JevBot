"""Exercise the actual queue against synthetic worker faults, with no GPU model calls."""
import json,shutil,subprocess,sys,tempfile
from pathlib import Path

workspace=Path(sys.argv[1]).resolve()
worker=r'''import argparse,json,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root');p.add_argument('--task-index',type=int)
p.add_argument('--init-index',type=int);p.add_argument('--output');p.add_argument('--video',action='store_true')
a=p.parse_args();root=Path(a.root);out=Path(a.output);out.mkdir(parents=True)
case=json.loads((root/'case.json').read_text())
with (root/'started.jsonl').open('a') as f:f.write(json.dumps({'task_index':a.task_index})+'\n')
category=case['category'] if not (case['valid_first'] and a.task_index==0) else 'decision_limit'
if category=='missing_result':raise SystemExit(2)
result={'success':False,'failure_category':category,'decisions':1,'worker_threads':1,
        'metadata':{'integrator_id':3,'physics_timestep_seconds':.002},
        'mujoco_warnings':{'mjWARN_BADQACC':int(category=='warning_only')}}
if category=='warning_only':result['failure_category']='decision_limit'
if category=='infrastructure_error':result['error']='Synthetic HTTP 500 for guard test'
(out/'result.json').write_text(json.dumps(result))
raise SystemExit(int(category=='infrastructure_error'))
'''

with tempfile.TemporaryDirectory(prefix='split_fault_test_',dir=workspace) as temporary:
    parent=Path(temporary).resolve();assert parent.is_relative_to(workspace)
    cases=[('simulation_nan',0),('infrastructure_error',0),('warning_only',0),
           ('missing_result',0),('simulation_nan',1)]
    for index,(category,valid_first) in enumerate(cases):
        root=parent/str(index);root.mkdir()
        shutil.copy2(workspace/'rm75_pro_queue.py',root/'rm75_pro_queue.py')
        shutil.copy2(workspace/'baseline1_split_schedule.py',root/'baseline1_split_schedule.py')
        (root/'baseline1_v3_integrity.py').write_text('def verify_sources(root):return True\ndef verify_task(task):return True\ndef verify_model(root):return True\ndef verify_official_code(root):return True\n')
        (root/'rm75_pro_worker.py').write_text(worker)
        (root/'case.json').write_text(json.dumps({'category':category,'valid_first':valid_first}))
        (root/'tasks.json').write_text(json.dumps([{'suite':'guard_test','name':'synthetic'} for _ in range(200)]))
        completed=subprocess.run([sys.executable,str(root/'rm75_pro_queue.py'),'--root',str(root),
                    '--stage','evaluation','--phase','phase1_position_task'],
                    capture_output=True,text=True,timeout=30)
        folder=root/'phases/phase1_position_task'
        assert completed.returncode!=0,(category,completed.stdout,completed.stderr)
        history=folder/'episodes.jsonl'
        rows=[json.loads(line) for line in history.read_text().splitlines()] if history.exists() else []
        invalid=[json.loads(line) for line in (folder/'invalid_episodes.jsonl').read_text().splitlines()]
        assert len(rows)==valid_first and all(row['metric_eligible'] for row in rows)
        assert len(invalid)==1 and invalid[0]['metric_eligible'] is False
        assert len((root/'started.jsonl').read_text().splitlines())==valid_first+1
        assert json.loads((folder/'summary.json').read_text())['status']=='PAUSED_FOR_INFRASTRUCTURE_DIAGNOSIS'
        assert not (folder/'COMPLETE.json').exists() and list((root/'alerts').glob('*.json'))
        print('PASS: '+category+' valid_first='+str(valid_first)+'; saved, excluded, stopped before next worker')

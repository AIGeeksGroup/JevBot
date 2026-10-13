"""Render declared first-success/first-failure samples, using saved states only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from handoff_common import limit_threads,read,write,sha
limit_threads()
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='')
p=argparse.ArgumentParser();p.add_argument('--run-root',required=True);p.add_argument('--overview',action='store_true')
args=p.parse_args();root=Path(args.run_root).resolve()
history=root/'formal/episodes.jsonl'
rows=[json.loads(line) for line in history.read_text(encoding='utf-8').splitlines()]
counts={};selected=[]
for row in rows:
    assert row['status']=='VALID_EPISODE' and row['metric_eligible'] is True
    group=(row['dimension'],row['family'],bool(row['success']))
    if counts.get(group,0)>=3:continue
    counts[group]=counts.get(group,0)+1
    selected.append({'group':list(group),'case':(row['task_index'],row['init_index']),'output':row['output']})
assert len(selected)<=48
write(root/'VIDEO_SELECTION.json',{'rule':'First up to3 valid successes and3 failures in each of8 groups',
    'history_sha256':sha(history),'selected':selected,'overview_timelapse':args.overview,'new_api_calls':0})
for item in selected:
    folder=Path(item['output']);output=folder/('overview.mp4' if args.overview else 'replay_10fps.mp4')
    if output.exists():
        qa=read(output.with_suffix('.mp4.json'));assert qa['status']=='PASS' and qa['gpu_used'] is False
        continue
    command=[sys.executable,str(Path(__file__).parent/'replay_trajectory.py'),'--case',str(folder),'--output',str(output)]
    if args.overview:command.append('--overview')
    subprocess.run(command,check=True)
print(json.dumps({'status':'PASS','videos':len(selected),'new_api_calls':0,'rescoring':False}))

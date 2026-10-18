"""Aggregate audited formal episodes; diagnostic results never enter the table."""
import argparse,csv,datetime,math,statistics,json
from pathlib import Path
from common import read,write,sha,MODEL
FAMILIES=('libero_spatial','libero_object','libero_goal','libero_10')
CAPS=dict(zip(FAMILIES,(220,280,300,520)))
TERMINATIONS={'official_success','premature_finish','environment_action_limit','visual_policy_failure'}
def timing(rows,key='wall_seconds'):
    values=[r[key] for r in rows]
    return dict(n=len(values),mean_seconds=statistics.mean(values) if values else None,min_seconds=min(values) if values else None,max_seconds=max(values) if values else None)
def build(rows):
    seen=set();sources=set()
    for r in rows:
        pair=(r.get('task_index'),r.get('init_index'))
        if any(type(x) is not int for x in pair) or not (0<=pair[0]<80 and 0<=pair[1]<50):raise ValueError('Out-of-scope task/init')
        if pair in seen:raise ValueError('Duplicate pair; do not reroll valid failures')
        if r.get('status')!='VALID_EPISODE' or not r.get('metric_eligible') or r.get('not_formal_metrics',True):raise ValueError('Fault/diagnostic result in formal ledger')
        family=FAMILIES[(pair[0]%40)//10];dimension='position' if pair[0]<40 else 'task'
        if r.get('family')!=family or r.get('dimension')!=dimension or r.get('max_control_steps')!=CAPS[family]:raise ValueError('Wrong task metadata/horizon')
        if type(r.get('success')) is not bool or r.get('termination') not in TERMINATIONS or r['success']!=(r['termination']=='official_success'):raise ValueError('Success/termination mismatch')
        if any(r.get('mujoco_warnings',{}).values()):raise ValueError('Backend warning cannot enter scores')
        n=r.get('control',{}).get('control_steps')
        if type(n) is not int or not 0<=n<=CAPS[family] or (r['termination']=='environment_action_limit' and n!=CAPS[family]):raise ValueError('Wrong real-control count')
        for key in ['wall_seconds','queue_wall_seconds','audit_wall_seconds']:
            if type(r.get(key)) not in (int,float) or not math.isfinite(r[key]) or r[key]<0 or (key!='audit_wall_seconds' and r[key]==0):raise ValueError('Finite complete timing required')
        if r.get('independent_audit',{}).get('status')!='PASS':raise ValueError('Independent audit required')
        source=r.get('source_manifest_sha256');proof=r['independent_audit']
        if not isinstance(source,str) or len(source)!=64 or proof.get('source_manifest_sha256')!=source:raise ValueError('Audit source binding missing')
        sources.add(source);seen.add(pair)
    if len(sources)>1:raise ValueError('Different source versions cannot be pooled')
    groups=[]
    for dimension in ['position','task']:
        for family in FAMILIES:
            selected=[r for r in rows if r['dimension']==dimension and r['family']==family];n=len(selected);s=sum(r['success'] for r in selected)
            groups.append(dict(dimension=dimension,family=family,completed=n,planned=500,successes=s,success_rate=s/n if n else None,mean_complete_wall_seconds=timing(selected)['mean_seconds'],mean_queue_seconds=timing(selected,'queue_wall_seconds')['mean_seconds']))
    complete=seen=={(t,i) for t in range(80) for i in range(50)};n=len(rows);s=sum(r['success'] for r in rows);mean=timing(rows,'queue_wall_seconds')['mean_seconds']
    capped=[r for r in rows if r['control']['control_steps']==r['max_control_steps']]
    return dict(model=MODEL,robot='RM75',method='JEV-27B-VL + visual-question/controller (our adaptation)',table_group='rm75_this_work',complete_verified=complete,completed_valid=n,planned=4000,successes=s,success_rate_subset=s/n if n else None,main_table_success_rate=s/n if complete else None,groups=groups,complete_worker_wall=timing(rows),queue_wall_including_independent_audit=timing(rows,'queue_wall_seconds'),at_cap_wall=timing(capped),early_termination_wall=timing([r for r in rows if r not in capped]),remaining_days_estimate=(4000-n)*mean/86400 if mean is not None else None,total_audit_wall_seconds=sum(r['audit_wall_seconds'] for r in rows),native_http_requests=sum(r['model']['native_http_requests'] for r in rows),logical_requests=sum(r['model']['logical_requests'] for r in rows),input_tokens=sum(r['model']['input_tokens'] for r in rows),external_api_cost_usd=0,estimate_warning='Complete audited episodes only; small/unbalanced samples leave ETA uncertain. No pure-model failure attribution from absence of backend errors.')
def load_ledger(root):
    p=root/'FORMAL_RESULTS.jsonl';return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
def export(root,rows,lifecycle='RUNNING'):
    value=build(rows);value.update(lifecycle=lifecycle,source_manifest_sha256=sha(root/'source_manifest.json'),updated_beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat())
    if (root/'FORMAL_STOPPED_FAULT.json').exists():value.update(complete_verified=False,main_table_success_rate=None,unresolved_infrastructure_fault=True)
    out=root/'reports';out.mkdir(exist_ok=True);write(out/'LIVE_SUMMARY.json',value)
    if lifecycle!='RUNNING':write(out/'FINAL_SUMMARY.json',value)
    with (out/'BY_GROUP.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(value['groups'][0]));writer.writeheader();writer.writerows(value['groups'])
    text=['# baseline3 正式测评汇总','',f"有效完成 {value['completed_valid']}/4000；成功 {value['successes']}；完整性确认 {value['complete_verified']}。",'',f"已完成队列平均（含独立审核）{value['queue_wall_including_independent_audit']['mean_seconds']} 秒，预计剩余 {value['remaining_days_estimate']} 天。",'','只在4000个唯一有效回合全部完成时填写主表成功率；RM75实测与公开Panda参考分组，不跨组排名。','',json.dumps(value,ensure_ascii=False,indent=2)]
    (out/'REPORT_BASELINE3_ZH.md').write_text('\n'.join(text),encoding='utf-8');return value
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();root=Path(a.root).resolve()
    from common import verify_runtime
    from formal import verify_row_artifacts
    verify_runtime(root);rows=load_ledger(root)
    for row in rows:verify_row_artifacts(root,row)
    previous=root/'reports/FINAL_SUMMARY.json';lifecycle=read(previous).get('lifecycle','MANUAL_SUMMARY') if previous.exists() else 'MANUAL_SUMMARY'
    print(json.dumps(export(root,rows,lifecycle),indent=2))

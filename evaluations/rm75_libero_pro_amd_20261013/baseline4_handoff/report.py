"""Complete-episode-only reports and export suitable for the RM75 table group."""
import csv,datetime,json,statistics,math
from collections import Counter,defaultdict
from pathlib import Path
from common import read,write,sha
FAMILIES=('libero_spatial','libero_object','libero_goal','libero_10')
def stats(rows):
    x=[r['wall_seconds'] for r in rows]
    return {'n':len(x),'mean_seconds':statistics.mean(x) if x else None,'min_seconds':min(x) if x else None,'max_seconds':max(x) if x else None}
def build(rows,expected=4000):
    seen=set();valid=[];faults=[]
    for r in rows:
        pair=(r.get('task_index'),r.get('init_index'))
        if type(pair[0]) is not int or type(pair[1]) is not int or not 0<=pair[0]<80 or not 0<=pair[1]<50:raise ValueError('Out-of-scope episode')
        if r.get('status')!='VALID_EPISODE' or not r.get('metric_eligible'):faults.append(r);continue
        if r.get('not_formal_metrics',True):raise ValueError('Diagnostic episodes cannot enter formal results')
        if pair in seen:raise ValueError('Duplicate valid task/init pair')
        if type(r.get('success')) is not bool:raise ValueError('Boolean success required')
        expected_dimension='position' if pair[0]<40 else 'task'
        expected_family=FAMILIES[(pair[0]%40)//10]
        if r.get('dimension')!=expected_dimension or r.get('family')!=expected_family:raise ValueError('Task metadata does not match index')
        if type(r.get('wall_seconds')) not in (int,float) or not math.isfinite(r['wall_seconds']) or r['wall_seconds']<=0:raise ValueError('Finite positive complete episode time required')
        if r.get('termination') not in ('official_success','premature_finish','environment_action_limit'):raise ValueError('Complete terminal episode required')
        if r['success']!=(r['termination']=='official_success'):raise ValueError('Success and terminal reason disagree')
        if any(r.get('mujoco_warnings',{}).values()):raise ValueError('Warning-bearing episode cannot enter scores')
        seen.add(pair);valid.append(r)
    groups=[]
    for dimension in ['position','task']:
        for family in FAMILIES:
            selected=[r for r in valid if r['dimension']==dimension and r['family']==family]
            n=len(selected);s=sum(r['success'] for r in selected)
            groups.append({'dimension':dimension,'family':family,'completed_valid':n,'planned':500,'successes':s,'success_rate':s/n if n else None,**{'mean_complete_wall_seconds':stats(selected)['mean_seconds']}})
    n=len(valid);s=sum(r['success'] for r in valid);wall=stats(valid)
    at_cap=[r for r in valid if r['control']['control_steps']==r['max_control_steps']]
    complete=expected==4000 and seen=={(t,i) for t in range(80) for i in range(50)} and not faults
    result={'model':'matilda-decision-v1','robot':'RM75','table_group':'rm75_this_work','status':'COMPLETE_VERIFIED' if complete else 'PARTIAL_OR_DIAGNOSTIC','complete_verified':complete,'completed_valid':n,'planned':expected,'successes':s,'success_rate_measured_subset':s/n if n else None,'main_table_success_rate':s/n if complete else None,'quarantined_faults':len(faults),'groups':groups,'complete_wall':wall,'at_action_cap_wall':stats(at_cap),'early_termination_wall':stats([r for r in valid if r not in at_cap]),'remaining_days_estimate':(expected-n)*wall['mean_seconds']/86400 if wall['mean_seconds'] is not None else None,'external_api_cost_usd':0.,'estimate_warning':'Complete episodes only. Small/unbalanced samples and missing task families leave ETA uncertain. Model/controller failure is not automatically pure-model causality.'}
    for key in ['logical_requests','question_count','forward_batches','input_tokens','rpc_wall_seconds','model_wall_seconds']:result[key]=sum(r.get('model',{}).get(key,0) for r in valid)
    return result
def export(root,rows,lifecycle='RUNNING'):
    v=build(rows);v.update(lifecycle=lifecycle,source_manifest_sha256=sha(root/'source_manifest.json'),updated_beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat())
    reports=root/'reports';reports.mkdir(exist_ok=True);name='FINAL_SUMMARY' if lifecycle!='RUNNING' else 'LIVE_SUMMARY';write(reports/(name+'.json'),v)
    with (reports/'BY_GROUP.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(v['groups'][0]));w.writeheader();w.writerows(v['groups'])
    text=['# baseline4 正式测评报告','',f"有效完成 {v['completed_valid']}/4000；成功 {v['successes']}；完整性验收 {v['complete_verified']}。",'',f"完整回合平均耗时 {v['complete_wall']['mean_seconds']} 秒；按已完成样本估计剩余 {v['remaining_days_estimate']} 天。",'','部分成绩不得填成完整主表成绩。RM75 实测组与公开 Panda 参考组不跨组排名。',json.dumps(v,ensure_ascii=False,indent=2)]
    (reports/'REPORT_BASELINE4_ZH.md').write_text('\n'.join(text),encoding='utf-8');return v

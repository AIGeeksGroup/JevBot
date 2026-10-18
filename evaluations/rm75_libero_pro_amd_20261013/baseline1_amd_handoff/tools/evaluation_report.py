"""Read-only scoring/timing aggregation; writes reports, never calls a model."""
import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime,timedelta,timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
from handoff_common import limit_threads,read,write
limit_threads()
FAMILIES=('libero_spatial','libero_object','libero_goal','libero_10')

def lines(path,issues):
    if not path.exists():return []
    records=[];raw=path.read_text(encoding='utf-8')
    for i,line in enumerate(raw.splitlines()):
        try:records.append(json.loads(line))
        except json.JSONDecodeError:issues.append({'file':str(path),'line':i+1,'error':'Incomplete or invalid JSONL'})
    return records

def stats(values):
    values=[float(v) for v in values if type(v) in (int,float) and math.isfinite(v) and v>=0]
    return {'n':len(values),'sum_seconds':sum(values),'mean_seconds':statistics.mean(values) if values else None,
        'median_seconds':statistics.median(values) if values else None,'min_seconds':min(values) if values else None,
        'max_seconds':max(values) if values else None}

def count(rows,planned):
    success=sum(row['success'] for row in rows)
    return {'planned':planned,'completed_valid':len(rows),'successes':success,'failures':len(rows)-success,
        'success_rate':success/len(rows) if rows else None,'coverage':len(rows)/planned if planned else None}

def full_wall(row):return row.get('queue_observed_wall_seconds',row.get('wall_seconds'))

def completion_proof(root,folder,marker,baseline,valid,planned):
    if not marker.exists():return False
    proof=read(marker)
    success=sum(r['success'] for r in valid)
    if baseline==1:
        phase=read(folder/'COMPLETE.json') if (folder/'COMPLETE.json').exists() else {}
        return (phase.get('status')=='COMPLETE' and phase.get('completed')==planned and
            proof.get('completed')==planned and proof.get('success')==success and
            proof.get('history_sha256')==hashlib.sha256((folder/'episodes.jsonl').read_bytes()).hexdigest())
    source=root/'source_manifest.json'
    return (source.exists() and proof.get('status')=='COMPLETE' and proof.get('valid_completed')==planned
        and proof.get('successes')==success and proof.get('source_manifest_sha256')==hashlib.sha256(source.read_bytes()).hexdigest())

def generate(root,baseline,mode='formal',lifecycle='RUNNING',error=None):
    root=Path(root).resolve();issues=[]
    folder=root/'phases/phase1_position_task' if baseline==1 else root/('pilot' if mode=='pilot' else 'formal')
    raw=lines(folder/'episodes.jsonl',issues)
    if baseline==2 and mode=='pilot':
        prereg=read(root/'PILOT_PREREGISTERED.json')
        expected={(c['task_index'],c['init_index']) for c in prereg['cases']}
    else:expected={(t,i) for t in range(80) for i in range(50)}
    keys=[];candidates=[]
    for row in raw:
        key=(row.get('task_index'),row.get('init_index'))
        ok=(type(key[0]) is int and type(key[1]) is int and key in expected and row.get('metric_eligible') is True
            and type(row.get('success')) is bool and not any((row.get('mujoco_warnings') or {}).values())
            and (baseline==1 or (row.get('status')=='VALID_EPISODE' and not (row.get('api') or {}).get('unpriced_requests',0))))
        if not ok:issues.append({'case':key,'error':'Invalid scored row/scope/type/warning'});continue
        candidates.append(row);keys.append(key)
    duplicates={key for key,n in Counter(keys).items() if n>1}
    if duplicates:issues.append({'error':'Duplicate keys; ambiguous rows excluded','keys':sorted(duplicates)})
    valid=[row for row in candidates if (row['task_index'],row['init_index']) not in duplicates]
    groups=[];conditions=[]
    for dim in ('position','task'):
        subset=[row for row in valid if ('position' if row['task_index']<40 else 'task')==dim]
        planned=sum(('position' if t<40 else 'task')==dim for t,i in expected)
        groups.append({'dimension':dim,'family':'all',**count(subset,planned)})
        for f,family in enumerate(FAMILIES):
            sample=[row for row in subset if (row['task_index']%40)//10==f]
            n=sum(('position' if t<40 else 'task')==dim and (t%40)//10==f for t,i in expected)
            groups.append({'dimension':dim,'family':family,**count(sample,n)})
    for tid in sorted({t for t,i in expected}):
        sample=[row for row in valid if row['task_index']==tid]
        conditions.append({'task_index':tid,'dimension':'position' if tid<40 else 'task',
            'family':FAMILIES[(tid%40)//10],**count(sample,sum(t==tid for t,i in expected)),
            'mean_complete_wall_seconds':stats([full_wall(row) for row in sample])['mean_seconds']})
    quarantine=lines(folder/'invalid_episodes.jsonl',issues)
    fault=folder/'UNRESOLVED_FAULT.json'
    if fault.exists():quarantine.append(read(fault))
    alerts=list((root/'alerts').glob('*.json')) if baseline==1 else [p for p in (root/'STOPPED_FOR_INFRASTRUCTURE.json',) if p.exists()]
    complete_marker=root/('PILOT_COMPLETE.json' if baseline==2 and mode=='pilot' else 'COMPLETE_TWO_PERTURBATIONS.json')
    actual={(r['task_index'],r['init_index']) for r in valid}
    all_valid=(actual==expected and len(valid)==len(expected) and not issues and not quarantine and not alerts and not error)
    complete=all_valid and completion_proof(root,folder,complete_marker,baseline,valid,len(expected)) and (mode=='pilot' or (root/'COMPLETE').exists())
    wall=stats([full_wall(row) for row in valid])
    limits=[];early=[];capture=[];plain=[]
    for row in valid:
        if baseline==1:at_limit=row.get('decisions')==100
        else:at_limit=row.get('control',{}).get('control_steps')==row.get('max_control_steps')
        (limits if at_limit else early).append(full_wall(row))
        (capture if row.get('record_video') else plain).append(full_wall(row))
    remaining=max(0,len(expected)-len(valid))
    reasons=Counter((row.get('failure_category') or row.get('termination') or 'unspecified') for row in valid if not row['success'])
    query=Counter();api=Counter();timing=Counter()
    for row in valid:
        for key in ('logical_requests','http_requests','cache_hits'):
            query[key]+=(row.get('query_cache') or {}).get(key,0)
        for key in ('http_requests','input_tokens','output_tokens','unpriced_requests','cache_hits','automatic_retries'):
            api[key]+=(row.get('api') or {}).get(key,0)
        for key,value in (row.get('timing') or {}).items():
            if type(value) in (int,float) and math.isfinite(value):timing[key]+=value
    known_cost=sum((row.get('api') or {}).get('estimated_cost_usd',0) for row in valid)
    value={'baseline':baseline,'mode':mode,'updated_beijing':datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'root':str(root),'lifecycle':lifecycle,'complete_verified':complete,'partial_results':not complete,
        'diagnostic_only':mode=='pilot','counts':count(valid,len(expected)),'remaining_episodes':remaining,
        'integrity_issues':issues,'quarantined_attempts':len(quarantine),'unresolved_alerts':len(alerts),
        'failure_reasons':dict(reasons),'groups':groups,'conditions':conditions,'full_complete_wall':wall,
        'at_action_limit_wall':stats(limits),'early_termination_wall':stats(early),
        'trajectory_capture_wall':stats(capture),'no_trajectory_capture_wall':stats(plain),
        'remaining_wall_days_estimate':remaining*wall['mean_seconds']/86400 if wall['mean_seconds'] is not None else None,
        'observed_families':sorted({FAMILIES[(r['task_index']%40)//10] for r in valid}),
        'query_cache_totals':dict(query),'valid_episode_api_totals':dict(api),'valid_episode_estimated_cost_usd':known_cost,
        'timing_totals':dict(timing),'stop_error':str(error) if error else None,
        'estimation_warning':'Only complete episodes in this run; unseen families and small samples leave ETA/cost uncertain.',
        'attribution_warning':'Failure labels describe the evaluated system; they do not prove pure-model causality.'}
    if baseline==1:
        value['control_protocol']=read(root/'CONTROL_PROTOCOL.json') if (root/'CONTROL_PROTOCOL.json').exists() else None
        model=read(root/'model_server_snapshot.json') if (root/'model_server_snapshot.json').exists() else {}
        value['model_device']=model.get('device')
        value['model_runtime_fingerprint']=model.get('runtime_fingerprint')
        value['old_nvidia_scores_merged']=False
    if baseline==2:
        from cost_accounting import budget_status
        try:
            value['budget']=budget_status(root,allow_missing=True)
            b=value['budget'];active=b.get('active_request')
            if b.get('unpriced_requests') or (active and active.get('status')!='RECEIPT_SAVED'):
                if b.get('unpriced_requests') or lifecycle!='RUNNING':
                    issues.append({'error':'Unpriced or interrupted in-flight API request; reconcile before continuation'})
                complete=False;value['complete_verified']=False;value['partial_results']=True
        except Exception as exc:
            value['budget']={'configured':True,'accounting_fault':type(exc).__name__+': '+str(exc),
                'known_spend_usd':None,'remaining_allocation_usd':None,'unpriced_requests':None}
            issues.append({'error':'Cost accounting requires reconciliation','detail':str(exc)})
            complete=False;value['complete_verified']=False;value['partial_results']=True
    reports=root/'reports';reports.mkdir(exist_ok=True)
    name='PILOT_SUMMARY' if mode=='pilot' else ('FINAL_SUMMARY' if lifecycle!='RUNNING' else 'LIVE_SUMMARY')
    write(reports/(name+'.json'),value)
    for filename,rows in [('BY_GROUP.csv',groups),('BY_TASK.csv',conditions)]:
        if not rows:continue
        with (reports/filename).open('w',encoding='utf-8-sig',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    heading='测评完整结束' if complete else ('诊断／阶段结果' if mode=='pilot' else '测评进度／中止报告')
    n=value['counts'];rate=f"{n['success_rate']:.2%}" if n['success_rate'] is not None else '暂无有效样本'
    text=[f'# Baseline {baseline}：{heading}',f"\n更新时间：{value['updated_beijing']}",
        f"\n有效完成：{n['completed_valid']}/{n['planned']}；成功：{n['successes']}；当前已测子集成功率：{rate}。",
        f"\n完整成绩已核验：{complete}；隔离尝试：{len(quarantine)}；完整性问题：{len(issues)}；未解决告警：{len(alerts)}。",
        f"\n完整回合平均实际耗时：{wall['mean_seconds']} 秒；剩余时间粗估：{value['remaining_wall_days_estimate']} 天。",
        '\n时间估计只使用本批完整回合；样本少、尚未覆盖的任务族和提前结束比例变化会影响估计。',
        '\n| 扰动 | 任务族 | 有效完成 | 成功 | 已测子集成功率 |','|---|---|---:|---:|---:|']
    for row in groups:
        r=f"{row['success_rate']:.2%}" if row['success_rate'] is not None else '—'
        text.append(f"| {row['dimension']} | {row['family']} | {row['completed_valid']}/{row['planned']} | {row['successes']} | {r} |")
    text+=['\n失败原因统计：`'+json.dumps(dict(reasons),ensure_ascii=False)+'`。',
        '\n失败原因描述测评系统表现，不自动归因于纯模型问题。基础设施异常不计入模型失败率。',
        '\n满动作上限／提前终止、轨迹采集／不采集的耗时分组及逐任务数据见对应 JSON 和 CSV。']
    if baseline==1:
        text+=["\n控制时钟与物理预算：`"+json.dumps(value.get('control_protocol'),ensure_ascii=False)+"`。",
               "\n模型设备：`"+str(value.get('model_device'))+"`；本批未合并旧NVIDIA结果。"]
    if baseline==2:
        b=value['budget'];text+=[f"\n累计已知 API 费用（含测试及故障回执）：{b.get('known_spend_usd')} 美元。",
            f"\n声明预算剩余：{b.get('remaining_allocation_usd')} 美元；未计价请求：{b.get('unpriced_requests')}。",
            '\n预算余额由人工核验的起始额度和调用回执推算，不代表已实时查询供应商余额。']
    if not complete:text+=['\n本报告为部分结果，不得当作完整 4000 回合成绩。']
    if error:text+=['\n停止信息：`'+str(error)+'`。']
    (reports/('PILOT_REPORT.md' if mode=='pilot' else 'RESULT_REPORT.md')).write_text('\n'.join(text)+'\n',encoding='utf-8')
    write(root/'LIVE_MONITOR.json',{'updated_beijing':value['updated_beijing'],'baseline':baseline,
        'counts':n,'complete_verified':complete,'remaining_wall_days_estimate':value['remaining_wall_days_estimate'],
        'budget':value.get('budget'),'integrity_issues':issues,'quarantined_attempts':len(quarantine),
        'active_worker':read(root/'active_worker.json') if (root/'active_worker.json').exists() else None})
    return value

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-root',required=True);p.add_argument('--baseline',type=int,choices=(1,2),required=True)
    p.add_argument('--mode',choices=('pilot','formal'),default='formal');p.add_argument('--lifecycle',default='RUNNING')
    args=p.parse_args();result=generate(args.run_root,args.baseline,args.mode,args.lifecycle)
    print(json.dumps({'counts':result['counts'],'complete_verified':result['complete_verified'],
        'remaining_wall_days_estimate':result['remaining_wall_days_estimate']},ensure_ascii=False))

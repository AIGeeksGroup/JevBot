"""Export the user's16-cell table from two separate audited stage ledgers."""
import argparse,csv,hashlib,json,statistics
from pathlib import Path
from sup_common import *

def linked_stages(root,*,require_complete=False):
    root=Path(root).resolve();p=read(root/'SUPPLEMENT_PROVENANCE.json');baseline=p['baseline'];parent=Path(p['previous_root'])
    before=verify_stage(parent,baseline,require_complete=True)
    if before['source_sha256']!=p['previous_source_sha256'] or before['ledger_sha256']!=p['previous_ledger_sha256']:raise ValueError('Predecessor evidence changed since preparing the supplement')
    verify_frozen(root,baseline)
    shared=Path(p['supplement_code_root'])
    for name,want in p['supplement_code_hashes'].items():
        if sha(inside(shared,name))!=want:raise ValueError('Frozen supplement orchestration changed: '+name)
    from prepare import normalized
    for name,want in p['unchanged_behavior_files'].items():
        for directory in (parent,root):
            value=hashlib.sha256(normalized((directory/name).read_text(encoding='utf-8'),parent,root).encode()).hexdigest()
            if value!=want:raise ValueError('Policy/physics/prompt/control source changed between stages: '+name)
    if baseline==1:
        if read(parent/'CONTROL_PROTOCOL.json')!=read(root/'CONTROL_PROTOCOL.json'):raise ValueError('B1 control clock/budget changed')
        if (root/'model_server_snapshot.json').exists():
            old=read(parent/'model_server_snapshot.json');new=read(root/'model_server_snapshot.json')
            if not old.get('runtime_fingerprint') or old['runtime_fingerprint']!=new.get('runtime_fingerprint'):raise ValueError('B1 model runtime/precision changed across stages')
    else:
        old=read(parent/'FROZEN_PROTOCOL.json');new=read(root/'FROZEN_PROTOCOL.json')
        for name in ('protocol_id','dimensions','formal_scope_episodes'):
            old.pop(name,None);new.pop(name,None)
        if old!=new:raise ValueError('Observation, model, policy, physics or budget changed across stages')
    after=verify_stage(root,baseline,supplement=True,require_complete=require_complete)
    return baseline,before,after

def assemble(before,after):
    cells=[];unique=set()
    for dimension in TABLE_DIMENSIONS:
        stage=before if dimension in ('position','task') else after
        for family in TABLE_FAMILIES:
            rows=[]
            for row in stage['rows']:
                t=row['task_index'];task=stage['tasks'][t];d=stage['dimensions'][t//40]
                if d!=dimension or task['family']!=family:continue
                key=(d,family,t%10,row['init_index'])
                if key in unique:raise ValueError('Duplicate canonical table key')
                unique.add(key);rows.append(row)
            n=len(rows);s=sum(r['success'] for r in rows)
            if n>500:raise ValueError('Cell denominator exceeds500')
            cells.append(dict(family=family,dimension=dimension,successes=s,valid_completed=n,planned=500,success_rate=s/500 if n==500 else None,complete=n==500))
    complete=bool(before['complete_verified'] and after['complete_verified'] and len(unique)==8000 and all(x['complete'] for x in cells))
    value=dict(schema=1,robot='RM75',table_group='RM75-adapted systems (this work)',planned=8000,completed_valid=len(unique),complete_verified=complete,cells=cells,
        Avg=sum(x['successes'] for x in cells)/8000 if complete else None,average_definition='Equal mean of16 unsrounded rates; all16 denominators500. Excludes Environment.',
        comparison_note='Published Panda rows must be separately labelled reference. Different model adapters/inputs/budgets are system comparisons, not a model-only ablation.')
    return value

def export(root,*,require_complete=False):
    root=Path(root).resolve();baseline,before,after=linked_stages(root,require_complete=require_complete);value=assemble(before,after)
    value.update(baseline=baseline,previous_source_sha256=before['source_sha256'],supplement_source_sha256=after['source_sha256'],previous_ledger_sha256=before['ledger_sha256'],supplement_ledger_sha256=after['ledger_sha256'])
    for name,stage in [('position_task',before),('object_semantic',after)]:
        records=stage['rows'];wall=[x.get('queue_wall_seconds',x.get('queue_observed_wall_seconds',x['wall_seconds'])) for x in records]
        value[name]=dict(valid_completed=len(records),successes=sum(x['success'] for x in records),mean_complete_wall_seconds=statistics.mean(wall) if wall else None,
            estimated_remaining_days=(4000-len(records))*statistics.mean(wall)/86400 if wall else None,estimated_api_cost_usd=sum(x.get('api',{}).get('estimated_cost_usd',0.) for x in records))
    out=root/'reports/four_perturbations';out.mkdir(parents=True,exist_ok=True)
    write(out/'MAIN_TABLE.json',value)
    label={1:'Matilda-Jev-v1-FP4 + RM75 adapter',2:'Jev (jev-1.13.0) + RM75 adapter',3:'Jev-27B-VL + visual-question/controller',4:'Matilda-Decision-v1 + RM75 adapter'}[baseline]
    short={'object':'Obj','position':'Pos','semantic':'Sem','task':'Task'}
    names={'libero_goal':'LIBERO-Goal','libero_spatial':'LIBERO-Spatial','libero_10':'LIBERO-10','libero_object':'LIBERO-Object'}
    lookup={(x['family'],x['dimension']):x for x in value['cells']}
    columns=['Method']+[names[f]+'_'+short[d] for f in TABLE_FAMILIES for d in TABLE_DIMENSIONS]+['Avg.']
    rates=[lookup[f,d]['success_rate'] for f in TABLE_FAMILIES for d in TABLE_DIMENSIONS]+[value['Avg']]
    with (out/'MAIN_TABLE.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.writer(stream);w.writerow(columns);w.writerow([label]+['' if x is None else x for x in rates])
    text=['# 四扰动主表：Baseline '+str(baseline),'','RM75实测组。公开Panda文献参考另分组；不跨机器人排名。','',f"有效覆盖 {value['completed_valid']}/8000；完整性 {value['complete_verified']}。缺测显示—，不当成0。",'','| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |','| '+' | '.join([label]+['—' if x is None else f'{x:.2f}' for x in rates])+' |','','Avg.仅在全部16格各500个唯一有效回合齐全、两阶段完成证明有效时生成。','时间只使用各阶段完整回合；后两类难度和请求量可能不同，不能按前两类精确翻倍。',json.dumps(value,ensure_ascii=False,indent=2)]
    (out/'MAIN_TABLE_ZH.md').write_text('\n'.join(text),encoding='utf-8')
    safe_label=label.replace('_',r'\_')
    (out/'MAIN_TABLE_ROW.tex').write_text(safe_label+' & '+' & '.join('--' if x is None else f'{x:.2f}' for x in rates)+r' \\'+'\n',encoding='utf-8')
    return value

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--require-complete',action='store_true');a=p.parse_args();value=export(Path(a.root),require_complete=a.require_complete)
    print(json.dumps({k:value[k] for k in ('baseline','completed_valid','planned','complete_verified','Avg')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()

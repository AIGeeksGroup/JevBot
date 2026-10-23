"""Create an isolated Object/Semantic continuation from a completed runtime.

Only scope metadata, input paths and output/report names change. No policy,
prompts, observation, IK, simulation clock, model weights or budgets change.
"""
import argparse,ast,json,os,shutil
from pathlib import Path
from sup_common import *

HERE=Path(__file__).resolve().parent
SCOPE_MODULES={'baseline1_split_schedule.py','rm75_pro_queue.py','coordinate_split_v3.py',
    'report.py','formal.py','campaign.py','recovery.py','audit_completed.py',
    'evaluation_report.py','b1_coordinator.py','b2_campaign.py','baseline2_offline_queue.py',
    'test_protocol.py','test_handoff.py','test_offline.py','test_baseline1_phase_fault_guard.py',
    'monitor_baseline1_split.py','monitor_baseline1_two_scope.py'}

def scope_script(text):
    text=text.replace('phase1_position_task','phase2_object_semantic')
    text=text.replace('COMPLETE_TWO_PERTURBATIONS.json','COMPLETE_OBJECT_SEMANTIC.json')
    text=text.replace('only_position_and_task','only_object_and_semantic')
    for quote in ("'",'"'):
        text=text.replace(quote+'position'+quote,quote+'object'+quote)
        text=text.replace(quote+'task'+quote,quote+'semantic'+quote)
    return text.replace('position/task only','object/semantic only').replace('position/task episodes','object/semantic episodes')

def replace_function(text,name,replacement):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    lines=text.splitlines(keepends=True)
    return ''.join(lines[:node.lineno-1])+replacement+'\n\n'+''.join(lines[node.end_lineno:])

def patch_protocol(text):
    # Only the inventory guard changes. TASK_CAPS, action/observation helpers,
    # termination and all model-facing functions retain their original bytes.
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='validate_task')
    lines=text.splitlines(keepends=True);body=''.join(lines[node.lineno-1:node.end_lineno])
    old='expected = "swap" if task_index < 40 else "task"'
    if body.count(old)!=1:raise RuntimeError('Unexpected scope guard; manual review required')
    body=body.replace(old,'expected = "object" if task_index < 40 else "lan"')
    text=''.join(lines[:node.lineno-1])+body+''.join(lines[node.end_lineno:])
    text=text.replace('"dimension": "position" if d == 0 else "task"','"dimension": "object" if d == 0 else "semantic"')
    return text

def patch_worker(text):
    variants=[('dimension="position" if task_index < 40 else "task"','dimension="object" if task_index < 40 else "semantic"'),
              ("dimension='position' if task_index<40 else 'task'","dimension='object' if task_index<40 else 'semantic'")]
    count=sum(text.count(old) for old,new in variants)
    if count!=1:raise RuntimeError('Unexpected worker metadata expression; refusing broad code patch')
    for old,new in variants:text=text.replace(old,new)
    return text

def normalized(text,parent,root):
    for path in (str(parent),str(root),str(parent).replace('\\','/'),str(root).replace('\\','/')):
        text=text.replace(path,'<RUNTIME_ROOT>')
    return text

def verify_assets():
    import numpy as np
    value=read(HERE/'ASSETS.json')
    if value['revision']!='c86fc3b8293185a6f373677018ff3e37f8391602' or len(value['tasks'])!=80:raise RuntimeError('Wrong supplemental asset release')
    for t,task in enumerate(value['tasks']):
        if task['task_index']!=t or task['family']!=FAMILIES[(t%40)//10] or task['perturbation']!=('object' if t<40 else 'lan'):raise RuntimeError('Asset metadata order mismatch')
        for key in ('bddl','init_original','init_npy'):
            p=inside(HERE,task[key])
            if sha(p)!=task[key+'_sha256']:raise RuntimeError('Supplemental input changed: '+task[key])
        array=np.load(inside(HERE,task['init_npy']),allow_pickle=False)
        if list(array.shape)!=task['state_shape'] or str(array.dtype)!=task['state_dtype'] or len(array)!=50 or not np.isfinite(array).all() or len(np.unique(array,axis=0))!=50:raise RuntimeError('Invalid official50-state conversion')
    return value

def create(parent,root,baseline):
    parent=Path(parent).resolve();root=Path(root).resolve()
    if root.exists():raise RuntimeError('New continuation root must not exist; never overwrite the first stage')
    if root.is_relative_to(parent) or parent.is_relative_to(root):raise RuntimeError('First and supplemental runtimes must be separate siblings')
    previous=verify_stage(parent,baseline,require_complete=True)
    if baseline==1 and read(parent/'CONTROL_PROTOCOL.json').get('mode')!='fixed-0.96':raise RuntimeError('This continuation matches the published V8 fixed clock; old V6 latency results cannot be pooled')
    if (parent/'SUPPLEMENT_PROVENANCE.json').exists():raise RuntimeError('Predecessor must be position/task, not a prior supplement')
    inventory=verify_assets();root.mkdir(parents=True)
    edits=[];unchanged={};before_files=frozen_files(parent,baseline)
    discard={'source_hashes.json','source_manifest.json','run_status.json','migration_tool_hashes.json'}
    if baseline==1:discard.update({'model_server_snapshot.json','checkpoint_inventory.json','model_service_source_snapshot.json'})
    for name in before_files:
        p=inside(parent,name)
        if p.name in discard:continue
        if p.parent==parent and any(mark in p.name for mark in ('_PASS.json','_VALIDATED.json','_PROGRESS.json','_COMPLETE.json')):continue
        target=inside(root,name);target.parent.mkdir(parents=True,exist_ok=True)
        if p.suffix in ('.py','.json','.yaml','.xml'):
            text=p.read_text(encoding='utf-8').replace(str(parent),str(root)).replace(str(parent).replace('\\','/'),str(root).replace('\\','/'))
            if p.suffix=='.py':
                original=text
                if p.name in SCOPE_MODULES:text=scope_script(text)
                if p.name=='test_handoff.py':text=text.replace("('dimension','object')","('dimension','outside_current_scope')")
                if p.name=='protocol.py':text=patch_protocol(text)
                if p.name=='worker.py':text=patch_worker(text)
                if original!=text:edits.append(name)
                else:unchanged[name]=__import__('hashlib').sha256(normalized(text,parent,root).encode()).hexdigest()
                ast.parse(text,filename=str(target))
            target.write_text(text,encoding='utf-8',newline='\n')
        else:shutil.copy2(p,target)
    if baseline in (1,2):
        migration=read(parent/'MIGRATION_PROVENANCE.json');original_package=Path(migration['package'])
        operator=root/'operator_package';(operator/'tools').mkdir(parents=True)
        for p in (original_package/'tools').glob('*.py'):
            text=p.read_text(encoding='utf-8')
            if p.name in SCOPE_MODULES:text=scope_script(text)
            (operator/'tools'/p.name).write_text(text,encoding='utf-8',newline='\n')
        if baseline==1:
            (operator/'shared').mkdir()
            shutil.copy2(original_package/'shared/model_golden_queries.json',operator/'shared/model_golden_queries.json')
        migration.update(package=str(operator),supplement_from=str(parent),supplement_dimensions=['object','semantic'])
        write(root/'MIGRATION_PROVENANCE.json',migration)
        write(root/'migration_tool_hashes.json',{str(p):sha(p) for p in (operator/'tools').glob('*.py')})
    tasks=[]
    for item in inventory['tasks']:
        entry=dict(item)
        for key in ('bddl','init_original','init_npy'):entry[key]=str(inside(HERE,entry[key]))
        tasks.append(entry)
    write(root/'tasks.json',tasks)
    if (root/'FROZEN_PROTOCOL.json').exists():
        protocol=read(root/'FROZEN_PROTOCOL.json')
        protocol.update(protocol_id=protocol['protocol_id']+'_object_semantic',dimensions=['object','semantic'],formal_scope_episodes=4000)
        write(root/'FROZEN_PROTOCOL.json',protocol)
    if baseline==1:
        for name in ('manifest.json','RUN_SCOPE_TWO_PERTURBATIONS.json','phase_plan.json'):
            if (root/name).exists():
                value=read(root/name);value.update(dimensions=['object','semantic'],active_dimensions=['object','semantic'],forbidden_dimensions=['position','task','environment'],supplemental_stage=True,supplement_from=str(parent),planned_episodes=4000)
                write(root/name,value)
    for name in ('PILOT_PREREGISTERED.json','v6_validation_plan.json'):
        if (root/name).exists():
            value=read(root/name)
            for case in value.get('cases',[]):
                t=case['task_index'];case.update(dimension='object' if t<40 else 'semantic',family=tasks[t]['family'],task_name=tasks[t]['name'])
            value.update(supplement_dimensions=['object','semantic'],not_formal_metrics=True)
            write(root/name,value)
    # Absolute runtime paths in the native server contract must refer to this
    # new identity. Weight/checkpoint/environment locations remain shared.
    if (root/'SERVER_CONTRACT.json').exists():
        contract=read(root/'SERVER_CONTRACT.json');contract['identity_file']=str(root/'native_server_identity.json');write(root/'SERVER_CONTRACT.json',contract)
    # Bind the exact first-stage freeze/ledger and all unchanged policy files.
    provenance=dict(schema=1,baseline=baseline,previous_root=str(parent),previous_source_sha256=previous['source_sha256'],previous_ledger_sha256=previous['ledger_sha256'],parent_complete_valid_episodes=4000,
        dimensions=['object','semantic'],planned=4000,table_planned=8000,input_manifest_sha256=sha(HERE/'ASSETS.json'),supplement_code_root=str(HERE),unchanged_behavior_files=unchanged,
        scope_edited_python_files=sorted(edits),policy_or_budget_changed=False,previous_scores_copied=False,automatic_formal_launch=False,
        supplement_code_hashes={p.name:sha(p) for p in HERE.glob('*.py')})
    write(root/'SUPPLEMENT_PROVENANCE.json',provenance)
    source=write_freeze(root,baseline)
    return dict(status='SUPPLEMENT_PREPARED_TARGET_ACCEPTANCE_PENDING',root=str(root),baseline=baseline,source_sha256=source,official_conditions=80,initial_states=4000,unchanged_behavior_files=len(unchanged),formal_started=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',type=int,choices=(1,2,3,4),required=True);p.add_argument('--previous-root',required=True);p.add_argument('--new-root',required=True);a=p.parse_args()
    print(json.dumps(create(Path(a.previous_root),Path(a.new_root),a.baseline),ensure_ascii=False,indent=2))

if __name__=='__main__':main()

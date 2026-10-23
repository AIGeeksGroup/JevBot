"""Pure scope/evidence utilities. Never imports a simulator/model or sends HTTP."""
import hashlib,json,os,math,sys
from pathlib import Path

BASE_REVISION='2c110f62a38e69cd83b77e01cf4fb900069595a8'
FAMILIES=('libero_spatial','libero_object','libero_goal','libero_10')
TABLE_FAMILIES=('libero_goal','libero_spatial','libero_10','libero_object')
TABLE_DIMENSIONS=('object','position','semantic','task')
PACKAGE_NAMES={1:'baseline1_amd_handoff',2:'baseline2_amd_handoff',3:'baseline3_handoff',4:'baseline4_handoff'}
THREADS=('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MAX_JOBS','LP_NUM_THREADS','NUMBA_NUM_THREADS','RAYON_NUM_THREADS','TORCHINDUCTOR_COMPILE_THREADS')

def limit_threads():
    for key in THREADS:os.environ[key]='1'
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
    sys.dont_write_bytecode=True

limit_threads()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path)

def inside(root,name):
    target=(Path(root)/name).resolve();target.relative_to(Path(root).resolve());return target

def freeze_name(baseline):return 'source_hashes.json' if baseline==1 else 'source_manifest.json'

def frozen_files(root,baseline):
    value=read(root/freeze_name(baseline));return value if baseline==1 else value['hashes']

def verify_frozen(root,baseline):
    root=Path(root).resolve()
    for name,want in frozen_files(root,baseline).items():
        if sha(inside(root,name))!=want:raise RuntimeError('Frozen predecessor/runtime changed: '+name)
    return sha(root/freeze_name(baseline))

def rows_at(root,baseline,supplement=False):
    if baseline==1:
        folder=root/'phases'/('phase2_object_semantic' if supplement else 'phase1_position_task')
        return folder/'episodes.jsonl'
    if baseline==2:return root/'formal/episodes.jsonl'
    return root/'FORMAL_RESULTS.jsonl'

def result_folder(root,baseline,row):
    t,i=row['task_index'],row['init_index']
    if baseline in (1,3):return Path(row['output']).resolve()
    if baseline==2:return root/'formal'/f'task_{t:03d}_init_{i:02d}'
    return root/'formal'/f'task_{t:03d}'/f'init_{i:02d}'

def check_row(row,baseline):
    pair=(row.get('task_index'),row.get('init_index'))
    if any(type(x) is not int for x in pair) or not (0<=pair[0]<80 and 0<=pair[1]<50):raise ValueError('Out-of-scope task/init')
    if row.get('metric_eligible') is not True or type(row.get('success')) is not bool:raise ValueError('Fault/nonboolean result')
    if any((row.get('mujoco_warnings') or {}).values()):raise ValueError('MuJoCo warning in scores')
    if baseline==1:
        if row.get('failure_category') in ('simulation_nan','infrastructure_error') or row.get('exit_code',0)!=0:raise ValueError('Invalid B1 worker')
    else:
        if row.get('status')!='VALID_EPISODE' or row.get('not_formal_metrics',True):raise ValueError('Diagnostic/fault in formal ledger')
        if row.get('api',{}).get('unpriced_requests',0):raise ValueError('Unpriced API request')
    wall=row.get('wall_seconds')
    if type(wall) not in (int,float) or not math.isfinite(wall) or wall<=0:raise ValueError('Complete finite wall time required')
    return pair

def verify_stage(root,baseline,*,supplement=False,require_complete=True):
    root=Path(root).resolve();source=verify_frozen(root,baseline);tasks=read(root/'tasks.json')
    if len(tasks)!=80:raise ValueError('Expected80 actual scene conditions')
    dims=('object','semantic') if supplement else ('position','task')
    perturbations=('object','lan') if supplement else ('swap','task')
    for t,task in enumerate(tasks):
        if task.get('family')!=FAMILIES[(t%40)//10] or task.get('perturbation')!=perturbations[t//40]:raise ValueError('Actual scene inventory has wrong scope')
        for key in ('bddl','init_npy'):
            if sha(task[key])!=task[key+'_sha256']:raise ValueError('Official input changed')
    faults=['FORMAL_STOPPED_FAULT.json','STOPPED_FOR_INFRASTRUCTURE.json','formal/UNRESOLVED_FAULT.json','ACCEPTANCE_FAULT.json']
    if any((root/name).exists() for name in faults):raise ValueError('Unresolved infrastructure fault')
    if baseline==1:
        if any((root/'alerts').glob('*.json')):raise ValueError('Unresolved B1 alerts')
        invalid=rows_at(root,baseline,supplement).parent/'invalid_episodes.jsonl'
        if invalid.exists() and invalid.read_text().strip():raise ValueError('Unresolved B1 invalid attempts')
    ledger=rows_at(root,baseline,supplement)
    records=[json.loads(line) for line in ledger.read_text(encoding='utf-8').splitlines()] if ledger.exists() else []
    seen=set()
    for row in records:
        pair=check_row(row,baseline)
        if pair in seen:raise ValueError('Duplicate pair; no reroll')
        seen.add(pair);t,_=pair
        if row.get('family',tasks[t]['family'])!=tasks[t]['family'] or row.get('dimension',dims[t//40])!=dims[t//40]:raise ValueError('Wrong family/perturbation label')
        folder=result_folder(root,baseline,row);folder.relative_to(root);original=read(folder/'result.json')
        if baseline==1:
            # B1's original worker stores its identity in binding metadata and
            # the queue path, not task_index/init_index in result.json.
            import numpy as np
            metadata=original.get('metadata',{})
            expected_folder=ledger.parent/f"{t:02d}_{tasks[t]['suite']}"/f"init_{pair[1]:02d}_attempt_{row['attempt']}"
            if folder!=expected_folder.resolve() or row.get('suite')!=tasks[t]['suite'] or row.get('task')!=tasks[t]['name']:raise ValueError('B1 path/task identity mismatch')
            state=np.load(tasks[t]['init_npy'],allow_pickle=False,mmap_mode='r')[pair[1]]
            if metadata.get('initial_index')!=pair[1] or metadata.get('initial_state_sha256')!=hashlib.sha256(state.tobytes()).hexdigest():raise ValueError('B1 initial-state identity mismatch')
            if original.get('worker_threads')!=1 or metadata.get('integrator_id')!=3 or metadata.get('physics_timestep_seconds')!=.002:raise ValueError('B1 physics/thread drift')
            if original.get('failure_category') in ('simulation_nan','infrastructure_error') or any((original.get('mujoco_warnings') or {}).values()):raise ValueError('B1 invalid closed result')
            if original.get('success')!=row['success']:raise ValueError('B1 ledger/result score mismatch')
        else:
            for key in ('task_index','init_index','success'):
                if original[key]!=row[key]:raise ValueError('Ledger/result identity mismatch')
        if baseline!=1 and (original.get('source_manifest_sha256')!=source or row.get('source_manifest_sha256')!=source):raise ValueError('Mixed source versions')
        if baseline==3:
            proof=row['independent_audit'];audit=inside(folder,Path(proof['path']).resolve().relative_to(folder))
            if sha(audit)!=proof['sha256'] or sha(folder/'result.json')!=proof['result_sha256']:raise ValueError('B3 independent evidence drift')
            value=read(audit)
            if value['status']!='PASS' or value['source_manifest_sha256']!=source:raise ValueError('B3 audit source mismatch')
            for name,want in value['audited_files_sha256'].items():
                if sha(inside(folder,name))!=want:raise ValueError('B3 audited file drift')
    complete=seen=={(t,i) for t in range(80) for i in range(50)} and len(records)==4000
    marker=root/('COMPLETE_OBJECT_SEMANTIC.json' if supplement else 'COMPLETE_TWO_PERTURBATIONS.json')
    ready=complete and marker.exists() and (root/'COMPLETE').exists()
    if require_complete and not ready:raise ValueError('Finish all4000 valid unique episodes before continuing')
    if ready:
        proof=read(marker)
        if baseline==1:
            phase=read(ledger.parent/'COMPLETE.json')
            if phase.get('status')!='COMPLETE' or phase.get('completed')!=4000 or proof.get('history_sha256')!=sha(ledger):raise ValueError('B1 completion evidence mismatch')
        elif baseline==2:
            if proof.get('status')!='COMPLETE' or proof.get('valid_completed')!=4000 or proof.get('source_manifest_sha256')!=source:raise ValueError('B2 completion evidence mismatch')
        elif proof.get('status')!='PASS' or proof.get('unique_valid_episodes')!=4000 or proof.get('source_manifest_sha256')!=source:raise ValueError('Completion source/count mismatch')
    return dict(root=str(root),baseline=baseline,source_sha256=source,ledger_sha256=sha(ledger) if ledger.exists() else None,complete_verified=ready,rows=records,tasks=tasks,dimensions=list(dims))

def write_freeze(root,baseline):
    excludes={'source_hashes.json','source_manifest.json','run_status.json','migration_tool_hashes.json'}
    files={}
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix in ('.py','.json','.xml','.npz','.yaml') and p.name not in excludes and (p.parent==root or any(p.is_relative_to(root/name) for name in ('source','input','libero_config','operator_package'))):
            files[p.relative_to(root).as_posix()]=sha(p)
    if (root/'migration_tool_hashes.json').exists():files['migration_tool_hashes.json']=sha(root/'migration_tool_hashes.json')
    write(root/freeze_name(baseline),files if baseline==1 else dict(hashes=files,frozen_before_pilot=True,baseline=baseline))
    return verify_frozen(root,baseline)

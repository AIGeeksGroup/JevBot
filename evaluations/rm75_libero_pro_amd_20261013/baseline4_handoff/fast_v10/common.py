"""B4 utilities. Imports never load weights, contact an API, or step physics."""
import hashlib,json,os,sys
from pathlib import Path
THREADS=('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MAX_JOBS','LP_NUM_THREADS','NUMBA_NUM_THREADS','RAYON_NUM_THREADS')
REPO='Maincode/matilda-decision-v1'
REVISION='be4954283ee026a279b01ffe21b7579b10d4465d'
MODEL='matilda-decision-v1'
PILOT_SEED=20261016
# Uniform sample from all 4000 (task_index, init_index) pairs, preregistered
# before the first B4 inference; no replacement according to outcomes.
PILOT=[(10,46),(59,32),(45,46)]
def episode_reason(official_success,model_finish,steps,cap):
    if type(official_success) is not bool or type(model_finish) is not bool:raise ValueError('Actual boolean success required')
    if official_success:return 'official_success'
    if model_finish:return 'premature_finish'
    if steps>=cap:return 'environment_action_limit'
    return None
def limit_threads():
    for k in THREADS:os.environ[k]='1'
    os.environ.update(TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
    sys.dont_write_bytecode=True
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def append(p,v):
    with Path(p).open('a',encoding='utf-8') as f:
        f.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def verify_runtime(root):
    manifest=read(root/'source_manifest.json')
    for name,expected in manifest['hashes'].items():
        if sha(root/name)!=expected:raise RuntimeError('Frozen source/input changed: '+name)
    ref=read(root/'reference.json');official=Path(ref['official_code_root'])
    if sha(official/'CODE_HASHES.json')!=ref['official_code_hashes_sha256']:raise RuntimeError('Official inventory changed')
    if (official/'EXPORTED_REVISION.txt').read_text().strip()!=ref['official_code_revision']:raise RuntimeError('Official code revision changed')
    for name,expected in read(official/'CODE_HASHES.json').items():
        if sha(official/name)!=expected:raise RuntimeError('Official code changed: '+name)
    return sha(root/'source_manifest.json')

"""Run the frozen worker with a unique receipt stream; policy/physics unchanged."""
import os
from pathlib import Path
import sys
import uuid

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
             'MAX_JOBS','LP_NUM_THREADS','NUMBA_NUM_THREADS','RAYON_NUM_THREADS','TORCHINDUCTOR_COMPILE_THREADS'):
    os.environ[name]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',
                  TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')

def receipt_client(base):
    class UniqueReceiptClient(base):
        def __init__(self,*args,**kwargs):
            path=kwargs.get('log_path')
            if path is not None and kwargs.get('transport') is None:
                path=Path(path)
                if path.exists():raise RuntimeError('Receipt path already exists; never overwrite')
                # A hard link keeps audit_completed.py's requests.jsonl view.
                # The client's actual path is unique even when a budget-only
                # interrupted, unscored episode is explicitly tried again.
                unique=path.with_name('requests_'+uuid.uuid4().hex+'.jsonl')
                with unique.open('x',encoding='utf-8'):pass
                os.link(unique,path)
                kwargs['log_path']=unique
            super().__init__(*args,**kwargs)
    return UniqueReceiptClient

def main():
    index=sys.argv.index('--root')
    root=Path(sys.argv[index+1]).resolve()
    sys.path.insert(0,str(root))
    from manage import verify_binding
    verify_binding(root)
    import worker
    worker.TypeSafeClient=receipt_client(worker.TypeSafeClient)
    return worker.main()

if __name__=='__main__':raise SystemExit(main())

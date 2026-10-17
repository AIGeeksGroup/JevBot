"""Check every pinned shared source, robot mesh, scene asset and input file."""
import argparse,json,sys
from pathlib import Path
from common import limit_threads,read,sha,write
limit_threads()

def audit(package,expected):
    files=read(expected);bad=[]
    for name,digest in files.items():
        path=(package/name).resolve();path.relative_to(package.resolve())
        if not path.is_file() or sha(path)!=digest:bad.append(name)
    if bad:raise RuntimeError('Reference package mismatch: '+json.dumps(bad[:20]))
    return {'status':'PASS','files':len(files),'expected_manifest_sha256':sha(expected),'reference_package':str(package),'model_calls':0,'physics_steps':0}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference-package',required=True);p.add_argument('--output');a=p.parse_args()
    value=audit(Path(a.reference_package).resolve(),Path(__file__).with_name('reference_assets_sha256.json'))
    if a.output:write(a.output,value)
    print(json.dumps(value,indent=2))

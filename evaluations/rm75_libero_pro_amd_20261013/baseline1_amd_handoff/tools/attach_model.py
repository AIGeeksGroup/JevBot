"""Attach only the current verified ROCm service and freeze its identity."""
import argparse
from pathlib import Path
import sys
import urllib.request
from handoff_common import limit_threads,read,write,identity,freeze,sha
limit_threads()
p=argparse.ArgumentParser();p.add_argument('--run-root',required=True);p.add_argument('--identity-file',required=True)
args=p.parse_args();root=Path(args.run_root).resolve();snap=read(args.identity_file)
assert not (root/'model_server_snapshot.json').exists(),'Never reattach/refreeze an existing run; preserve it and prepare a new root'
assert not snap.get('diagnostic_only'),'A numerical-debug service cannot be attached for formal evaluation'
assert identity(snap['pid'])=={'pid':snap['pid'],'start_ticks':snap['start_ticks']},'Service exited or PID reused'
argv=[x.decode() for x in (Path('/proc')/str(snap['pid'])/'cmdline').read_bytes().split(b'\0') if x]
assert argv==snap['argv']
with urllib.request.urlopen('http://127.0.0.1:8899/health',timeout=10) as response:health=__import__('json').load(response)
assert snap.get('runtime_fingerprint') and snap['runtime_fingerprint']==health.get('runtime_fingerprint'),'Use the repaired model service; runtime identity missing or changed'
sys.path.insert(0,str(root));from baseline1_v3_integrity import checkpoint_inventory
write(root/'model_server_snapshot.json',snap)
write(root/'checkpoint_inventory.json',checkpoint_inventory(snap['checkpoint']))
service=next(Path(a) for a in argv if a.endswith('model_service.py'))
write(root/'model_service_source_snapshot.json',{'path':str(service),'sha256':sha(service)})
manifest=read(root/'manifest.json');manifest.update(model_service_pid=snap['pid'],model_checkpoint=snap['checkpoint'],
    model_backend=snap['backend'],model_device=snap['device'],torch=snap['torch'],hip=snap['hip'])
write(root/'manifest.json',manifest);freeze(root,1)
from baseline1_v3_integrity import verify_sources,verify_model,verify_official_code
verify_sources(root);verify_official_code(root);print(verify_model(root))

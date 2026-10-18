"""Verify the published source package without importing numerical libraries."""
import hashlib,json
from pathlib import Path
def check(root):
    manifest=json.loads((root/'RELEASE_MANIFEST.json').read_text())
    for name,want in manifest['files'].items():
        p=(root/name).resolve();p.relative_to(root.resolve())
        assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==want,'Release changed: '+name
    return dict(status='RELEASE_HASHES_PASS',files=len(manifest['files']),amd_hardware_acceptance_claimed=False)
if __name__=='__main__':print(json.dumps(check(Path(__file__).resolve().parent),indent=2))

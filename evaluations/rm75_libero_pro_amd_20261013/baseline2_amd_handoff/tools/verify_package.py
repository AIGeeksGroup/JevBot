"""Verify every shipped file. No imports of robot or model libraries."""
from pathlib import Path
from handoff_common import read,sha
root=Path(__file__).resolve().parents[1]
hashes=read(root/'PACKAGE_HASHES.json')
for name,expected in hashes.items():
    assert sha(root/name)==expected,'Package file differs: '+name
print({'status':'PACKAGE_HASHES_PASS','files':len(hashes)})

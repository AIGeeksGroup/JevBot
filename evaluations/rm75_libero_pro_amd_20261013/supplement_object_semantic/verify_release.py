"""Check only this additive release; do not touch older package manifests."""
from pathlib import Path
from sup_common import read,sha,inside

def main():
    folder=Path(__file__).resolve().parent;manifest=read(folder/'RELEASE_MANIFEST.json')
    for name,want in manifest['files'].items():
        if sha(inside(folder.parent,name))!=want:raise RuntimeError('Supplement release changed: '+name)
    print({'status':'SUPPLEMENT_RELEASE_HASHES_PASS','new_files':len(manifest['files'])+1,'amd_runtime_tested':False})

if __name__=='__main__':main()

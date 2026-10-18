"""Extract only the pinned, already-published common scene package."""
import argparse,subprocess,tarfile,tempfile,json
from pathlib import Path
from common import limit_threads,write
limit_threads()
REV='d7fae85e555cd374b0510f0cd7169da7e4686d35'
PREFIX='evaluations/rm75_libero_pro_amd_20261013/baseline2_amd_handoff'
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--destination',required=True);a=p.parse_args()
    repo=Path(a.repo).resolve();dest=Path(a.destination).resolve()
    if dest.exists():raise RuntimeError('Use a new reference destination; preserve existing files')
    subprocess.run(['git','-C',str(repo),'cat-file','-e',REV+'^{commit}'],check=True)
    dest.mkdir(parents=True)
    with tempfile.TemporaryFile() as stream:
        subprocess.run(['git','-C',str(repo),'archive',REV,PREFIX],stdout=stream,check=True);stream.seek(0)
        with tarfile.open(fileobj=stream,mode='r:') as archive:
            for entry in archive.getmembers():
                path=Path(entry.name)
                permitted=entry.name.startswith(PREFIX+'/') or (entry.isdir() and (PREFIX+'/').startswith(entry.name.rstrip('/')+'/'))
                if path.is_absolute() or '..' in path.parts or not permitted or not (entry.isfile() or entry.isdir()):raise RuntimeError('Unexpected archive entry')
            archive.extractall(dest,filter='data')
    package=dest/PREFIX
    from audit_reference_assets import audit
    value=audit(package,Path(__file__).with_name('reference_assets_sha256.json'))
    value.update(git_revision=REV,archive_prefix=PREFIX);write(dest/'REFERENCE_READY.json',value);print(json.dumps(value,indent=2))
if __name__=='__main__':main()

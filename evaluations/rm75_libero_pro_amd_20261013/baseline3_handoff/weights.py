"""Verify pinned HF files with streaming hashes; never import Torch."""
import argparse,hashlib,json,time,datetime
from pathlib import Path
from common import read,write,sha,limit_threads,REPO,REVISION
limit_threads()
def inventory():
    p=Path(__file__).with_name('model_files_metadata.json');meta=read(p)
    if meta['repo']!=REPO or meta['sha']!=REVISION or len(meta['siblings'])!=59:raise RuntimeError('Model metadata/version drift')
    if sum(e['size'] for e in meta['siblings'])!=56048001858:raise RuntimeError('Wrong pinned model size')
    return p,meta
def verify_files(checkpoint,*,full_hash=True):
    checkpoint=checkpoint.resolve();meta_path,meta=inventory();receipt=checkpoint.parent/'BASELINE3_WEIGHTS_VERIFIED.json';records=[]
    old=read(receipt) if receipt.exists() else None
    if not full_hash and (not old or old['metadata_sha256']!=sha(meta_path)):raise RuntimeError('Run full pinned checkpoint verification first')
    prior={x['name']:x for x in old['files']} if old else {}
    began=time.monotonic()
    for entry in meta['siblings']:
        name=entry['rfilename'];relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise RuntimeError('Unsafe checkpoint file name')
        logical=checkpoint/relative;physical=logical.resolve(strict=True);stat=physical.stat()
        if stat.st_size!=entry['size']:raise RuntimeError('Checkpoint size mismatch: '+name)
        wanted=entry['lfs']['sha256'] if entry.get('lfs') else entry['blobId']
        if full_hash:
            h=hashlib.sha256() if entry.get('lfs') else hashlib.sha1()
            if not entry.get('lfs'):h.update(f'blob {stat.st_size}\0'.encode())
            with physical.open('rb') as stream:
                for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
            if h.hexdigest()!=wanted:raise RuntimeError('Pinned checkpoint content mismatch: '+name)
        else:
            p=prior.get(name,{})
            if p.get('digest')!=wanted or p.get('physical_path')!=str(physical) or p.get('mtime_ns')!=stat.st_mtime_ns:raise RuntimeError('Verified checkpoint changed: '+name)
        records.append(dict(name=name,physical_path=str(physical),size=stat.st_size,mtime_ns=stat.st_mtime_ns,digest=wanted,algorithm='sha256' if entry.get('lfs') else 'git-blob-sha1'))
    value=dict(status='ALL_59_PINNED_FILES_VERIFIED',repo=REPO,revision=REVISION,checkpoint=str(checkpoint),metadata_sha256=sha(meta_path),total_bytes=56048001858,files=records,full_hash=full_hash,wall_seconds=time.monotonic()-began,checked_beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),receipt_file=str(receipt))
    if full_hash:write(receipt,value)
    return value
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--stat-only',action='store_true');a=p.parse_args()
    result=verify_files(Path(a.checkpoint),full_hash=not a.stat_only);print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))

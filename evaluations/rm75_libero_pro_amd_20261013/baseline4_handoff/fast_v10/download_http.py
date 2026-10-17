"""Pinned, resumable HTTP download; numeric thread pools remain limited to one."""
import os,time,json,datetime,urllib.request,urllib.parse,hashlib,shutil
from pathlib import Path
from common import limit_threads,read,write,REVISION,REPO
limit_threads()
BASE=Path(os.environ.get('BASELINE4_BASE','/root/autodl-tmp/baseline4_matilda_v1_20261016'))
SYSTEM=Path(os.environ.get('BASELINE4_SYSTEM','/root/baseline4_system_20261016'))
META=read(Path(__file__).parent/'model_files_metadata.json')
direct=urllib.request.build_opener(urllib.request.ProxyHandler({}))
resolve_proxy=os.environ.get('BASELINE4_RESOLVE_PROXY',os.environ.get('HTTPS_PROXY',os.environ.get('https_proxy','')))
resolver=urllib.request.build_opener(urllib.request.ProxyHandler({'https':resolve_proxy} if resolve_proxy else {}))
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(path,e):
    h=hashlib.sha256() if e.get('lfs') else hashlib.sha1()
    if not e.get('lfs'):h.update(f'blob {e["size"]}\0'.encode())
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    wanted=e['lfs']['sha256'] if e.get('lfs') else e['blobId']
    if h.hexdigest()!=wanted:raise RuntimeError('Pinned content hash mismatch: '+path.name)
    return {'path':str(path),'bytes':e['size'],'digest':wanted,'algorithm':'sha256' if e.get('lfs') else 'git-blob-sha1'}
def main():
    if META['sha']!=REVISION:raise RuntimeError('Revision drift')
    checkpoint=BASE/'checkpoint';spill=SYSTEM/'weight_shards';checkpoint.mkdir(exist_ok=True);spill.mkdir(parents=True,exist_ok=True)
    done=[];began=time.monotonic()
    for e in META['siblings']:
        name=e['rfilename']
        if Path(name).name!=name:raise RuntimeError('Unexpected model path')
        target=(spill if name in {f'model-{i:05d}-of-00011.safetensors' for i in (1,2)} else checkpoint)/name
        part=target.with_suffix(target.suffix+'.part')
        if target.exists():
            if target.stat().st_size!=e['size']:raise RuntimeError('Unexpected existing destination size')
        else:
            offset=part.stat().st_size if part.exists() else 0
            if offset>e['size']:raise RuntimeError('Oversized partial')
            if shutil.disk_usage(target.parent).free<e['size']-offset+5*2**30:raise RuntimeError('Disk reserve unavailable')
            for attempt in range(3):
                offset=part.stat().st_size if part.exists() else 0
                if offset==e['size']:break
                state={'status':'DOWNLOADING','checked_at_utc':stamp(),'revision':REVISION,'current_file':name,'current_file_bytes':offset,'verified_files':done,'elapsed_seconds':time.monotonic()-began,'total_bytes':sum(x['size'] for x in META['siblings']),'transport':'Official HF pinned resolve; direct CDN; one stream'}
                write(BASE/'DOWNLOAD_STATUS.json',state)
                try:
                    url='https://huggingface.co/'+REPO+'/resolve/'+REVISION+'/'+name
                    with resolver.open(urllib.request.Request(url,method='HEAD'),timeout=45) as response:target_url=response.geturl()
                    host=urllib.parse.urlparse(target_url).hostname
                    if not host or not (host.endswith('.hf.co') or host.endswith('.huggingface.co') or host=='huggingface.co'):raise RuntimeError('Unexpected primary download redirect')
                    headers={'Range':f'bytes={offset}-'} if offset else {}
                    with direct.open(urllib.request.Request(target_url,headers=headers),timeout=60) as response,part.open('ab') as f:
                        if offset and (response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {offset}-')):raise RuntimeError('Server did not honor resume offset')
                        checkpoint_bytes=offset
                        while True:
                            block=response.read(4*1024*1024)
                            if not block:break
                            f.write(block);offset+=len(block)
                            if offset>e['size']:raise RuntimeError('Response larger than pinned file')
                            if offset-checkpoint_bytes>=64*1024*1024:
                                f.flush();state.update(checked_at_utc=stamp(),current_file_bytes=offset,elapsed_seconds=time.monotonic()-began);write(BASE/'DOWNLOAD_STATUS.json',state);checkpoint_bytes=offset
                    if offset!=e['size']:raise OSError('Incomplete stream')
                    break
                except (OSError,TimeoutError) as error:
                    write(BASE/'DOWNLOAD_NETWORK_EVENT.json',{'time_utc':stamp(),'file':name,'attempt':attempt+1,'error_type':type(error).__name__,'error':str(error).split('https:')[0][:300]})
                    if attempt==2:raise
            if part.stat().st_size!=e['size']:raise RuntimeError('Final download size mismatch')
            digest(part,e);part.replace(target)
        done.append(digest(target,e))
        logical=checkpoint/name
        if target.parent==spill and not logical.exists():logical.symlink_to(target)
    ready={'status':'PINNED_FILES_VERIFIED','repo':REPO,'revision':REVISION,'checked_at_utc':stamp(),'elapsed_seconds':time.monotonic()-began,'files':done,'total_bytes':sum(x['bytes'] for x in done),'checkpoint':str(checkpoint),'gpu_inference_verified':False}
    write(BASE/'WEIGHTS_READY.json',ready);write(BASE/'DOWNLOAD_STATUS.json',ready)
    print(json.dumps({k:v for k,v in ready.items() if k!='files'},indent=2))
if __name__=='__main__':
    try:main()
    except BaseException as e:
        write(BASE/'DOWNLOAD_FAULT.json',{'status':'STOPPED','checked_at_utc':stamp(),'error_type':type(e).__name__,'error':str(e).split('https:')[0][:500]});raise

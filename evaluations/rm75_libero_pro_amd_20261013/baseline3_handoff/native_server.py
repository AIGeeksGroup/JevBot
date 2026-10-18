"""Start/inspect/stop only this runtime's unchanged upstream native server."""
import argparse,os,sys,json,socket,subprocess,datetime
from pathlib import Path
from common import limit_threads,read,write,sha,verify_runtime,MODEL
from process_control import identity,active
limit_threads()
def start(root,budget_gib=80.):
    verify_runtime(root);contract=read(root/'SERVER_CONTRACT.json');checkpoint=Path(contract['checkpoint'])
    if Path(sys.executable).absolute()!=Path(contract['model_python']).absolute():raise RuntimeError('Run this command with the recorded model Python')
    if sha(Path(contract['environment_freeze_file']))!=contract['environment_sha256']:raise RuntimeError('Environment freeze changed')
    from weights import verify_files
    weights=verify_files(checkpoint,full_hash=False)
    if sha(checkpoint/'serve_decide.py')!=contract['official_server_sha256']:raise RuntimeError('Official server source changed')
    record=Path(contract['identity_file'])
    if record.exists() and active(read(record)):raise RuntimeError('Owned native server already active; do not start twice')
    with socket.socket() as sock:
        sock.settimeout(1)
        if sock.connect_ex(('127.0.0.1',8003))==0:raise RuntimeError('Port 8003 is already occupied; preserve the other service')
    from resource_gate import gpu_gate
    gpu=gpu_gate(sum(x['size'] for x in weights['files'] if x['name'].endswith('.safetensors')))
    import torch,vllm,transformers
    if vllm.__version__.split('+')[0]!='0.32.0' or transformers.__version__!='5.17.0':raise RuntimeError('Wrong backend version')
    if (contract['backend']=='amd')!=(torch.version.hip is not None):raise RuntimeError('GPU backend differs from recorded environment')
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    if not all('logprob_token_ids' in cls.model_fields for cls in [CompletionRequest,ChatCompletionRequest]):raise RuntimeError('Native readout feature missing')
    if not 0<budget_gib<=80:raise RuntimeError('GPU budget must be positive and at most 80 GiB; no whole-MI325X allocation')
    budget=min(budget_gib*2**30,.92*gpu['gpu_total_bytes'])
    if gpu['gpu_free_bytes']<budget+2**30:raise RuntimeError('Insufficient currently free GPU memory for declared model budget; do not stop other jobs')
    fraction=budget/gpu['gpu_total_bytes']
    argv=[sys.executable,'-u',str(checkpoint/'serve_decide.py'),'--model',str(checkpoint),'--served-model-name',MODEL,
        '--enable-lora','--max-lora-rank','32','--lora-modules','jev-decision='+str(checkpoint/'adapter_vllm'),
        '--logprobs-mode','processed_logprobs','--max-model-len','32768','--enable-prefix-caching','--mamba-cache-mode','align',
        '--limit-mm-per-prompt','{"image": 8}','--max-num-seqs','8','--trust-request-chat-template',
        '--host','127.0.0.1','--port','8003','--seed','0','--dtype','bfloat16','--gpu-memory-utilization',str(fraction)]
    logs=root/'native_logs';logs.mkdir(exist_ok=True)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    if record.exists():write(logs/('prior_identity_'+stamp+'.json'),read(record))
    log_path=logs/('native_'+stamp+'.log')
    with log_path.open('xb',buffering=0) as log:
        process=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    value=identity(process.pid)
    value.update(checkpoint=str(checkpoint),official_server_sha256=contract['official_server_sha256'],environment_sha256=contract['environment_sha256'],native_smoke_passed=False,log_path=str(log_path),gpu=gpu,gpu_budget_bytes=int(budget),weight_manifest_sha256=contract['weight_manifest_sha256'],started_beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat())
    write(record,value);return value
def stop(root):
    import signal,time
    for name in ['formal_queue_identity.json','active_worker.json']:
        p=root/name
        if p.exists() and 'pid' in read(p) and active(read(p)):raise RuntimeError('Stop the owned campaign/worker first; model service still in use')
    d=read(Path(read(root/'SERVER_CONTRACT.json')['identity_file']))
    if not active(d):return {'status':'ALREADY_STOPPED'}
    current=identity(d['pid'])
    if current['argv']!=d['argv'] or os.getpgid(d['pid'])!=d['pid']:raise RuntimeError('Server identity differs; no signal sent')
    os.killpg(d['pid'],signal.SIGTERM)
    deadline=time.monotonic()+30
    while active(d) and time.monotonic()<deadline:time.sleep(.25)
    if active(d):raise RuntimeError('Server did not finish SIGTERM; inspect manually, no broad kill')
    return {'status':'OWNED_SERVER_STOPPED','pid':d['pid']}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('mode',choices=['start','status','stop']);p.add_argument('--gpu-budget-gib',type=float,default=float(os.environ.get('BASELINE3_GPU_BUDGET_GIB','80')));a=p.parse_args();root=Path(a.root).resolve()
    if a.mode=='start':result=start(root,a.gpu_budget_gib)
    elif a.mode=='stop':result=stop(root)
    else:
        f=Path(read(root/'SERVER_CONTRACT.json')['identity_file']);result=read(f) if f.exists() else {};result['active']=active(result) if result else False
    print(json.dumps(result,indent=2))

"""Official text/RGB request acceptance on this machine; no scoring or physics."""
import argparse,json,hashlib,urllib.request,urllib.error,datetime,concurrent.futures
from pathlib import Path
from common import read,write,verify_runtime,sha,MODEL,REVISION,limit_threads
from client_contract import choice_payload,validate_choice
from process_control import active,identity
limit_threads()
def smoke(root):
    source=verify_runtime(root);contract=read(root/'SERVER_CONTRACT.json');service=read(contract['identity_file'])
    if not active(service) or identity(service['pid'])['argv']!=service['argv']:raise RuntimeError('Native server identity missing')
    if service.get('native_smoke_passed'):raise RuntimeError('Already passed; inspect existing evidence instead of duplicating calls')
    if service['environment_sha256']!=contract['environment_sha256'] or sha(Path(contract['checkpoint'])/'serve_decide.py')!=contract['official_server_sha256']:raise RuntimeError('Wrong native source/environment')
    parent=root/'native_smoke';parent.mkdir(exist_ok=True)
    folder=parent/(str(service['pid'])+'_'+str(service['start_ticks']));folder.mkdir(exist_ok=False)
    def fetch(path,payload=None,number=None):
        data=None if payload is None else json.dumps(payload,ensure_ascii=False,allow_nan=False).encode()
        if data is not None:(folder/f'request_{number}.json').write_bytes(data)
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(urllib.request.Request('http://127.0.0.1:8003'+path,data=data,headers={'Content-Type':'application/json'}),timeout=300) as response:raw=response.read()
        except urllib.error.HTTPError as error:
            (folder/f'http_fault_{number}.txt').write_bytes(error.read());raise
        if number is not None:(folder/f'response_{number}.json').write_bytes(raw)
        return json.loads(raw)
    models=fetch('/v1/models');info=fetch('/v1/decide/info')
    if not {MODEL,'jev-decision'}<={x['id'] for x in models['data']}:raise RuntimeError('Base/LoRA served model missing')
    if info.get('protocol')!='jev27-bare-v1' or info.get('native_choice_options')!=16:raise RuntimeError('Wrong upstream native protocol')
    interface=root/'interface_all80/task_26';png=(interface/'initial_camera_0.png').read_bytes();state=read(interface/'initial_policy_state.json')
    payloads=[choice_payload('A robot holds a bowl above a plate and has not released it.','Is placement already complete?',['Continue.','Complete.'])]
    payloads += [choice_payload(state,'Where is the visible bowl relative to the black robot cross in the top panel?',['Left.','Right.','Approximately aligned.'],png) for _ in range(4)]
    responses=[None]*5
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(fetch,'/v1/decide',payload,n):n for n,payload in enumerate(payloads)}
        for future in concurrent.futures.as_completed(futures):
            n=futures[future];responses[n]=future.result();validate_choice(responses[n],payloads[n])
    result=dict(status='PASS',model=MODEL,revision=REVISION,source_manifest_sha256=source,native_protocol=info,actual_scene_png_sha256=hashlib.sha256(png).hexdigest(),responses=responses,native_model_requests=sum(x['num_model_requests'] for x in responses),additional_physics_steps=0,external_api_cost_usd=0,accuracy_claim=False,completed_beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat())
    write(root/'NATIVE_SMOKE_PASS.json',result)
    write(folder/'PASS.json',result)
    service.update(native_smoke_passed=True,native_smoke_source_manifest_sha256=source,native_smoke_receipt_sha256=sha(root/'NATIVE_SMOKE_PASS.json'))
    write(contract['identity_file'],service);return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();print(json.dumps(smoke(Path(a.root).resolve()),indent=2))

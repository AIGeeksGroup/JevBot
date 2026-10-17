"""One non-scored native RGB call; keep first-load/compile time out of episodes."""
import argparse,base64,http.client,json,time,hashlib
from pathlib import Path
from common import limit_threads,read,write,verify_runtime,REVISION
limit_threads()
def run(root):
    from policy import questions
    from local_client import validate_response
    folder=root/'interface_acceptance/task_000_init_00'
    image=(folder/'initial_camera_0.png').read_bytes()
    payload={'revision':REVISION,'state':read(folder/'initial_policy_state.json'),'questions':questions(),'images':['data:image/png;base64,'+base64.b64encode(image).decode()]}
    began=time.monotonic();connection=http.client.HTTPConnection('127.0.0.1',8904,timeout=1800)
    try:
        connection.request('POST','/v1/systemone',json.dumps(payload).encode(),{'Content-Type':'application/json'})
        response=connection.getresponse();raw=response.read(2000001)
        write(root/'MODEL_WARMUP_RAW.json',{'http_status':response.status,'body_base64':base64.b64encode(raw).decode(),'diagnostic_only':True})
        if response.status!=200 or len(raw)>2000000:raise RuntimeError('Native warmup HTTP failure')
        data=json.loads(raw);validate_response(data,payload['questions'])
        if data['runtime']['source_manifest_sha256']!=verify_runtime(root) or data['runtime']['image_png_sha256']!=[hashlib.sha256(image).hexdigest()]:raise RuntimeError('Native RGB warmup receipt mismatch')
        v={'status':'PASS','wall_seconds':time.monotonic()-began,'response':data,'diagnostic_only':True,'additional_environment_steps':0,'source_manifest_sha256':verify_runtime(root)}
        write(root/'MODEL_WARMUP_PASS.json',v);return v
    finally:connection.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();print(json.dumps(run(Path(a.root).resolve()),indent=2))

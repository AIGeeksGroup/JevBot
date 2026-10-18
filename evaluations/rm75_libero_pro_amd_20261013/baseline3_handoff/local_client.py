"""Visual questions through unchanged native /v1/decide, with async I/O.

One simulator worker; at most eight in-flight native requests, one event loop.
No provider, key, retry, response cache, scripted action, or System2 fallback.
"""
import asyncio
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import time

from common import MODEL,REVISION,read,sha,append
from client_contract import choice_payload,validate_choice

class ModelFault(RuntimeError):pass


def finite(value):
    if isinstance(value,float) and not math.isfinite(value):raise ModelFault('Non-finite JSON')
    if isinstance(value,dict):
        for part in value.values():finite(part)
    if isinstance(value,list):
        for part in value:finite(part)


def verify_server(root,*,check_weights=False):
    contract=read(root/'SERVER_CONTRACT.json');identity_file=Path(contract['identity_file'])
    service=read(identity_file)
    pid=service['pid'];stat=Path('/proc')/str(pid)/'stat'
    if not stat.exists() or stat.read_text().rsplit(')',1)[1].split()[19]!=str(service['start_ticks']):
        raise ModelFault('Native model server exited or its PID was reused')
    argv=[s.decode() for s in stat.with_name('cmdline').read_bytes().split(b'\0') if s]
    if argv != service['argv']:raise ModelFault('Native server command changed')
    if service['checkpoint']!=contract['checkpoint'] or service['official_server_sha256']!=contract['official_server_sha256']:
        raise ModelFault('Native checkpoint/server identity mismatch')
    if sha(Path(contract['checkpoint'])/'serve_decide.py')!=contract['official_server_sha256']:
        raise ModelFault('Pinned official server source changed')
    if service['environment_sha256']!=contract['environment_sha256']:
        raise ModelFault('Native environment freeze differs')
    if not service.get('native_smoke_passed'):raise ModelFault('Official native inference has not passed its smoke test')
    if contract.get('environment_freeze_file') and sha(Path(contract['environment_freeze_file']))!=contract['environment_sha256']:
        raise ModelFault('Recorded model environment freeze changed')
    from weights import verify_files
    if check_weights and contract.get('weight_manifest_sha256'):
        verify_files(Path(contract['checkpoint']),full_hash=False)
    return service


def validate_response(data,questions):
    finite(data)
    if data.get('model')!=MODEL or list(data.get('answers',{}))!=list(questions):
        raise ModelFault('Model or ordered question fields changed')
    components=data.get('native_responses',{})
    if list(components)!=list(questions):raise ModelFault('Missing native response receipts')
    for key,q in questions.items():
        labels=list(q['criteria']);options=[label+': '+q['criteria'][label] for label in labels]
        result=validate_choice(components[key],{'options':options})
        answer=data['answers'][key]
        if list(answer['probabilities'])!=labels:raise ModelFault('Option order changed')
        if answer['choice']!=labels[result['choice_index']] or list(answer['probabilities'].values())!=result['probabilities']:
            raise ModelFault('Robot action differs from native argmax')
    return data


class LocalClient:
    def __init__(self,log_path,max_requests,transport=None,manifest_sha=None):
        if transport is not None:raise ValueError('Production B3 client does not accept a fake model transport')
        self.root=Path(os.environ['BASELINE2_ROOT']).resolve();self.log_path=Path(log_path)
        verify_server(self.root,check_weights=True)
        self.max_requests=max_requests;self.manifest_sha=manifest_sha
        self.requests=self.native_requests=self.tokens=self.output_tokens=self.question_count=0
        self.wall=self.native_elapsed_sum=self.native_critical_path=0.
        self.loop=asyncio.new_event_loop();self.http=None

    async def _decide(self,state,questions,image_png):
        import httpx
        if self.http is None:self.http=httpx.AsyncClient(timeout=300,trust_env=False,limits=httpx.Limits(max_connections=8,max_keepalive_connections=8))
        contract=read(self.root/'SERVER_CONTRACT.json');endpoint=contract['endpoint']
        if endpoint!='http://127.0.0.1:8003/v1/decide':raise ModelFault('Only the pinned loopback endpoint is allowed')
        async def one(key,q):
            labels=list(q['criteria']);options=[label+': '+q['criteria'][label] for label in labels]
            payload=choice_payload(state,q['instructions'],options,image_png)
            body=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode()
            started=time.monotonic();response=await self.http.post(endpoint,content=body,headers={'Content-Type':'application/json'})
            raw=response.content
            receipt=dict(question=key,http_status=response.status_code,request_body_sha256=hashlib.sha256(body).hexdigest(),
                         rpc_wall_seconds=time.monotonic()-started)
            # Persist each return before parsing so partial groups and malformed
            # JSON remain diagnosable without issuing replacement requests.
            append(self.log_path.with_name('native_raw_responses.jsonl'),dict(
                group_index=self.requests,**receipt,raw_response=raw.decode(errors='replace')))
            if response.status_code!=200:
                receipt['raw_response']=raw.decode(errors='replace');append(self.root/'native_http_faults.jsonl',receipt)
                raise ModelFault('Native model HTTP '+str(response.status_code)+': '+raw.decode(errors='replace')[:1500])
            data=json.loads(raw);result=validate_choice(data,payload)
            receipt['response']=data
            return key,dict(type='choice',choice=labels[result['choice_index']],confidence=max(result['probabilities']),
                            probabilities=dict(zip(labels,result['probabilities']))),receipt
        rows=await asyncio.gather(*(one(k,q) for k,q in questions.items()),return_exceptions=True)
        failures=[r for r in rows if isinstance(r,BaseException)]
        if failures:raise ModelFault('; '.join(type(e).__name__+': '+str(e) for e in failures))
        return rows

    def decide(self,state,questions,images):
        if self.requests>=self.max_requests:raise ModelFault('Declared request-group limit exceeded')
        if len(questions)>8 or not questions:raise ModelFault('Native multimodal LoRA batch must remain <=8')
        if len(images)!=1:raise ModelFault('Frozen B3 observation has exactly one actual RGB composite PNG')
        finite(state);finite(questions);verify_server(self.root)
        png=base64.b64decode(images[0].split(',',1)[1],validate=True)
        image_sha=hashlib.sha256(png).hexdigest();self.requests+=1;started=time.monotonic()
        event=dict(request_index=self.requests,transport='loopback_native_model',cache_hit=False,status='STARTED',
                   request={'state':state,'questions':questions,'images':[{'png_sha256':image_sha}]})
        try:
            rows=self.loop.run_until_complete(self._decide(state,questions,png));verify_server(self.root)
            data=dict(model=MODEL,answers={k:a for k,a,r in rows},native_responses={k:r['response'] for k,a,r in rows},
                native_receipts={k:{n:v for n,v in r.items() if n!='response'} for k,a,r in rows})
            native=list(data['native_responses'].values())
            data['usage']=dict(input_tokens=sum(r['usage']['prompt_tokens'] for r in native),output_tokens=sum(r['usage']['completion_tokens'] for r in native))
            data['runtime']=dict(revision=REVISION,source_manifest_sha256=self.manifest_sha,image_png_sha256=[image_sha],
                native_http_requests=len(native),native_model_requests=sum(r['num_model_requests'] for r in native),
                native_elapsed_sum_seconds=sum(r['elapsed_seconds'] for r in native),native_critical_path_seconds=max(r['elapsed_seconds'] for r in native),
                attention='official_vllm_qwen3_5_hybrid',thinking='off',quantization=None,cpu_threads=1)
            validate_response(data,questions);event.update(response=data,status='PASS')
            self.native_requests+=len(native);self.tokens+=data['usage']['input_tokens'];self.output_tokens+=data['usage']['output_tokens'];self.question_count+=len(questions)
            self.native_elapsed_sum+=data['runtime']['native_elapsed_sum_seconds'];self.native_critical_path+=data['runtime']['native_critical_path_seconds']
            return data
        except BaseException as e:
            event.update(status='INFRASTRUCTURE_FAULT',error_type=type(e).__name__,error=str(e),fault_request_with_images=dict(state=state,questions=questions,images=images))
            raise
        finally:
            elapsed=time.monotonic()-started;self.wall+=elapsed;event['rpc_wall_seconds']=elapsed;append(self.log_path,event)

    def summary(self):
        return dict(model=MODEL,revision=REVISION,logical_requests=self.requests,native_http_requests=self.native_requests,
            question_count=self.question_count,input_tokens=self.tokens,output_tokens=self.output_tokens,rpc_wall_seconds=self.wall,
            native_elapsed_sum_seconds=self.native_elapsed_sum,native_critical_path_seconds=self.native_critical_path,
            cache_hits=0,automatic_retries=0,external_api_requests=0,api_cost_usd=0.)

    def close(self):
        if self.http is not None:self.loop.run_until_complete(self.http.aclose())
        self.loop.close()

"""Loopback-only native model client; no API key, provider, retries or cache."""
import base64,hashlib,http.client,json,math,time
from common import MODEL,REVISION,append
class ModelFault(RuntimeError):pass
def finite(v):
    if isinstance(v,float) and not math.isfinite(v):raise ModelFault('Nonfinite JSON')
    if isinstance(v,dict):
        for x in v.values():finite(x)
    if isinstance(v,list):
        for x in v:finite(x)
def validate_response(data,qs):
    if not isinstance(data,dict) or data.get('model')!=MODEL:raise ModelFault('Wrong model label')
    finite(data)
    if set(data.get('answers',{}))!=set(qs):raise ModelFault('Question mismatch')
    for name,q in qs.items():
        a=data['answers'][name];p=a.get('probabilities')
        if a.get('type')!='choice' or not isinstance(p,dict) or set(p)!=set(q['criteria']):raise ModelFault('Option mismatch')
        if any(type(v) not in (int,float) or not 0<=v<=1 for v in p.values()) or abs(math.fsum(p.values())-1)>1e-5:raise ModelFault('Probability normalization failure')
        c=a.get('choice')
        if c not in p or p[c]<max(p.values())-1e-7:raise ModelFault('Invalid selected option')
        confidence=a.get('confidence')
        if type(confidence) not in (int,float) or not 0<=confidence<=1:raise ModelFault('Invalid confidence')
    u=data.get('usage',{});m=data.get('runtime',{})
    if type(u.get('input_tokens')) is not int or u['input_tokens']<0 or u.get('output_tokens')!=0:raise ModelFault('Invalid native token accounting')
    if m.get('revision')!=REVISION or m.get('attention')!='noncausal_full_attention' or m.get('quantization') is not None:raise ModelFault('Runtime identity/attention drift')
    if m.get('cpu_threads')!=1 or type(m.get('forward_batches')) is not int or m['forward_batches']<1:raise ModelFault('Invalid forward/thread receipt')
class LocalClient:
    def __init__(self,log_path,max_requests,transport=None,manifest_sha=None):
        self.log_path=log_path;self.max_requests=max_requests;self.transport=transport
        self.manifest_sha=manifest_sha
        self.requests=self.tokens=self.forward_batches=self.question_count=0;self.wall=0.;self.model_wall=0.
    def decide(self,state,questions,images):
        if self.requests>=self.max_requests:raise ModelFault('Request guard exceeded; infrastructure fault, not model score')
        finite(state);finite(questions)
        if not images or any(not isinstance(x,str) or not x.startswith('data:image/png;base64,') for x in images):raise ModelFault('Actual RGB image required')
        payload={'revision':REVISION,'state':state,'questions':questions,'images':images}
        image_hashes=[hashlib.sha256(base64.b64decode(x.split(',',1)[1],validate=True)).hexdigest() for x in images]
        receipt_request={**payload,'images':[{'png_sha256':h} for h in image_hashes]}
        self.requests+=1;began=time.monotonic();event={'request_index':self.requests,'request':receipt_request,'status':'STARTED','cache_hit':False,'transport':'offline_fixture' if self.transport else 'loopback_native_model'}
        raw=None
        try:
            if self.transport:data=self.transport(payload)
            else:
                connection=http.client.HTTPConnection('127.0.0.1',8904,timeout=300)
                try:
                    connection.request('POST','/v1/systemone',json.dumps(payload,allow_nan=False).encode(),{'Content-Type':'application/json'})
                    response=connection.getresponse();raw=response.read(2_000_001)
                    if response.status!=200 or len(raw)>2_000_000:raise ModelFault('Local model HTTP failure '+str(response.status))
                    data=json.loads(raw)
                finally:connection.close()
            event['response']=data;validate_response(data,questions)
            if self.manifest_sha and data['runtime'].get('source_manifest_sha256')!=self.manifest_sha:raise ModelFault('Source manifest drift')
            if data['runtime'].get('image_png_sha256')!=image_hashes:raise ModelFault('Model image receipt mismatch')
            self.tokens+=data['usage']['input_tokens'];self.forward_batches+=data['runtime']['forward_batches'];self.question_count+=len(questions);self.model_wall+=data['runtime']['model_wall_seconds']
            event['status']='PASS';return data
        except Exception as e:
            event.update(status='INFRASTRUCTURE_FAULT',error_type=type(e).__name__,error=str(e))
            event['fault_request_with_images']=payload
            if raw is not None:event['raw_response_base64']=base64.b64encode(raw).decode()
            raise ModelFault(str(e)) from e
        finally:
            elapsed=time.monotonic()-began;self.wall+=elapsed;event['rpc_wall_seconds']=elapsed
            if self.log_path:append(self.log_path,event)
    def summary(self):
        return {'model':MODEL,'revision':REVISION,'logical_requests':self.requests,'question_count':self.question_count,'forward_batches':self.forward_batches,'input_tokens':self.tokens,'output_tokens':0,'rpc_wall_seconds':self.wall,'model_wall_seconds':self.model_wall,'cache_hits':0,'automatic_retries':0,'external_api_requests':0,'api_cost_usd':0.}
    def close(self):pass

"""Persistent native BF16 model, one request at a time, loopback-only."""
import argparse,base64,json,math,sys,time,traceback
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
from common import MODEL,REVISION,REPO,limit_threads,read,write,sha,verify_runtime
limit_threads()
import os
os.environ.update(TORCHINDUCTOR_COMPILE_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--checkpoint',required=True)
    args=p.parse_args();root=Path(args.root).resolve();checkpoint=Path(args.checkpoint).resolve()
    runtime_sha=verify_runtime(root);protocol=read(root/'FROZEN_PROTOCOL.json')
    from resource_gate import gpu_gate
    meta=read(root/'model_files_metadata.json')
    weight_bytes=sum(x['size'] for x in meta['siblings'] if x['rfilename'].endswith('.safetensors'))
    resources=gpu_gate(weight_bytes)
    # Verify pinned bytes before importing the native runtime. No remote code
    # is executed during download and no causal substitute is permitted.
    import hashlib
    for entry in meta['siblings']:
        path=checkpoint/entry['rfilename']
        if path.stat().st_size!=entry['size']:raise RuntimeError('Model file size changed: '+path.name)
        h=hashlib.sha256() if entry.get('lfs') else hashlib.sha1()
        if not entry.get('lfs'):h.update(f'blob {entry["size"]}\0'.encode())
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        if h.hexdigest()!=(entry['lfs']['sha256'] if entry.get('lfs') else entry['blobId']):raise RuntimeError('Model content changed: '+path.name)
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    sys.path.insert(0,str(checkpoint))
    from matilda_decision_runtime import DecisionModel,system_one
    load_began=time.monotonic()
    model=DecisionModel(checkpoint,device='cuda:0',dtype=torch.bfloat16,cpu_threads=1,max_image_pixels=1638400)
    if model.attention_mode!='noncausal_full_attention':raise RuntimeError('Native noncausal attention required')
    if model.readout.weight.dtype!=torch.float32:raise RuntimeError('Native FP32 readout required')
    if next(model.backbone.parameters()).dtype!=torch.bfloat16:raise RuntimeError('BF16 backbone required')
    torch.cuda.synchronize()
    status={'status':'MODEL_LOADED_NOT_SMOKE_ACCEPTED','model':MODEL,'repo':REPO,'revision':REVISION,'source_manifest_sha256':runtime_sha,'attention':model.attention_mode,'quantization':None,'cpu_threads':torch.get_num_threads(),'interop_threads':torch.get_num_interop_threads(),'batch_size':protocol['model_batch_size'],'token_budget':131072,'max_tokens':131072,'model_load_wall_seconds':time.monotonic()-load_began,**resources}
    write(root/'MODEL_SERVICE_LOADED.json',status)
    counters={'forwards':0}
    def counted(_module,_args,_output):counters['forwards']+=1
    model.register_forward_hook(counted)
    fault=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,code,data):
            content=json.dumps(data,allow_nan=False).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(content)));self.end_headers();self.wfile.write(content)
        def do_GET(self):
            if self.path!='/health':self.send(404,{});return
            self.send(503 if fault else 200,{**status,'status':'FAULT_STOPPED' if fault else 'READY','fault':fault,'allocated_gpu_bytes':torch.cuda.memory_allocated(),'reserved_gpu_bytes':torch.cuda.memory_reserved()})
        def do_POST(self):
            if self.path!='/v1/systemone':self.send(404,{});return
            if fault:self.send(503,{'error':'Prior model fault requires diagnosis'});return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=8_000_000:raise ValueError('Bounded JSON body required')
                request=json.loads(self.rfile.read(size))
                if request.get('revision')!=REVISION:raise ValueError('Wrong pinned model revision')
                images=request['images']
                if not isinstance(images,list) or not 1<=len(images)<=2 or any(not isinstance(x,str) or not x.startswith('data:image/png;base64,') for x in images):raise ValueError('Only inline actual PNG observations allowed; external image URLs/paths rejected')
                qs=request['questions']
                if not isinstance(qs,dict) or not 1<=len(qs)<=8:raise ValueError('1..8 questions required')
                for q in qs.values():
                    if q.get('type')!='choice' or not isinstance(q.get('criteria'),dict) or not 2<=len(q['criteria'])<=255:raise ValueError('Invalid native Choice')
                began=time.monotonic();count_before=counters['forwards'];torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
                data=system_one(model,state=request['state'],questions=qs,images=images,batch_size=protocol['model_batch_size'],token_budget=131072,max_tokens=131072)
                torch.cuda.synchronize();elapsed=time.monotonic()-began
                data['runtime']={k:status[k] for k in ['revision','source_manifest_sha256','attention','quantization','cpu_threads']}
                data['runtime'].update(model_wall_seconds=elapsed,forward_batches=counters['forwards']-count_before,question_count=len(qs),peak_allocated_gpu_bytes=torch.cuda.max_memory_allocated(),image_png_sha256=[hashlib.sha256(base64.b64decode(x.split(',',1)[1],validate=True)).hexdigest() for x in images])
                from local_client import validate_response
                validate_response(data,qs)
                self.send(200,data)
            except Exception as e:
                fault.append({'error_type':type(e).__name__,'error':str(e)});write(root/'MODEL_SERVICE_FAULT.json',{'fault':fault,'source_manifest_sha256':runtime_sha,'traceback':traceback.format_exc()})
                self.send(503,{'error':'Model service stopped accepting inference; inspect MODEL_SERVICE_FAULT.json'})
    HTTPServer(('127.0.0.1',8904),Handler).serve_forever()
if __name__=='__main__':main()

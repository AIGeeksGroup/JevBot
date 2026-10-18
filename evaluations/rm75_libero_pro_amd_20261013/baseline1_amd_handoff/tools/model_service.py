"""One-device native FP4 service with strict replies and bounded numerical evidence."""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from handoff_common import limit_threads, write, identity, sha
from b1_runtime_contract import validate_distribution,verify_weight_receipt
limit_threads()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--backend',choices=('portable','reference'),default='reference')
    p.add_argument('--port',type=int,default=8899);p.add_argument('--identity-file',required=True)
    p.add_argument('--diagnostic-cuda',action='store_true',help='NVIDIA numerical diagnosis only; never attach for AMD formal scoring')
    args=p.parse_args()
    import torch
    if not torch.cuda.is_available() or (not torch.version.hip and not args.diagnostic_cuda):
        raise RuntimeError('This target profile requires a visible AMD GPU and a ROCm PyTorch wheel')
    if torch.cuda.device_count()!=1:raise RuntimeError('Expose exactly the idle GPU using ROCR_VISIBLE_DEVICES')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    checkpoint=Path(args.checkpoint).resolve();sys.path.insert(0,str(checkpoint))
    verify_weight_receipt(checkpoint)
    from jev_fp4 import FP4DecisionModel
    from kev.model import MAX_OPTIONS
    model=FP4DecisionModel(checkpoint,device='cuda:0',backend=args.backend,cpu_threads=1)
    versions={}
    for name in ('torch','transformers','accelerate','safetensors','einops','numpy','triton',
                 'pytorch-triton-rocm','fla-core','flash-linear-attention','causal-conv1d'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    def callable_profile(value):
        if value is None or isinstance(value,(bool,int,float,str)):return value
        result=dict(module=getattr(value,'__module__',None),name=getattr(value,'__qualname__',type(value).__qualname__))
        try:
            file=Path(inspect.getfile(value)).resolve()
            result.update(source_sha256=sha(file))
        except (OSError,TypeError):result['source_sha256']=None
        return result
    qwen=sys.modules['transformers.models.qwen3_5.modeling_qwen3_5']
    symbols=('is_fast_path_available','causal_conv1d_fn','causal_conv1d_update','chunk_gated_delta_rule',
             'fused_recurrent_gated_delta_rule','torch_chunk_gated_delta_rule','torch_recurrent_gated_delta_rule')
    selected=dict(module_symbols={name:callable_profile(getattr(qwen,name,None)) for name in symbols},instances={})
    for name,module in model.backbone.named_modules():
        kind=type(module).__name__
        if 'DeltaNet' in kind and kind not in selected['instances']:
            selected['instances'][kind]=dict(example_module=name,callables={key:callable_profile(getattr(module,key,None)) for key in symbols})
    modules={}
    for name in ('jev_fp4','kev.model','transformers.models.qwen3_5.modeling_qwen3_5'):
        module=sys.modules[name];file=Path(inspect.getfile(module)).resolve()
        modules[name]=dict(path=str(file),sha256=sha(file))
    runtime=dict(python=sys.version,platform=platform.platform(),packages=versions,source_modules=modules,selected_kernel_profile=selected,
                 device_properties=str(torch.cuda.get_device_properties(0)),
                 bf16_reduced_precision_reduction=str(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
                 fp16_reduced_precision_reduction=str(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
                 matmul_precision=torch.get_float32_matmul_precision(),max_options=MAX_OPTIONS,
                 cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                 sdp_enabled={name:getattr(torch.backends.cuda,name)() for name in
                     ('flash_sdp_enabled','mem_efficient_sdp_enabled','math_sdp_enabled','cudnn_sdp_enabled')},
                 calibration_temperature=float(model.temperature),native_predict_batch_size=8)
    runtime['weight_verification_sha256']=sha(checkpoint/'WEIGHT_VERIFICATION.json')
    lock=threading.Lock()
    service=dict(identity(os.getpid()),argv=[part.decode() for part in Path('/proc/self/cmdline').read_bytes().split(b'\0') if part],
                 checkpoint=str(checkpoint),backend=args.backend,torch=torch.__version__,hip=torch.version.hip,
                 device=torch.cuda.get_device_name(0),runtime=runtime,diagnostic_only=args.diagnostic_cuda)
    service['runtime_fingerprint']=hashlib.sha256(json.dumps(runtime,sort_keys=True).encode()).hexdigest()
    write(args.identity_file,service)
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*a):pass
        def send(self,code,obj):
            data=json.dumps(obj,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)))
            self.end_headers();self.wfile.write(data)
        def do_GET(self):
            if self.path!='/health':self.send(404,{'error':'not found'});return
            self.send(200,dict(ok=True,model='matilda-jev-fp4',temp=model.temperature,backend=args.backend,
                      device=service['device'],runtime_fingerprint=service['runtime_fingerprint'],
                      allocated_mib=torch.cuda.memory_allocated(0)/2**20,reserved_mib=torch.cuda.memory_reserved(0)/2**20))
        def do_POST(self):
            if self.path!='/decide':self.send(404,{'error':'not found'});return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=2_000_000:raise ValueError('Request size outside declared guard')
                request=json.loads(self.rfile.read(size));questions=request['questions']
                if not isinstance(questions,dict) or not questions:raise ValueError('Non-empty ordered questions required')
                rows=[];keys=list(questions)
                for key in keys:
                    question=questions[key];criteria=question['criteria']
                    if not isinstance(criteria,dict) or not 1<=len(criteria)<=MAX_OPTIONS:
                        raise ValueError('Invalid choice criteria/count')
                    rows.append(dict(state=request['state'],question=dict(type='choice',instructions=question['instructions'],criteria=criteria)))
                diagnostics=[];input_runs=[];enabled=request.get('diagnostics') is True
                def capture(_module,inputs,output):
                    hidden=inputs[0].detach().float().contiguous().cpu()
                    diagnostics.append(dict(readout_input_shape=list(hidden.shape),
                        readout_input_float32_sha256=hashlib.sha256(hidden.numpy().tobytes()).hexdigest(),
                        readout_logits=output.detach().float().cpu().tolist()))
                def capture_inputs(_module,inputs,kwargs):
                    record={}
                    for name in ('input_ids','attention_mask','position_ids'):
                        value=kwargs.get(name)
                        if isinstance(value,torch.Tensor):
                            tensor=value.detach().contiguous().cpu()
                            record[name]=dict(shape=list(tensor.shape),dtype=str(tensor.dtype),
                                sha256=hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest())
                    input_runs.append(record)
                began=time.perf_counter()
                with lock:
                    hook=None;input_hook=None
                    try:
                        if enabled:
                            hook=model.readout.register_forward_hook(capture)
                            input_hook=model.backbone.register_forward_pre_hook(capture_inputs,with_kwargs=True)
                        probabilities=model.predict(rows)
                    finally:
                        if hook is not None:hook.remove()
                        if input_hook is not None:input_hook.remove()
                duration=time.perf_counter()-began
                if len(probabilities)!=len(keys):raise ValueError('Model reply row count changed')
                answers={key:validate_distribution(values,list(questions[key]['criteria'])) for key,values in zip(keys,probabilities)}
                reply=dict(answers=answers,n_questions=len(keys),seconds=round(duration,3))
                if enabled:reply['diagnostics']=dict(runtime=service,runs=diagnostics,input_runs=input_runs,policy_inference_unchanged=True)
                self.send(200,reply)
            except Exception as exc:
                print(json.dumps(dict(event='MODEL_REQUEST_FAULT',error=type(exc).__name__+': '+str(exc))),flush=True)
                traceback.print_exc()
                self.send(500,dict(error=type(exc).__name__+': '+str(exc)))
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(json.dumps(dict(status='MODEL_READY',**service)),flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:print(json.dumps(dict(status='MODEL_STOPPED_BY_OWNER')),flush=True)
    finally:server.server_close()

if __name__=='__main__':main()

"""One-device FP4 W4A16 service. Same native predict/argmax/confidence as source."""
import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from handoff_common import limit_threads, write, identity
limit_threads()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--backend',choices=('portable','reference'),default='reference')
    p.add_argument('--port',type=int,default=8899);p.add_argument('--identity-file',required=True)
    args=p.parse_args()
    import numpy as np
    import torch
    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError('This target profile requires a visible AMD GPU and a ROCm PyTorch wheel')
    if torch.cuda.device_count()!=1: raise RuntimeError('Expose exactly the idle GPU using ROCR_VISIBLE_DEVICES')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    checkpoint=Path(args.checkpoint).resolve();sys.path.insert(0,str(checkpoint))
    from jev_fp4 import FP4DecisionModel
    model=FP4DecisionModel(checkpoint,device='cuda:0',backend=args.backend,cpu_threads=1)
    lock=threading.Lock()
    service=dict(identity(os.getpid()),argv=[part.decode() for part in Path('/proc/self/cmdline').read_bytes().split(b'\0') if part],checkpoint=str(checkpoint),
                 backend=args.backend,torch=torch.__version__,hip=torch.version.hip,device=torch.cuda.get_device_name(0))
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
            self.send(200,{'ok':True,'model':'matilda-jev-fp4','temp':model.temperature,'backend':args.backend,
                          'device':service['device'],'allocated_mib':torch.cuda.memory_allocated(0)/2**20,
                          'reserved_mib':torch.cuda.memory_reserved(0)/2**20})
        def do_POST(self):
            if self.path!='/decide':self.send(404,{'error':'not found'});return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=2_000_000:raise ValueError('Request size outside declared guard')
                request=json.loads(self.rfile.read(size));keys=list(request['questions'])
                rows=[{'state':request['state'],'question':{'type':'choice',
                       'instructions':request['questions'][key]['instructions'],'criteria':request['questions'][key]['criteria']}} for key in keys]
                began=time.time()
                with lock: probabilities=model.predict(rows)
                duration=time.time()-began
                answers={}
                for key,values in zip(keys,probabilities):
                    labels=list(request['questions'][key]['criteria']);values=np.asarray(values[:len(labels)],dtype=float)
                    best=int(np.argmax(values));confidence=1. if len(labels)==1 else (values[best]-1./len(labels))/(1.-1./len(labels))
                    answers[key]={'choice':labels[best],'confidence':float(max(0.,min(1.,confidence))),
                                  'probabilities':{label:float(value) for label,value in zip(labels,values)}}
                self.send(200,{'answers':answers,'n_questions':len(keys),'seconds':round(duration,3)})
            except Exception as exc:self.send(500,{'error':type(exc).__name__+': '+str(exc)})
    print(json.dumps({'status':'MODEL_READY',**service}),flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()

if __name__=='__main__':main()


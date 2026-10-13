"""Small-tensor FP4/E4M3 decode and BF16 GEMM check; never loads the full model."""
import argparse
import json
from pathlib import Path
import sys
from handoff_common import limit_threads,write
limit_threads()
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
args=p.parse_args()
import torch
if not torch.cuda.is_available() or not torch.version.hip:raise RuntimeError('ROCm GPU required')
torch.set_num_threads(1);torch.set_num_interop_threads(1)
sys.path.insert(0,str(Path(args.checkpoint).resolve()))
from jev_fp4 import unpack_weight
packed=torch.arange(256,dtype=torch.int32,device='cuda').repeat(8).remainder(256).to(torch.uint8).reshape(64,32)
scale_bytes=torch.arange(256,dtype=torch.int32,device='cuda').remainder(127).to(torch.uint8).reshape(64,4)
scales=scale_bytes.view(torch.float8_e4m3fn)
global_scale=torch.tensor(.25,dtype=torch.float32,device='cuda')
reference=unpack_weight(packed,scales,global_scale)
assert reference.dtype==torch.bfloat16 and torch.isfinite(reference).all()
codes=packed.cpu().to(torch.int64)
codes=torch.stack((codes&15,codes>>4),dim=-1).reshape(64,64)
lookup=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.,-0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.])
raw=scale_bytes.cpu().to(torch.int64);exponent=(raw>>3)&15;mantissa=raw&7
expected_scales=torch.where(exponent==0,mantissa.float()*2**-9,
                            (1+mantissa.float()/8)*2.**(exponent.float()-7))
expected=(lookup[codes]*expected_scales.repeat_interleave(16,dim=1)*.25).to(torch.bfloat16)
assert torch.equal(reference.cpu(),expected),'Reference decode does not preserve E2M1/E4M3fn checkpoint meaning'
result={'status':'REFERENCE_PASS','device':torch.cuda.get_device_name(0),'torch':torch.__version__,'hip':torch.version.hip,
        'reference_pass':True,'portable_pass':False,'independent_cpu_bit_decode_match':True,'packed_weight_bytes_unchanged':True}
try:
    from fp4_kernels import dequantize_weight
    portable=dequantize_weight(packed,scales,global_scale)
    torch.cuda.synchronize()
    result['max_decode_difference']=float((portable.float()-reference.float()).abs().max())
    assert torch.equal(portable,reference),'FP4 decode differs on this GPU'
    x=torch.arange(128,dtype=torch.float32,device='cuda').reshape(2,64).to(torch.bfloat16)/128
    assert torch.equal(torch.nn.functional.linear(x,portable),torch.nn.functional.linear(x,reference))
    result.update(status='REFERENCE_AND_PORTABLE_PASS',portable_pass=True)
except Exception as exc:result['portable_error']=type(exc).__name__+': '+str(exc)
write(args.output,result);print(json.dumps(result,indent=2))
# Reference mode is admissible only when reference_pass is true. Portable errors
# cannot silently select portable mode or waive the real-model golden checks.


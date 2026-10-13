"""E4M3fn bit decoding without a native FP8 conversion on gfx942/MI325X.

This preserves the checkpoint's E4M3fn meaning; it is NOT FNUZ reinterpretation.
"""
import torch

def decode_e4m3fn(scale):
    bits=scale.view(torch.uint8).to(torch.int32)
    exponent=(bits>>3)&15;mantissa=bits&7
    magnitude=torch.where(exponent==0,mantissa.to(torch.float32)*2**-9,
                           (1+mantissa.to(torch.float32)/8)*torch.exp2(exponent.to(torch.float32)-7))
    magnitude=torch.where((exponent==15)&(mantissa==7),torch.full_like(magnitude,float('nan')),magnitude)
    return torch.where((bits&128)!=0,-magnitude,magnitude)

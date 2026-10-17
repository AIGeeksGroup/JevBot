"""Validate an existing accelerator environment; no model load or inference."""
import argparse,datetime,importlib.metadata,json
from pathlib import Path
from common import limit_threads,write
limit_threads()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--backend',choices=['nvidia','amd'],required=True);a=p.parse_args()
    wanted={'torch':'2.14.0','torchvision':'0.29.0','transformers':'5.17.0','flash-linear-attention':'0.5.2','fla-core':'0.5.2','safetensors':'0.8.0','pillow':'12.3.0','numpy':'2.5.3','mujoco':'3.3.2','robosuite':'1.4.0','PyOpenGL':'3.1.10','scipy':'1.18.1'}
    versions={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    for name,expected in wanted.items():
        actual=importlib.metadata.version(name)
        if actual.split('+')[0]!=expected:raise RuntimeError('Pinned dependency mismatch: '+name+' '+actual)
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('Visible BF16 GPU required')
    if a.backend=='amd':
        if torch.version.hip is None:raise RuntimeError('ROCm Torch required; CUDA wheels must not be used on AMD')
        if torch.__version__!='2.14.0+rocm7.2':raise RuntimeError('Pinned AMD Torch 2.14.0+rocm7.2 required')
        names={d.metadata['Name'].lower().replace('_','-') for d in importlib.metadata.distributions()}
        if not names.intersection({'pytorch-triton-rocm','triton-rocm'}):raise RuntimeError('Matching ROCm Triton distribution missing')
        if 'triton' in names:raise RuntimeError('Generic Triton distribution conflicts with ROCm Triton; use a clean environment')
    elif torch.version.hip is not None or torch.version.cuda!='13.0':raise RuntimeError('The tested NVIDIA environment uses CUDA 13.0 wheels')
    base=Path(a.base).resolve();base.mkdir(parents=True,exist_ok=True)
    properties=torch.cuda.get_device_properties(0)
    value={'status':'DEPENDENCIES_INSTALLED_GPU_SMOKE_PENDING','checked_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'versions':versions,'backend':a.backend,'torch_cuda':torch.version.cuda,'torch_hip':torch.version.hip,'gpu':torch.cuda.get_device_name(0),'gpu_architecture':getattr(properties,'gcnArchName',None),'gpu_total_bytes':properties.total_memory,'model_loaded':False,'native_kernel_smoke_passed':False}
    write(base/'MODEL_ENV_INSTALLED.json',value)
    print(json.dumps({k:v for k,v in value.items() if k!='versions'},indent=2))

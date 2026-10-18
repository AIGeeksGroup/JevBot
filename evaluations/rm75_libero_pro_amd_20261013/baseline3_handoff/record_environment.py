"""Record a separate CPU or native GPU environment, before model loading."""
import os,sys,argparse,subprocess,datetime,importlib.metadata as metadata
from pathlib import Path
from common import limit_threads,write,sha
limit_threads()
def record(base,kind,backend):
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if kind=='model':
        import vllm,transformers
        if vllm.__version__.split('+')[0]!='0.32.0' or transformers.__version__!='5.17.0':raise RuntimeError('Wrong pinned vLLM/Transformers version')
        if backend=='amd' and torch.version.hip is None:raise RuntimeError('ROCm required; reject CUDA/CPU Torch')
        if backend=='nvidia' and (torch.version.hip is not None or torch.version.cuda is None):raise RuntimeError('CUDA environment required')
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('Visible BF16 GPU required')
        gpu={'name':torch.cuda.get_device_name(0),'total_bytes':torch.cuda.get_device_properties(0).total_memory,'hip':torch.version.hip,'cuda':torch.version.cuda}
        if gpu['total_bytes']<72*2**30:raise RuntimeError('80GB-class or larger GPU required; no CPU/quantization fallback')
    else:
        if torch.version.cuda is not None or torch.version.hip is not None:raise RuntimeError('Use the isolated CPU Torch wheel in simulation environment')
        import mujoco,numpy,scipy,cv2,OpenGL
        if mujoco.__version__!='3.3.2' or numpy.__version__!='2.5.3':raise RuntimeError('Wrong simulation versions')
        gpu=None
    base.mkdir(parents=True,exist_ok=True);freeze=base/(kind+'.freeze.txt')
    content=subprocess.check_output([sys.executable,'-m','pip','freeze','--all'],text=True);freeze.write_text(content,encoding='utf-8')
    value=dict(status='ENVIRONMENT_RECORDED',kind=kind,backend=backend,python=str(Path(sys.executable).absolute()),python_version=sys.version,torch=torch.__version__,gpu=gpu,freeze_file=str(freeze),environment_sha256=sha(freeze),recorded_beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),installed_versions={d.metadata['Name']:d.version for d in metadata.distributions() if d.metadata.get('Name')})
    write(base/(kind.upper()+'_ENV.json'),value);return value
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);p.add_argument('--kind',choices=['cpu','model'],required=True);p.add_argument('--backend',choices=['amd','nvidia','cpu'],required=True);a=p.parse_args();print(__import__('json').dumps(record(Path(a.output_dir).resolve(),a.kind,a.backend),indent=2))

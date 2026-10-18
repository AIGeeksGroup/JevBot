"""Fail before imports or model loading when the required resources are absent."""
from pathlib import Path
GIB=2**30
def available_ram():
    native={x.split(':',1)[0]:x.split(':',1)[1].strip() for x in Path('/proc/meminfo').read_text().splitlines()}
    host=int(native['MemAvailable'].split()[0])*1024
    p=Path('/sys/fs/cgroup/memory.max')
    if p.exists() and p.read_text().strip()!='max':
        stat=p.with_name('memory.stat')
        values=dict(line.split() for line in stat.read_text().splitlines()) if stat.exists() else {}
        # Downloaded weights are file cache, not irreducible process memory.
        # Inactive file pages can be reclaimed by the cgroup under pressure.
        limit=int(p.read_text());free=limit-int(p.with_name('memory.current').read_text())
        host=min(host,limit,free+int(values.get('inactive_file','0')))
    return host
def simulation_gate():
    if available_ram()<3*GIB:raise RuntimeError('Simulation needs >=3 GiB currently available RAM; no-card 2 GiB mode is insufficient. No scene started.')
    p=Path('/sys/fs/cgroup/cpu.max')
    if p.exists():
        quota,period=p.read_text().split()
        if quota!='max' and int(quota)/int(period)<1:raise RuntimeError('Restore card-mode CPU resources before a complete simulation episode.')
def gpu_gate(weight_bytes):
    # Importing CUDA-enabled Torch is deferred until there is sufficient RAM.
    if available_ram()<weight_bytes+8*GIB:raise RuntimeError('Official loader stages BF16 weights in host RAM. Need weight bytes + 8 GiB available RAM, preferably >=80 GiB allocated host RAM. No model load attempted.')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Baseline3 requires a visible GPU; CPU/FP32 fallback is disabled.')
    free,total=torch.cuda.mem_get_info(0)
    if total<72*GIB or free<weight_bytes+10*GIB:raise RuntimeError('Official BF16 checkpoint requires an 80GB-class GPU with sufficient free VRAM. 24GB is refused before weight loading.')
    if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported by selected GPU')
    return {'gpu':torch.cuda.get_device_name(0),'gpu_total_bytes':total,'gpu_free_bytes':free,'host_available_bytes':available_ram(),'torch':torch.__version__,'cuda':torch.version.cuda,'hip':torch.version.hip}

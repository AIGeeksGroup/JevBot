"""Verify published weight hashes, then overlay the exact archived runtime files."""
import argparse
from pathlib import Path
import shutil
from handoff_common import read,sha,write
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--package',required=True)
args=p.parse_args();checkpoint=Path(args.checkpoint).resolve();package=Path(args.package).resolve()
expected=read(package/'shared/model_runtime/CHECKSUMS.json')
weights=[name for name in expected if name.endswith('.safetensors')]
assert len([name for name in weights if name.startswith('model-')])==11
for name in weights:
    assert sha(checkpoint/name)==expected[name],'Wrong or changed checkpoint shard: '+name
for src in (package/'shared/model_runtime').rglob('*'):
    if src.is_file():
        dst=checkpoint/src.relative_to(package/'shared/model_runtime');dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
# gfx942 supports a different native FP8 flavor; decode the original fn scale
# bytes explicitly rather than casting/reinterpreting them as FNUZ.
runtime=checkpoint/'jev_fp4.py';before_sha=sha(runtime);text=runtime.read_text(encoding='utf-8')
assert text.count('scale.float() * global_scale')==1
text=text.replace('scale.float() * global_scale','decode_e4m3fn(scale) * global_scale',1)
text=text.replace('import torch\n','import torch\nfrom handoff_fp4_scale_decode import decode_e4m3fn\n',1)
runtime.write_text(text,encoding='utf-8')
shutil.copy2(package/'tools/fp4_scale_decode.py',checkpoint/'handoff_fp4_scale_decode.py')
write(checkpoint/'AMD_RUNTIME_PATCH.json',{'format':'E4M3fn_bit_decode_v1','packed_weight_hashes_unchanged':True,
    'original_runtime_sha256':before_sha,'patched_runtime_sha256':sha(runtime),'native_fp8_cast_removed':True,
    'helper_sha256':sha(checkpoint/'handoff_fp4_scale_decode.py'),'target_gpu_execution_verified':False})
write(checkpoint/'WEIGHT_VERIFICATION.json',{'schema':1,'status':'PINNED_WEIGHT_HASHES_VERIFIED',
    'weights':{name:{'sha256':expected[name],'size':(checkpoint/name).stat().st_size,
                     'mtime_ns':(checkpoint/name).stat().st_mtime_ns} for name in weights},
    'runtime_patch_sha256':sha(checkpoint/'AMD_RUNTIME_PATCH.json')})
print({'status':'WEIGHT_HASHES_PASS_AMD_SCALE_DECODER_PREPARED','weight_files_checked':len(weights)})


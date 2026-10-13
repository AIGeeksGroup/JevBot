"""CPU replay of existing states. Optional overview is clearly labeled, never scored."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MAX_JOBS','LP_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[name]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',MUJOCO_GL='osmesa',
                  PYOPENGL_PLATFORM='osmesa',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='softpipe',PYTHONDONTWRITEBYTECODE='1')
import argparse
import json
from pathlib import Path
import time
from handoff_common import write
p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--output',required=True)
p.add_argument('--overview',action='store_true');p.add_argument('--fps',type=int,default=10);p.add_argument('--dual-camera',action='store_true')
args=p.parse_args();folder=Path(args.case).resolve();output=Path(args.output).resolve()
if output.exists():raise RuntimeError('Never overwrite an earlier video')
import cv2
import mujoco
import numpy as np
from OpenGL import GL
cv2.setNumThreads(1)
model=mujoco.MjModel.from_xml_path(str(folder/'rm75_scene.xml'));data=mujoco.MjData(model)
states=np.load(folder/'trajectory.npz',allow_pickle=False)
if args.overview:indices=np.unique(np.linspace(0,len(states['time'])-1,min(12,len(states['time']))).astype(int))
else:
    indices=[];next_time=float(states['time'][0])
    for i,t in enumerate(states['time']):
        if t+1e-8>=next_time:indices.append(i);next_time+=1/args.fps
renderer=mujoco.Renderer(model,256,256);name=GL.glGetString(GL.GL_RENDERER).decode()
assert any(word in name.lower() for word in ('softpipe','llvmpipe','software'))
cameras=['agentview','robot0_eye_in_hand'] if args.dual_camera else ['agentview']
output.parent.mkdir(parents=True,exist_ok=True)
writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),args.fps,(256*len(cameras),256))
assert writer.isOpened();began=time.monotonic()
try:
    for index in indices:
        data.qpos[:]=states['qpos'][index];data.qvel[:]=states['qvel'][index];data.ctrl[:]=states['ctrl'][index]
        data.time=float(states['time'][index])
        mujoco.mj_forward(model,data);frames=[]
        for camera in cameras:renderer.update_scene(data,camera=camera);frames.append(renderer.render())
        writer.write(cv2.cvtColor(np.concatenate(frames,axis=1),cv2.COLOR_RGB2BGR))
finally:writer.release();renderer.close()
capture=cv2.VideoCapture(str(output),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
assert capture.isOpened();count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT));assert count==len(indices)
for index in sorted({0,count//2,count-1}):
    capture.set(cv2.CAP_PROP_POS_FRAMES,index);ok,image=capture.read();assert ok
capture.release()
threads=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('Threads:')))
assert threads==1
result={'status':'PASS','gpu_used':False,'gl_renderer':name,'worker_threads':threads,'frames':count,
        'fps':args.fps,'overview_timelapse':args.overview,'simulation_times':[float(states['time'][i]) for i in indices],
        'new_model_requests':0,'rescoring':False,'render_wall_seconds':time.monotonic()-began,'output':str(output)}
write(output.with_suffix('.mp4.json'),result);write(folder/'VIDEO_QA_PASS.json',result);print(json.dumps(result,indent=2))

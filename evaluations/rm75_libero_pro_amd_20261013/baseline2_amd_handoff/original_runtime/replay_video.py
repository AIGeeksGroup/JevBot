"""Replay actual saved states with OSMesa; no model calls or success re-evaluation."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MAX_JOBS','LP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[n]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='softpipe',PYTHONDONTWRITEBYTECODE='1')
import argparse
import json
from pathlib import Path
import sys
import time


def main():
    p=argparse.ArgumentParser(); p.add_argument('--case',required=True); p.add_argument('--output',required=True)
    p.add_argument('--one-frame',action='store_true'); args=p.parse_args()
    import numpy as np
    import mujoco
    import cv2
    from OpenGL import GL
    cv2.setNumThreads(1)
    folder=Path(args.case).resolve(); output=Path(args.output).resolve()
    if output.exists(): raise RuntimeError('Do not overwrite a previous replay')
    began=time.monotonic()
    model=mujoco.MjModel.from_xml_path(str(folder/'rm75_scene.xml')); data=mujoco.MjData(model)
    states=np.load(folder/'trajectory.npz',allow_pickle=False)
    times=states['time']; renderer=mujoco.Renderer(model,256,256)
    writer=None; frames=0
    try:
        gl_renderer=GL.glGetString(GL.GL_RENDERER).decode()
        if not any(x in gl_renderer.lower() for x in ('llvmpipe','softpipe','software')):
            raise RuntimeError('Renderer is not proven to use CPU software rendering')
        if not args.one_frame:
            writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),10,(256,256))
            if not writer.isOpened(): raise RuntimeError('Video writer cannot open')
        next_t=float(times[0])
        for i,t in enumerate(times):
            if t+1e-8<next_t: continue
            data.qpos[:]=states['qpos'][i]; data.qvel[:]=states['qvel'][i]; data.ctrl[:]=states['ctrl'][i]
            mujoco.mj_forward(model,data)
            renderer.update_scene(data,camera='agentview')
            rgb=renderer.render()
            if args.one_frame:
                if not cv2.imwrite(str(output),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)): raise RuntimeError('Cannot save replay frame')
                frames+=1; break
            writer.write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)); frames+=1; next_t+=.1
        threads=int(next(x.split()[1] for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('Threads:')))
        if threads!=1: raise RuntimeError('Software renderer opened extra threads')
        result={'status':'PASS','gl_renderer':gl_renderer,'frames':frames,'fps':10,'worker_threads':threads,'model_requests':0,'rescoring':False,
                'actual_trajectory_replay':True,'wall_seconds':time.monotonic()-began,'output':str(output),'not_formal_metrics':True}
        output.with_suffix(output.suffix+'.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2)); return 0
    finally:
        if writer: writer.release()
        renderer.close()


if __name__=='__main__': raise SystemExit(main())

"""Select an explicitly declared renderer before importing MuJoCo/OpenGL."""
import os
def configure_backend():
    backend=os.environ.get('BASELINE4_RENDER_BACKEND','osmesa')
    if backend!='osmesa':raise RuntimeError('Accepted fast policy requires deterministic OSMesa/llvmpipe; EGL pixel drift is not accepted')
    os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',MUJOCO_GL=backend,PYOPENGL_PLATFORM=backend)
    os.environ.update(LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='llvmpipe',LP_NUM_THREADS='1')
    return backend

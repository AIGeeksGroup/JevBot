"""Two calibrated actual RGB views; overlays depend solely on robot pose.

The orthographic view removes depth-dependent XY parallax. No object masks,
segmentation, object labels, goal regions or physics changes are used.
"""
import os,io,base64,hashlib
os.environ.update(MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='llvmpipe',LP_NUM_THREADS='1')
import numpy as np,mujoco
from PIL import Image,ImageDraw
SIZE=384
TOP_SPAN=1.30
def top_pixel(xyz):return SIZE/2+float(xyz[0])*SIZE/TOP_SPAN,SIZE/2-float(xyz[1])*SIZE/TOP_SPAN
def front_pixel(sim,xyz,camera='agentview'):
    cid=sim.m.camera(camera).id;R=sim.d.cam_xmat[cid].reshape(3,3)
    p=R.T@(np.asarray(xyz)-sim.d.cam_xpos[cid]);depth=-float(p[2])
    if depth<=0:raise RuntimeError('TCP behind calibrated agentview camera')
    f=(SIZE/2)/np.tan(np.radians(float(sim.m.cam_fovy[cid]))/2)
    return SIZE/2+f*p[0]/depth,SIZE/2-f*p[1]/depth
def cross(im,point,color):
    u,v=point
    if not np.isfinite([u,v]).all():raise RuntimeError('Nonfinite robot marker projection')
    draw=ImageDraw.Draw(im);u,v=int(round(u)),int(round(v))
    draw.line((u-6,v,u+6,v),fill='white',width=3);draw.line((u,v-6,u,v+6),fill='white',width=3)
    draw.line((u-6,v,u+6,v),fill=color,width=1);draw.line((u,v-6,u,v+6),fill=color,width=1)
class Views:
    def __init__(self,sim):
        self.sim=sim
        # Graphics-only settings. Keep all collision and dynamic parameters.
        sim.m.vis.global_.orthographic=1;sim.m.vis.global_.fovy=TOP_SPAN
        self.cam=mujoco.MjvCamera();self.cam.type=mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:]=[0.,0.,sim.support_z];self.cam.distance=1.8;self.cam.azimuth=90.;self.cam.elevation=-90.
        self.renderer=mujoco.Renderer(sim.m,height=SIZE,width=SIZE)
    def observe(self):
        sim=self.sim;q=sim.d.qpos.copy();v=sim.d.qvel.copy();t=float(sim.d.time)
        self.renderer.update_scene(sim.d,camera=self.cam)
        top=Image.fromarray(self.renderer.render().copy())
        self.renderer.update_scene(sim.d,camera='agentview')
        front=Image.fromarray(self.renderer.render().copy())
        p_top=top_pixel(sim.tcp());p_front=front_pixel(sim,sim.tcp())
        cross(top,p_top,'black');cross(front,p_front,'yellow')
        combined=Image.new('RGB',(2*SIZE,SIZE));combined.paste(top,(0,0));combined.paste(front,(SIZE,0))
        buf=io.BytesIO();combined.save(buf,format='PNG');raw=buf.getvalue()
        if not np.array_equal(q,sim.d.qpos) or not np.array_equal(v,sim.d.qvel) or t!=float(sim.d.time):raise RuntimeError('Rendering changed physics state/time')
        return ['data:image/png;base64,'+base64.b64encode(raw).decode()],dict(top_tcp_pixel=list(map(float,p_top)),front_tcp_pixel=list(map(float,p_front)),png_sha256=hashlib.sha256(raw).hexdigest())
    def close(self):self.renderer.close()

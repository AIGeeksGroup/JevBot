"""Independent actual-pixel front-camera projection/sign check, no policy calls."""
import os,argparse
from pathlib import Path
from common import limit_threads,read,write,sha,verify_runtime
limit_threads()
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='llvmpipe')
import numpy as np,mujoco
def main(root):
    os.environ['BASELINE2_ROOT']=str(root)
    import rm75_binding
    from rm75_adapter import configure
    from rendering import Views,front_pixel
    out=root/'front_projection_check';out.mkdir(exist_ok=False)
    sim,oracle,_,_,_=rm75_binding.build_episode(root,read(root/'tasks.json')[26],14,out);configure(sim,oracle);views=Views(sim);records=[]
    try:
        for height in [.05,.15]:
            renderer=views.renderer;renderer.update_scene(sim.d,camera='agentview');renderer.scene.ngeom=0
            point=np.array([.10,0.,sim.support_z+height]);expected=np.array(front_pixel(sim,point))
            g=renderer.scene.geoms[0];mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_SPHERE,np.array([.009]*3),point,np.eye(3).ravel(),np.array([1.,0.,0.,1.]))
            g.emission=1.;renderer.scene.ngeom=1;rgb=renderer.render().copy();yy,xx=np.where((rgb[:,:,0]>160)&(rgb[:,:,1]<60)&(rgb[:,:,2]<60));assert len(xx)>4
            actual=np.array([xx.mean()+.5,yy.mean()+.5]);assert np.linalg.norm(actual-expected)<1.5,(actual,expected)
            records.append(dict(height_m=height,actual_pixel=actual.tolist(),expected_pixel=expected.tolist()))
        assert records[1]['actual_pixel'][1]<records[0]['actual_pixel'][1],'+Z must project upwards'
        result=dict(status='PASS',records=records,positive_z_is_image_up=True,source_manifest_sha256=verify_runtime(root),rendering_sha256=sha(root/'rendering.py'),model_calls=0,physics_steps=0)
        write(root/'FRONT_PROJECTION_PASS.json',result);print(__import__('json').dumps(result))
    finally:views.close();oracle.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();main(Path(a.root).resolve())

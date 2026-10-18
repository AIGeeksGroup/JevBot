"""Independent GL-camera projection check with diagnostic-only fiducials."""
import os
from common import limit_threads,read,write
limit_threads();os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='llvmpipe')
import argparse,base64
from pathlib import Path
import numpy as np,mujoco
from rendering import Views,top_pixel,SIZE
def main(root):
    os.environ['BASELINE2_ROOT']=str(root)
    import rm75_binding
    from rm75_adapter import configure
    out=root/'projection_check';out.mkdir(exist_ok=False)
    sim,oracle,_,_,_=rm75_binding.build_episode(root,read(root/'tasks.json')[26],14,out);configure(sim,oracle)
    views=Views(sim);records=[]
    try:
        image,meta=views.observe();(out/'actual_composite.png').write_bytes(base64.b64decode(image[0].split(',',1)[1]))
        for height in [.4,.9]:
            renderer=views.renderer;renderer.update_scene(sim.d,camera=views.cam);renderer.scene.ngeom=0
            p=np.asarray([.23,-.17,sim.support_z+height])
            g=renderer.scene.geoms[0];mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_SPHERE,np.array([.009]*3),p,np.eye(3).ravel(),np.array([1.,0.,0.,1.]))
            g.emission=1.;renderer.scene.ngeom=1;rgb=renderer.render().copy()
            yy,xx=np.where((rgb[:,:,0]>160)&(rgb[:,:,1]<60)&(rgb[:,:,2]<60));assert len(xx)>4
            measured=np.array([xx.mean()+.5,yy.mean()+.5]);expected=np.array(top_pixel(p))
            assert np.linalg.norm(measured-expected)<1.5,dict(actual=measured.tolist(),expected=expected.tolist())
            records.append(dict(height_m=height,actual_pixel=measured.tolist(),expected_pixel=expected.tolist()))
        assert np.linalg.norm(np.asarray(records[0]['actual_pixel'])-records[1]['actual_pixel'])<.25,'Orthographic XY projection has depth-dependent parallax'
        write(root/'PROJECTION_CHECK_PASS.json',dict(status='PASS',records=records,model_calls=0,physics_steps=0,station_only_calibration=True))
    finally:views.close();oracle.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();main(Path(a.root).resolve())

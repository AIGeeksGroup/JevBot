"""Independently recompute the FK target of every completed pilot control step."""
import argparse
import math
from pathlib import Path
import sys
from handoff_common import limit_threads,read,write,sha
limit_threads()
p=argparse.ArgumentParser();p.add_argument('--run-root',required=True);args=p.parse_args()
root=Path(args.run_root).resolve();sys.path.insert(0,str(root))
from worker import verify_sources
verify_sources(root)
import numpy as np
import mujoco
cases=[]
for i in range(1,4):
    folder=root/'pilot'/f'case_{i:02d}';result=read(folder/'result.json')
    assert result['metric_eligible'] and result['status']=='VALID_EPISODE'
    model=mujoco.MjModel.from_xml_path(str(folder/'rm75_scene.xml'));data=mujoco.MjData(model)
    states=np.load(folder/'trajectory.npz',allow_pickle=False)
    trace=[__import__('json').loads(line) for line in (folder/'control_trace.jsonl').read_text().splitlines()]
    pads=[model.geom(f'gripper0_finger{k}_pad_collision').id for k in (1,2)]
    joints=[int(model.joint(f'joint_{k}').qposadr[0]) for k in range(1,8)];sid=model.site('gripper0_grip_site').id
    maxima={'position_m':0.,'rotation_rad':0.,'joint_delta_rad':0.};verified=0
    for index,command in enumerate(trace):
        if 'joint_target' not in command:assert command.get('transition_hold');continue
        data.qpos[:]=states['qpos'][index];mujoco.mj_forward(model,data)
        point=.5*(data.geom_xpos[pads[0]]+data.geom_xpos[pads[1]]);rotation=data.site_xmat[sid].reshape(3,3).copy()
        q=data.qpos[joints].copy();data.qpos[joints]=command['joint_target'];mujoco.mj_forward(model,data)
        delta=.5*(data.geom_xpos[pads[0]]+data.geom_xpos[pads[1]])-point
        angle=math.acos(float(np.clip((np.trace(data.site_xmat[sid].reshape(3,3)@rotation.T)-1)/2,-1,1)))
        dq=float(np.max(np.abs(np.asarray(command['joint_target'])-q)))
        requested=np.asarray(command['commanded_tcp_offset_m']);active=np.abs(requested)>1e-8
        assert np.linalg.norm(delta)<=.006+1e-7 and angle<=.04+1e-7 and dq<=.1+1e-7
        assert not np.any(delta[active]*np.sign(requested[active]) < -1e-5)
        assert not np.any(np.abs(delta[~active])>.00025+1e-7)
        assert np.linalg.norm(delta-np.asarray(command['target_fk_displacement_m']))<=1e-7
        assert abs(angle-command['target_rotation_increment_rad'])<=1e-7
        maxima={key:max(maxima[key],float(value)) for key,value in [('position_m',np.linalg.norm(delta)),('rotation_rad',angle),('joint_delta_rad',dq)]};verified+=1
    cases.append({'case':i,'verified_commands':verified,'maxima':maxima})
write(root/'SERVO_TARGET_AUDIT_PASS.json',{'status':'PASS','source_manifest_sha256':sha(root/'source_manifest.json'),
                                         'new_requests':0,'new_physics_steps':0,'cases':cases})
print({'status':'PASS','cases':3})


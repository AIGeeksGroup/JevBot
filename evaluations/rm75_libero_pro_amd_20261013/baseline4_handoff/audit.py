"""Independent native final-state, input-image replay and bounded-target audit.

No new model calls, no dynamics steps, and no score replacement.
"""
import os
from common import limit_threads,read,write,sha,verify_runtime,PILOT
limit_threads()
from rendering import configure_backend
RENDER_BACKEND=configure_backend()
import argparse,json,base64,hashlib,io,math
from pathlib import Path
def audit(root):
    from resource_gate import simulation_gate
    simulation_gate();manifest_sha=verify_runtime(root)
    import numpy as np,mujoco
    from PIL import Image
    os.environ['BASELINE2_ROOT']=str(root)
    import rm75_binding
    from local_client import validate_response
    from policy import measured_state,primitive_action,questions,increments,ACTION_REPEAT
    assert read(root/'FROZEN_PROTOCOL.json')['render_backend']==RENDER_BACKEND
    attempts=[json.loads(x) for x in (root/'PILOT_ATTEMPTS.jsonl').read_text().splitlines()]
    if len(attempts)!=3 or [(x['case']['task_index'],x['case']['init_index']) for x in attempts]!=PILOT:raise RuntimeError('Fixed three attempts mismatch')
    tasks=read(root/'tasks.json');out=root/'independent_audit';out.mkdir(exist_ok=False);checked=[]
    for number,attempt in enumerate(attempts,1):
        folder=Path(attempt['output']);r=read(folder/'result.json');task=r['task_index'];init=r['init_index']
        assert attempt['worker_exit']==0 and r['metric_eligible'] and r['status']=='VALID_EPISODE'
        assert r['source_manifest_sha256']==manifest_sha and not any(r['mujoco_warnings'].values())
        requests=[json.loads(x) for x in (folder/'requests.jsonl').read_text().splitlines()]
        trace=[json.loads(x) for x in (folder/'control_trace.jsonl').read_text().splitlines()]
        states=np.load(folder/'trajectory.npz',allow_pickle=False);control=r['control'];n=control['control_steps']
        assert n<=r['max_control_steps'] and len(trace)==n and len(states['time'])==n+1
        assert control['physics_steps']==25*(n+10) and control['settling_control_steps']==10
        assert np.allclose(np.diff(states['time']),.05,rtol=0,atol=1e-8)
        assert all(np.isfinite(states[k]).all() for k in states.files)
        assert [x['request_index'] for x in requests]==list(range(1,len(requests)+1))
        assert len(requests)==r['model']['logical_requests'] and len(requests) in (math.ceil(n/ACTION_REPEAT),math.ceil(n/ACTION_REPEAT)+1)
        assert r['model']['question_count']==len(requests) and r['model']['forward_batches']==len(requests)
        assert sum(x['response']['usage']['input_tokens'] for x in requests)==r['model']['input_tokens']
        assert sum(x['response']['runtime']['forward_batches'] for x in requests)==r['model']['forward_batches']
        assert r['model']['external_api_requests']==0 and r['model']['api_cost_usd']==0 and r['model']['cache_hits']==r['model']['automatic_retries']==0
        scratch=out/f'case_{number:02d}';scratch.mkdir()
        sim,oracle,_,_,meta=rm75_binding.build_episode(root,tasks[task],init,scratch)
        renderer=mujoco.Renderer(sim.m,height=256,width=256);history=[];cursor=0
        def restore(k):
            sim.d.qpos[:]=states['qpos'][k];sim.d.qvel[:]=states['qvel'][k];sim.d.ctrl[:]=states['ctrl'][k];sim.d.time=float(states['time'][k]);mujoco.mj_forward(sim.m,sim.d)
        try:
            for j,event in enumerate(requests):
                assert event['status']=='PASS' and event['transport']=='loopback_native_model' and not event['cache_hit']
                assert event['request']['questions']==questions()
                validate_response(event['response'],event['request']['questions'])
                assert event['response']['runtime']['source_manifest_sha256']==manifest_sha
                restore(cursor)
                robot={'arm_joint_positions_rad':[float(sim.d.qpos[k]) for k in sim.jq],'tcp_xyz_world_m':sim.tcp().tolist(),'tcp_site_rotation_world':sim.d.site_xmat[sim.sid].reshape(3,3).tolist(),'finger_opening_m':float(sim.d.qpos[sim.m.joint('gripper0_finger_joint1').qposadr[0]]-sim.d.qpos[sim.m.joint('gripper0_finger_joint2').qposadr[0]])}
                expected=measured_state(meta['language'],robot,history)
                # Floating recomputation tolerance applies only to independent
                # kinematic measurement; instruction/actions must match exactly.
                actual=event['request']['state'];assert actual['instruction']==expected['instruction'] and actual['recent_commanded_actions']==history[-3:]
                for key,value in robot.items():assert np.allclose(actual['robot'][key],value,rtol=0,atol=1e-10)
                hashes=[]
                for camera in read(root/'FROZEN_PROTOCOL.json')['cameras']:
                    renderer.update_scene(sim.d,camera=camera);stream=io.BytesIO();Image.fromarray(renderer.render()).save(stream,format='PNG');hashes.append(hashlib.sha256(stream.getvalue()).hexdigest())
                assert hashes==[x['png_sha256'] for x in event['request']['images']]==event['response']['runtime']['image_png_sha256']
                action=primitive_action(event['response']['answers']['action']['choice'])
                group=[step for step in trace if step['request_index']==j+1]
                if action['finish']=='finish':
                    assert not group and j==len(requests)-1 and not r['success'] and r['termination']=='premature_finish'
                else:
                    assert 1<=len(group)<=min(ACTION_REPEAT,r['max_control_steps']-cursor)
                    if len(group)<min(ACTION_REPEAT,r['max_control_steps']-cursor):assert r['success'] and j==len(requests)-1
                for repeat_index,step in enumerate(group):
                    assert step['control_step']==cursor+1 and step['repeat_index']==repeat_index and step['model_selected_action']==action
                    assert 0<=step['pose_solver_iterations']<=2000
                    dt,dr=increments(action)
                    assert np.allclose(step['requested_tcp_delta_m'],dt,rtol=0,atol=1e-12) and np.allclose(step['requested_rotation_vector_rad'],dr,rtol=0,atol=1e-12)
                    restore(cursor)
                    history.append(step['model_selected_action'])
                    q=np.asarray([sim.d.qpos[k] for k in sim.jq]);target=np.asarray(step['joint_target'])
                    assert np.max(np.abs(target-q))<=.1+1e-9 and np.all(target>=sim.jlo-1e-9) and np.all(target<=sim.jhi+1e-9)
                    work=mujoco.MjData(sim.m);work.qpos[:]=sim.d.qpos;work.qpos[sim.jq]=target;mujoco.mj_forward(sim.m,work)
                    before=sim.tcp();after=.5*(work.geom_xpos[sim.pad_ids[0]]+work.geom_xpos[sim.pad_ids[1]])
                    delta=after-before;command=np.asarray(step['requested_tcp_delta_m']);active=np.abs(command)>1e-8
                    assert np.linalg.norm(delta)<=.006+1e-7 and np.all(delta[active]*np.sign(command[active])>=-1e-5) and np.all(np.abs(delta[~active])<=.00025+1e-10)
                    R=work.site_xmat[sim.sid].reshape(3,3)@sim.d.site_xmat[sim.sid].reshape(3,3).T
                    assert math.acos(float(np.clip((np.trace(R)-1)/2,-1,1)))<=.04+1e-7
                    cursor+=1
            assert cursor==n and {step['request_index'] for step in trace}.issubset(set(range(1,len(requests)+1)))
            final=np.load(folder/'final_state.npz',allow_pickle=False)
            assert np.array_equal(final['qpos'],states['qpos'][-1]) and np.array_equal(final['qvel'],states['qvel'][-1])
            sim.d.qpos[:]=final['qpos'];sim.d.qvel[:]=final['qvel'];sim.d.ctrl[:]=final['ctrl'];sim.d.time=float(final['time']);mujoco.mj_forward(sim.m,sim.d)
            adapted=bool(oracle.check());atoms=oracle.status();assert adapted==r['success'] and atoms==r['official_goal_status']
            original=oracle.original_sim
            for j in range(original.model.njnt):
                name=original.model.joint_id2name(j)
                if name.startswith(('robot0_','gripper0_')):continue
                src=sim.m.joint(name);kind=int(original.model.jnt_type[j]);nq={0:7,1:4,2:1,3:1}[kind];nv={0:6,1:3,2:1,3:1}[kind]
                aq,av=int(original.model.jnt_qposadr[j]),int(original.model.jnt_dofadr[j]);bq,bv=int(src.qposadr[0]),int(src.dofadr[0])
                original.data.qpos[aq:aq+nq]=sim.d.qpos[bq:bq+nq];original.data.qvel[av:av+nv]=sim.d.qvel[bv:bv+nv]
            original.forward();oracle.domain.sim=original;oracle.domain.obj_body_id=oracle.original_body_ids
            assert bool(oracle.env.check_success())==adapted and [bool(oracle.domain._eval_predicate(g)) for g in oracle.goals]==atoms
            checked.append({'task_index':task,'init_index':init,'success':adapted,'complete_wall_seconds':r['wall_seconds'],'requests':len(requests),'input_image_replays_matched':len(requests),'native_snapshot_agreed':True,'bounded_targets_checked':n,'action_repeat_mapping_checked':True,'render_backend':RENDER_BACKEND})
        finally:renderer.close();oracle.close()
    value={'status':'PASS','episodes':checked,'additional_model_calls':0,'additional_physics_steps':0,'source_manifest_sha256':manifest_sha}
    write(root/'INDEPENDENT_AUDIT_PASS.json',value)
    write(root/'PILOT_ACCEPTED.json',{'status':'PASS','valid_episodes':3,'successes':sum(x['success'] for x in checked),'source_manifest_sha256':manifest_sha,'formal_started':False})
    return value
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();print(json.dumps(audit(Path(a.root).resolve()),indent=2))

"""Independent command/HTTP/image/kinematics/native-score audit; no model calls."""
import os
from common import limit_threads,read,write,sha,verify_runtime,PILOT
limit_threads();os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='llvmpipe')
import argparse,json,math,base64,hashlib,time
from pathlib import Path
import numpy as np,mujoco
from policy import VisualPolicy,PolicyFailure,measured_state,increments
from local_client import validate_response
from client_contract import choice_payload
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
def same(a,b):
    if isinstance(a,dict):
        assert isinstance(b,dict) and list(a)==list(b),(a,b)
        for k in a:same(a[k],b[k])
    elif isinstance(a,list):
        assert isinstance(b,list) and len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    elif type(a) in (float,int) and type(b) in (float,int):assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<1e-9,(a,b)
    else:assert type(a)==type(b) and a==b,(a,b)
def audit(root,episode=None,output=None):
    from resource_gate import simulation_gate
    simulation_gate() # LIBERO's state reconstruction is too large for 2GiB no-card mode.
    began=time.monotonic();manifest=verify_runtime(root);os.environ['BASELINE2_ROOT']=str(root)
    import rm75_binding
    from controller import rotation_delta
    # Match worker import order: LIBERO/legacy bindings initialize their GL
    # stack before our renderer. Importing Views earlier changes rasterization
    # initialization even for identical XML/qpos; strict PNG checks caught it.
    from rendering import Views
    if episode is None:
        attempts=rows(root/'PILOT_ATTEMPTS.jsonl');assert len(attempts)==3 and [(x['case']['task_index'],x['case']['init_index']) for x in attempts]==PILOT
    else:
        episode=Path(episode).resolve();episode.relative_to(root/'formal');r=read(episode/'result.json')
        assert not r['not_formal_metrics']
        attempts=[dict(output=str(episode),worker_exit=0)]
    out=Path(output).resolve() if output else root/'independent_audit';out.relative_to(root);out.mkdir(exist_ok=False);tasks=read(root/'tasks.json');checked=[]
    for number,attempt in enumerate(attempts,1):
        folder=Path(attempt['output']);r=read(folder/'result.json');t=r['task_index'];init=r['init_index']
        assert attempt['worker_exit']==0 and r['status']=='VALID_EPISODE' and r['metric_eligible']
        assert r['not_formal_metrics']==(episode is None)
        assert r['source_manifest_sha256']==manifest and r['privileged_geometry_methods_disabled'] and not any(r['mujoco_warnings'].values())
        requests=rows(folder/'requests.jsonl');commands=rows(folder/'commands.jsonl');trace=rows(folder/'control_trace.jsonl')
        raw=rows(folder/'native_raw_responses.jsonl');raw_by={(x['group_index'],x['question']):x for x in raw};assert len(raw)==len(raw_by)
        assert len(raw)==sum(len(x['request']['questions']) for x in requests)==r['model']['native_http_requests']==r['model']['question_count']
        assert len(requests)==r['model']['logical_requests'] and sum(x['response']['usage']['input_tokens'] for x in requests)==r['model']['input_tokens']
        assert r['model']['external_api_requests']==0 and r['model']['api_cost_usd']==0 and r['model']['cache_hits']==r['model']['automatic_retries']==0
        trajectory=np.load(folder/'trajectory.npz',allow_pickle=False);n=r['control']['control_steps']
        assert n<=r['max_control_steps'] and len(trace)==n and len(trajectory['time'])==n+1
        assert np.allclose(np.diff(trajectory['time']),.05,atol=1e-8,rtol=0)
        assert r['control']['physics_steps']==25*(n+10)
        assert all(np.isfinite(trajectory[k]).all() for k in trajectory.files)
        scratch=out/f'case_{number:02d}';scratch.mkdir();np.random.seed(1000+t*50+init)
        sim,oracle,_,_,meta=rm75_binding.build_episode(root,tasks[t],init,scratch);views=Views(sim)
        history=[]
        def restore(index):
            sim.d.qpos[:]=trajectory['qpos'][index];sim.d.qvel[:]=trajectory['qvel'][index];sim.d.ctrl[:]=trajectory['ctrl'][index];sim.d.time=float(trajectory['time'][index]);mujoco.mj_forward(sim.m,sim.d)
        def observation(index):
            restore(index)
            robot=dict(arm_joint_positions_rad=[float(sim.d.qpos[k]) for k in sim.jq],tcp_xyz_world_m=sim.tcp().tolist(),
                tcp_site_rotation_world=sim.d.site_xmat[sim.sid].reshape(3,3).tolist(),
                finger_opening_m=float(sim.d.qpos[sim.m.joint('gripper0_finger_joint1').qposadr[0]]-sim.d.qpos[sim.m.joint('gripper0_finger_joint2').qposadr[0]]))
            image,projection=views.observe();return measured_state(meta['language'],robot,history,index),image,projection
        class Recorded:
            def __init__(self):self.index=0
            def decide(self,state,questions,images):
                event=requests[self.index];self.index+=1
                assert event['request_index']==self.index and event['status']=='PASS' and not event['cache_hit'] and event['transport']=='loopback_native_model'
                same(event['request']['state'],state);same(event['request']['questions'],questions)
                validate_response(event['response'],questions)
                png=base64.b64decode(images[0].split(',',1)[1]);png_sha=hashlib.sha256(png).hexdigest()
                assert event['request']['images']==[{'png_sha256':png_sha}]
                assert event['response']['runtime']['image_png_sha256']==[png_sha] and event['response']['runtime']['source_manifest_sha256']==manifest
                for key,q in questions.items():
                    options=[label+': '+description for label,description in q['criteria'].items()]
                    payload=choice_payload(event['request']['state'],q['instructions'],options,png)
                    body=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode();body_sha=hashlib.sha256(body).hexdigest()
                    receipt=event['response']['native_receipts'][key];original=raw_by[(self.index,key)]
                    assert receipt['request_body_sha256']==body_sha==original['request_body_sha256'] and original['http_status']==200
                    assert json.loads(original['raw_response'])==event['response']['native_responses'][key]
                return event['response']
        recorded=Recorded();policy=VisualPolicy(recorded,workspace_z=sim.support_z);cursor=0;failure_seen=False
        try:
            for ci,c in enumerate(commands):
                start=c['start_control_step'];assert start==cursor;s,images,projection=observation(start)
                same(c['projection'],projection);same(c['policy_before'],policy.snapshot());assert c['request_first']==recorded.index+1
                if 'policy_error' in c:
                    try:policy.command(s,images)
                    except PolicyFailure as e:assert str(e)==c['policy_error'];failure_seen=True
                    else:raise AssertionError('Recorded policy failure did not reproduce')
                    assert c['executed_steps']==0 and ci==len(commands)-1;same(c['policy_after'],policy.snapshot())
                else:
                    command=policy.command(s,images);same(c['command'],command)
                    count=c['executed_steps'];assert 0<=count<=min(command['repeat_steps'],r['max_control_steps']-cursor)
                    if count<command['repeat_steps']:assert r['success'] or cursor+count==r['max_control_steps']
                    for repeat in range(count):
                        step=trace[cursor];assert step['control_step']==cursor+1 and step['repeat_index']==repeat and step['command_start_step']==start
                        same(step['controller_action'],command['action']);restore(cursor)
                        q=sim.d.qpos[sim.jq].copy();target=np.asarray(step['joint_target']);assert np.max(np.abs(target-q))<=.1+1e-9
                        assert np.all(target>=sim.jlo-1e-9) and np.all(target<=sim.jhi+1e-9)
                        work=mujoco.MjData(sim.m);work.qpos[:]=sim.d.qpos;work.qpos[sim.jq]=target;mujoco.mj_forward(sim.m,work)
                        after=.5*(work.geom_xpos[sim.pad_ids[0]]+work.geom_xpos[sim.pad_ids[1]]);delta=after-sim.tcp();expected_delta,expected_rot=increments(command['action'])
                        same(step['requested_tcp_delta_m'],expected_delta);same(step['requested_rotation_vector_rad'],expected_rot)
                        active=np.abs(expected_delta)>1e-8;assert np.linalg.norm(delta)<=.006+1e-7
                        assert np.all(delta[active]*np.sign(np.asarray(expected_delta)[active])>=-1e-5) and np.all(np.abs(delta[~active])<=.00025+1e-10)
                        assert np.allclose(delta,step['target_fk_displacement_m'],atol=1e-10,rtol=0)
                        R=work.site_xmat[sim.sid].reshape(3,3)@sim.d.site_xmat[sim.sid].reshape(3,3).T
                        assert math.acos(float(np.clip((np.trace(R)-1)/2,-1,1)))<=.04+1e-7
                        desired=rotation_delta(expected_rot)@sim.d.site_xmat[sim.sid].reshape(3,3);remaining=desired@work.site_xmat[sim.sid].reshape(3,3).T
                        assert math.acos(float(np.clip((np.trace(remaining)-1)/2,-1,1)))<=np.linalg.norm(expected_rot)+1e-5
                        assert np.array_equal(trajectory['ctrl'][cursor+1][sim.grip],step['finger_target'])
                        f=command['action']['fingers']
                        if f=='open':assert np.array_equal(step['finger_target'],[sim.r1[1],sim.r2[0]])
                        elif f=='close':assert np.array_equal(step['finger_target'],[sim.r1[0],sim.r2[1]])
                        elif cursor:assert step['finger_target']==trace[cursor-1]['finger_target']
                        history.append(step['controller_action']);cursor+=1
                assert c['request_last']==recorded.index
            assert cursor==n and recorded.index==len(requests)
            assert failure_seen==(r['termination']=='visual_policy_failure')
            if r['termination']=='premature_finish':assert commands[-1]['command']['action']['finish']=='finish' and not r['success']
            if r['termination']=='environment_action_limit':assert n==r['max_control_steps'] and not r['success']
            final=np.load(folder/'final_state.npz',allow_pickle=False);assert np.array_equal(final['qpos'],trajectory['qpos'][-1]) and np.array_equal(final['qvel'],trajectory['qvel'][-1])
            restore(n);adapted=bool(oracle.check());atoms=oracle.status();assert adapted==r['success'] and atoms==r['official_goal_status']
            original=oracle.original_sim
            for j in range(original.model.njnt):
                name=original.model.joint_id2name(j)
                if name.startswith(('robot0_','gripper0_')):continue
                src=sim.m.joint(name);kind=int(original.model.jnt_type[j]);nq={0:7,1:4,2:1,3:1}[kind];nv={0:6,1:3,2:1,3:1}[kind]
                aq,av=int(original.model.jnt_qposadr[j]),int(original.model.jnt_dofadr[j]);bq,bv=int(src.qposadr[0]),int(src.dofadr[0])
                original.data.qpos[aq:aq+nq]=sim.d.qpos[bq:bq+nq];original.data.qvel[av:av+nv]=sim.d.qvel[bv:bv+nv]
            original.forward();oracle.domain.sim=original;oracle.domain.obj_body_id=oracle.original_body_ids
            assert bool(oracle.env.check_success())==adapted and [bool(oracle.domain._eval_predicate(g)) for g in oracle.goals]==atoms
            checked.append(dict(task_index=t,init_index=init,success=adapted,wall_seconds=r['wall_seconds'],control_steps=n,
                commands_reproduced=len(commands),native_request_groups_reproduced=len(requests),raw_native_returns=len(raw),native_score_agreed=True))
        finally:views.close();oracle.close()
    result=dict(status='PASS',episodes=checked,source_manifest_sha256=manifest,additional_model_calls=0,additional_physics_steps=0,audit_wall_seconds=time.monotonic()-began,
        audit_implementation_sha256=sha(Path(__file__)),frozen_audit_sha256=sha(root/'audit.py'),
        policy_source_changed=False,audit_fix='Initialize rendering after legacy LIBERO binding as in worker; match constructor seed. No check removed or tolerance relaxed.')
    if episode is None and output is None:
        write(root/'INDEPENDENT_AUDIT_PASS.json',result);write(root/'PILOT_ACCEPTED.json',dict(status='PASS',valid_episodes=3,successes=sum(x['success'] for x in checked),formal_started=False,source_manifest_sha256=manifest))
    else:
        if episode is not None:
            result['audited_result_sha256']=sha(episode/'result.json')
            result['audited_files_sha256']={name:sha(episode/name) for name in ['result.json','requests.jsonl','native_raw_responses.jsonl','commands.jsonl','control_trace.jsonl','trajectory.npz','final_state.npz']}
        write(out/'AUDIT_PASS.json',result)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--episode');p.add_argument('--output');a=p.parse_args();print(json.dumps(audit(Path(a.root).resolve(),a.episode,a.output),indent=2))

"""Post-limit FK regressions from stored states and a scripted plant probe.

No paid API, official success tuning, or additional scored episode is used.
"""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MAX_JOBS','LP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[n]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='glfw',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
import argparse
import json
from pathlib import Path
import math


def run(root,old):
    import numpy as np
    import mujoco
    os.environ['BASELINE2_ROOT']=str(root)
    import rm75_binding
    from rm75_adapter import configure,instantiate,bounded_joint_target,bounded_rotation,facts_and_targets,motor_context,health
    from cloud_client import TypeSafeClient
    from protocol import atomic_json
    tasks=json.loads((root/'tasks.json').read_text())
    saved=old/'pilot/case_01'
    records=[json.loads(x) for x in (saved/'control_trace.jsonl').read_text().splitlines()]
    states=np.load(saved/'trajectory.npz',allow_pickle=False)
    requests=[json.loads(x) for x in (saved/'requests.jsonl').read_text().splitlines()]
    folder=root/'saved_state_servo_validation'; folder.mkdir(exist_ok=False)
    sim,oracle,_,_,_=rm75_binding.build_episode(root,tasks[26],14,folder)
    try:
        servo=configure(sim,oracle)
        instantiate(sim,oracle.domain,records[0]['selected_operation'])
        verified=[]
        for i,record in enumerate(records):
            sim.d.qpos[:]=states['qpos'][i]; sim.d.qvel[:]=states['qvel'][i]; sim.d.time=float(states['time'][i])
            mujoco.mj_forward(sim.m,sim.d)
            before_q=sim.d.qpos.copy(); before_v=sim.d.qvel.copy(); before_t=float(sim.d.time)
            q=np.array([sim.d.qpos[j] for j in sim.jq])
            point=sim.tcp().copy(); R=sim.d.site_xmat[sim.sid].reshape(3,3).copy()
            next_R,_=bounded_rotation(R,sim._lateral_grasp_rot(),.04)
            offset=np.array(record['commanded_tcp_offset_m'])
            target,evidence=bounded_joint_target(sim,q,np.array(record['joint_target']),offset,next_R,allow_rotation_deferral=not record['observed_facts']['held_by_both_fingers'])
            assert np.array_equal(sim.d.qpos,before_q) and np.array_equal(sim.d.qvel,before_v) and float(sim.d.time)==before_t
            scratch=mujoco.MjData(sim.m); scratch.qpos[:]=sim.d.qpos; scratch.qpos[sim.jq]=target; mujoco.mj_forward(sim.m,scratch)
            fk=.5*(scratch.geom_xpos[sim.pad_ids[0]]+scratch.geom_xpos[sim.pad_ids[1]])-point
            angle=math.acos(float(np.clip((np.trace(scratch.site_xmat[sim.sid].reshape(3,3)@R.T)-1)/2,-1,1)))
            assert np.max(np.abs(target-q))<=.1+1e-9
            assert np.all(target>=sim.jlo-1e-9) and np.all(target<=sim.jhi+1e-9)
            assert np.linalg.norm(fk)<=.006+1e-7 and angle<=.04+1e-7
            active=np.abs(offset)>1e-8
            assert np.all(fk[active]*np.sign(offset[active])>=-1e-5)
            assert np.all(np.abs(fk[~active])<=.00025)
            assert np.allclose(fk,evidence['target_fk_displacement_m'],rtol=0,atol=1e-9)
            verified.append({'step':i+1,**evidence})
        # Replay existing successful receipts through the repaired validator,
        # with a fixture transport; no new HTTP or fabricated cloud measurement.
        client=TypeSafeClient('jev-1.13.0',len(requests),transport=lambda payload:current['response'])
        accepted=0
        for current in requests:
            if current['status']!='PASS': continue
            client.decide(current['request']['state'],current['request']['questions']); accepted+=1
        assert accepted==132
        value={'status':'PASS','saved_states_checked':len(verified),'original_valid_cloud_receipts_replayed_offline':accepted,
               'new_cloud_requests':0,'new_scored_episode_attempts':0,'live_state_mutation':False,
               'max_target_displacement_m':max(float(np.linalg.norm(x['target_fk_displacement_m'])) for x in verified),
               'max_target_rotation_increment_rad':max(x['target_rotation_increment_rad'] for x in verified),
               'local_fallback_cases':sum(x['local_fallback_used'] for x in verified),
               'hold_cases':sum(x['bounded_ik_mode']=='HOLD_NO_ADMISSIBLE_TARGET' for x in verified),'records':verified}
        assert value['hold_cases']==0,'A repair that stalls every command is not validated'
        atomic_json(root/'SAVED_STATE_SERVO_VALIDATED.json',value)
    finally:
        oracle.close()
    # A deterministic actuator-response diagnostic follows a geometry target.
    # The selected operation comes from an existing model receipt, never GT.
    probe=root/'actuator_response_validation'; probe.mkdir(exist_ok=False)
    sim,oracle,_,_,_=rm75_binding.build_episode(root,tasks[26],14,probe)
    try:
        servo=configure(sim,oracle)
        for _ in range(10): servo.hold(settling=True)
        op=instantiate(sim,oracle.domain,records[0]['selected_operation'])
        facts,targets=facts_and_targets(sim,oracle.domain,op)
        start_distance=float(np.linalg.norm(sim.tcp()-targets['approach']))
        trace=[]
        for i in range(80):
            facts,targets=facts_and_targets(sim,oracle.domain,op)
            target=targets['approach']; context=motor_context(sim,target,facts)
            motor={a:{'aligned':'stay','positive':'positive','negative':'negative'}[context['axis_facts'][a]['target_direction']] for a in 'xyz'}
            motor['fingers']='open'
            evidence=servo.execute(target,motor,facts,'approach')
            health(sim)
            assert np.linalg.norm(evidence['target_fk_displacement_m'])<=.006+1e-7
            assert evidence['target_rotation_increment_rad']<=.04+1e-7
            trace.append({'step':i+1,'distance_m':float(np.linalg.norm(sim.tcp()-target)),**evidence})
        finish_distance=trace[-1]['distance_m']
        assert finish_distance<start_distance-.04,'Controller must make measurable physical progress toward a reachable local target'
        report={'status':'PASS','diagnostic_only':True,'new_cloud_requests':0,'scored_episodes':0,'control_steps':80,
                'initial_distance_m':start_distance,'final_distance_m':finish_distance,'net_distance_reduction_m':start_distance-finish_distance,
                'servo':servo.summary(),'trace':trace}
        atomic_json(root/'ACTUATOR_RESPONSE_VALIDATED.json',report)
    finally: oracle.close()
    return {k:v for k,v in value.items() if k!='records'}


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--old',required=True); a=p.parse_args()
    print(json.dumps(run(Path(a.root),Path(a.old)),indent=2))

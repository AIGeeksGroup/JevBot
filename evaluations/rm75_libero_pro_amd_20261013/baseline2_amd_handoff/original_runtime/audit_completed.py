"""Independent receipt/clock audit and native-evaluator final-state cross-check.

No API calls, dynamics stepping, additional robot attempts, or score changes.
"""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MAX_JOBS','LP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[n]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='glfw',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
import argparse
import hashlib
import json
from pathlib import Path
import sys
from protocol import assert_policy_input, atomic_json, digest


def audit(root):
    import numpy as np
    import mujoco
    os.environ['BASELINE2_ROOT']=str(root)
    import rm75_binding
    prereg=json.loads((root/'PILOT_PREREGISTERED.json').read_text())
    attempts=[json.loads(x) for x in (root/'PILOT_ATTEMPTS.jsonl').read_text().splitlines()]
    assert len(attempts)==3
    assert [x['case'] for x in attempts]==prereg['cases']
    assert len({x['case']['base_task_index'] for x in attempts})==3
    assert {x['case']['dimension'] for x in attempts}=={'position','task'}
    tasks=json.loads((root/'tasks.json').read_text())
    verified=[]
    artifacts=root/'independent_audit'; artifacts.mkdir(exist_ok=False)
    for attempt in attempts:
        case=attempt['case']; folder=Path(attempt['output'])
        result=json.loads((folder/'result.json').read_text())
        assert result['metric_eligible'] and result['status']=='VALID_EPISODE'
        assert type(result['success']) is bool
        assert result['task_index']==case['task_index'] and result['init_index']==case['init_index']
        assert not any(result['mujoco_warnings'].values())
        requests=[json.loads(x) for x in (folder/'requests.jsonl').read_text().splitlines()]
        assert [r['request_index'] for r in requests]==list(range(1,len(requests)+1))
        for r in requests:
            assert r['status']=='PASS' and not r['cache_hit']
            assert r['request']['model']==r['response']['model']=='jev-1.13.0'
            assert_policy_input(r['request']['state'])
            assert_policy_input(r['request']['questions'])
        tokens=sum(r['response']['usage']['input_tokens'] for r in requests)
        assert tokens==result['api']['input_tokens']
        assert len(requests)==result['api']['http_requests']
        assert result['api']['cache_hits']==0 and result['api']['automatic_retries']==0 and result['api']['unpriced_requests']==0
        assert abs(sum(r['http_wall_seconds'] for r in requests)-result['api']['http_wall_seconds'])<1e-6
        control=result['control']
        assert control['physics_steps']==25*(control['control_steps']+10)
        trace=[json.loads(x) for x in (folder/'control_trace.jsonl').read_text().splitlines()]
        assert len(trace)==control['control_steps']
        assert [x['control_step'] for x in trace]==list(range(1,len(trace)+1))
        assert control['control_steps']<=result['max_control_steps']
        states=np.load(folder/'trajectory.npz',allow_pickle=False)
        assert len(states['time'])==control['control_steps']+1
        assert np.allclose(np.diff(states['time']),.05,rtol=0,atol=1e-8)
        assert np.isfinite(states['qpos']).all() and np.isfinite(states['qvel']).all()
        scratch=artifacts/('case_%02d'%attempt['attempt']); scratch.mkdir()
        sim,oracle,_,_,_=rm75_binding.build_episode(root,tasks[case['task_index']],case['init_index'],scratch)
        try:
            final=np.load(folder/'final_state.npz',allow_pickle=False)
            sim.d.qpos[:]=final['qpos']; sim.d.qvel[:]=final['qvel']; sim.d.ctrl[:]=final['ctrl']; sim.d.time=float(final['time'])
            mujoco.mj_forward(sim.m,sim.d)
            adapted=bool(oracle.check()); adapted_atoms=oracle.status()
            assert adapted==result['success']
            # Cross-check by transferring only nonrobot final state back to the
            # original, independently indexed official scene, with no dynamics.
            original=oracle.original_sim
            for j in range(original.model.njnt):
                name=original.model.joint_id2name(j)
                if name.startswith(('robot0_','gripper0_')): continue
                src=sim.m.joint(name)
                kind=int(original.model.jnt_type[j]); nq={0:7,1:4,2:1,3:1}[kind]; nv={0:6,1:3,2:1,3:1}[kind]
                aq,av=int(original.model.jnt_qposadr[j]),int(original.model.jnt_dofadr[j])
                bq,bv=int(src.qposadr[0]),int(src.dofadr[0])
                original.data.qpos[aq:aq+nq]=sim.d.qpos[bq:bq+nq]
                original.data.qvel[av:av+nv]=sim.d.qvel[bv:bv+nv]
            original.forward()
            oracle.domain.sim=original
            oracle.domain.obj_body_id=oracle.original_body_ids
            native=bool(oracle.env.check_success())
            native_atoms=[bool(oracle.domain._eval_predicate(g)) for g in oracle.goals]
            assert native==adapted and native_atoms==adapted_atoms
        finally:
            oracle.close()
        files=list(folder.rglob('*'))
        disk_bytes=sum(x.stat().st_size for x in files if x.is_file())
        verified.append({'case':case,'adapted_success':adapted,'native_snapshot_success':native,'goal_atoms_agree':True,
                         'receipt_count':len(requests),'input_tokens':tokens,'control_steps':control['control_steps'],
                         'complete_wall_seconds':result['wall_seconds'],'disk_bytes':disk_bytes,'status':'PASS'})
    value={'status':'PASS','model_requests_during_audit':0,'additional_robot_episode_attempts':0,'physics_steps_during_snapshot_audit':0,
           'episodes_checked':3,'exact_preregistration_match':True,'native_snapshot_evaluator_crosscheck':True,
           'receipt_time_token_and_control_counts_agree':True,'results':verified,
           'source_manifest_sha256':digest(root/'source_manifest.json')}
    atomic_json(root/'INDEPENDENT_AUDIT_PASS.json',value)
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); args=p.parse_args()
    try: print(json.dumps(audit(Path(args.root).resolve()),indent=2))
    except Exception:
        import traceback; traceback.print_exc(); raise SystemExit(1)

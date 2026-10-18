"""Cross-check five completed acceptance final states, with no inference or mj_step."""
import argparse
from pathlib import Path
import sys
from handoff_common import limit_threads,read,write,sha
from b1_runtime_contract import configure_cpu_renderer,require_model_output_check,context
limit_threads()
configure_cpu_renderer()
p=argparse.ArgumentParser();p.add_argument('--run-root',required=True);args=p.parse_args()
root=Path(args.run_root).resolve();sys.path.insert(0,str(root))
from baseline1_v3_integrity import verify_sources,verify_official_code,instrument_interface
verify_sources(root);verify_official_code(root)
require_model_output_check(root)
import numpy as np
import mujoco
import rm75_pro_interface as interface
instrument_interface(interface)
tasks=read(root/'tasks.json');proof=read(root/'runtime_validation/COMPLETE.json')
assert proof['case_count']==5 and proof['source_hashes_sha256']==sha(root/'source_hashes.json')
assert proof['status']=='PASS' and proof['context']==context(root)
scratch=root/'acceptance_independent_audit';scratch.mkdir(exist_ok=False);records=[]
for case in proof['cases']:
    tid=case['task_index'];folder=Path(case['output']);result=read(folder/'result.json')
    assert result['failure_category'] not in ('simulation_nan','infrastructure_error')
    assert not any(result.get('mujoco_warnings',{}).values())
    final=np.load(folder/'final_state.npz',allow_pickle=False)
    assert np.isfinite(final['qpos']).all() and np.isfinite(final['qvel']).all()
    dst=scratch/f'task_{tid:03d}';dst.mkdir()
    sim,oracle,_,_,_=interface.build_episode(root,tasks[tid],0,dst)
    try:
        sim.d.qpos[:]=final['qpos'];sim.d.qvel[:]=final['qvel'];sim.d.time=float(final['time'])
        mujoco.mj_forward(sim.m,sim.d)
        adapted=bool(oracle.check());atoms=oracle.status();assert adapted==result['success']
        original=oracle.original_sim
        for j in range(original.model.njnt):
            name=original.model.joint_id2name(j)
            if name.startswith(('robot0_','gripper0_')):continue
            src=sim.m.joint(name);kind=int(original.model.jnt_type[j]);nq={0:7,1:4,2:1,3:1}[kind];nv={0:6,1:3,2:1,3:1}[kind]
            aq,av=int(original.model.jnt_qposadr[j]),int(original.model.jnt_dofadr[j]);bq,bv=int(src.qposadr[0]),int(src.dofadr[0])
            original.data.qpos[aq:aq+nq]=sim.d.qpos[bq:bq+nq];original.data.qvel[av:av+nv]=sim.d.qvel[bv:bv+nv]
        original.forward();oracle.domain.sim=original;oracle.domain.obj_body_id=oracle.original_body_ids
        native=bool(oracle.env.check_success());native_atoms=[bool(oracle.domain._eval_predicate(g)) for g in oracle.goals]
        assert native==adapted and native_atoms==atoms
        records.append({'task_index':tid,'status':'PASS','success':adapted,'native_success':native,'goal_atoms_match':True})
    finally:oracle.close()
write(root/'AMD_INDEPENDENT_AUDIT_PASS.json',{'status':'PASS','source_hashes_sha256':sha(root/'source_hashes.json'),
    'model_requests':0,'new_physics_steps':0,'cases':records})
print({'status':'PASS','complete_final_states_checked':5,'new_model_requests':0,'new_physics_steps':0})

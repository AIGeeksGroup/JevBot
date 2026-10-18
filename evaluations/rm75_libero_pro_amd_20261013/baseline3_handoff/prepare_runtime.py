"""Create a new B3 runtime from the verified common simulation assets only."""
import argparse,json,subprocess,sys,shutil,hashlib
from pathlib import Path
from common import limit_threads,REPO,REVISION,MODEL,read,write,sha,PILOT,PILOT_SEED
limit_threads()
def main():
    p=argparse.ArgumentParser();p.add_argument('--reference-package',required=True);p.add_argument('--root',required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--model-environment',required=True);a=p.parse_args()
    package=Path(a.reference_package).resolve();root=Path(a.root).resolve();here=Path(__file__).resolve().parent
    if root.exists():raise RuntimeError('Choose a new runtime path; never overwrite an earlier freeze or pilot')
    from audit_reference_assets import audit as audit_assets
    audit_assets(package,here/'reference_assets_sha256.json')
    from weights import verify_files
    weight_receipt=verify_files(Path(a.checkpoint).resolve(),full_hash=False)
    environment=read(a.model_environment)
    if environment['status']!='ENVIRONMENT_RECORDED' or environment['kind']!='model':raise RuntimeError('Record the isolated model environment first')
    if sha(environment['freeze_file'])!=environment['environment_sha256']:raise RuntimeError('Model environment receipt changed')
    for name,expected in read(here/'reference_package_hashes.json').items():
        if sha(package/name)!=expected:raise RuntimeError('Published reference asset/code mismatch: '+name)
    # Reuse only the path relocation and scene-binding preparation. This does
    # not import a model, read a key, make an API request, or start any queue.
    subprocess.run([sys.executable,str(package/'tools/prepare_run.py'),'--baseline','2','--run-root',str(root)],check=True)
    keep={'protocol.py','rm75_adapter.py','rm75_binding.py'}
    for file in root.glob('*.py'):
        if file.name not in keep:file.unlink() # Own newly created root only.
    runtime_files=['common.py','policy.py','rendering.py','resource_gate.py','local_client.py','client_contract.py','controller.py','pose_solver.py','test_policy.py','test_pose_fidelity.py','worker.py','campaign.py','audit.py','check_interfaces.py','check_projection.py','check_front_projection.py','precheck.py','formal.py','report.py','monitor.py','process_control.py','recovery.py','weights.py','native_server.py','native_smoke.py','test_handoff.py']
    for name in runtime_files:shutil.copy2(here/name,root/name)
    for name in ['model_files_metadata.json','CORE_PROVENANCE.json']:shutil.copy2(here/name,root/name)
    shutil.copy2(here/'official_robot_reference.json',root/'official_robot_reference.json')
    protocol_module=(root/'protocol.py').read_text()
    if 'MODEL = "jev-1.13.0"' not in protocol_module:raise RuntimeError('Unexpected reference protocol model declaration')
    protocol_module=protocol_module.replace('MODEL = "jev-1.13.0"','MODEL = "autotrust/JEV-27B-VL"')
    (root/'protocol.py').write_text(protocol_module)
    binding=(root/'rm75_binding.py').read_text().replace('simulator_geometry_and_language_no_official_answer_goals','actual_rgb_language_robot_proprioception')
    (root/'rm75_binding.py').write_text(binding)
    previous=read(root/'FROZEN_PROTOCOL.json')
    protocol={k:previous[k] for k in ['robot','dimensions','base_tasks','initial_states_per_condition','formal_scope_episodes','control_hz','physics_timestep_seconds','physics_steps_per_control_step','integrator','settling_control_steps','action_caps','rm75_neutral_home_joint_angles_rad','rm75_neutral_home_base_offset_m','rm75_neutral_home_site_rotation']}
    protocol.update(protocol_id='baseline3_jev27b_vl_rm75_visual_servo_v1',status='OFFLINE_PREPARATION_NOT_GPU_ACCEPTED',model=MODEL,model_repository=REPO,model_revision=REVISION,precision='Official BF16 backbone + BF16 rank32 LoRA; native calibrated choice readout',quantization=None,attention='Official vLLM Qwen3.5 hybrid attention',native_interface='Pinned serve_decide.py /v1/decide; thinking=off, strategy=single, <=8 concurrent requests',thinking='off',lora_rank=32,native_max_num_seqs=8,
        official_libero_robot_policy_published=False,policy_provenance='Our RM75 visual-question/controller extension of the author binary-servo example; no official LIBERO policy/score claimed',observation='Two actual RGB views composed into one PNG + official instruction + measured robot proprioception + last 3 actual control actions + controller memory; no object/goal metadata',privileged_object_geometry_exposed=False,official_goal_exposed=False,
        cameras=['calibrated_top_orthographic','agentview'],camera_resolution=[384,384],composite_image_resolution=[768,384],native_image_pixel_cap=1638400,image_orientation='Upright RGB; top +X right/+Y up; robot-only XY/pinch crosshairs; no object masks or labels',model_batch_size=4,model_max_tokens=32768,model_token_budget=32768,
        action_space='Semantic relation/grasp feature/canonical approach questions; binary visual XY, ternary visual height and articulated-state questions drive a bounded metric controller',max_translation_norm_m=.006,max_rotation_norm_rad=.04,max_joint_target_delta_rad=.1,ik_iterations_per_start=2000,ik_solver='Local nonlinear 6D pose refinement in scratch data; one current-state warm start; existing final bounded FK gate retained',ik_restarts=0,
        advance_physics_during_inference=False,state_cache_refresh='mj_forward after each completed action/settling interval; qpos/qvel/time invariant',query_cadence_environment_steps=4,automatic_retries=0,response_cache=False,extra_dimensions_authorized=False,formal_launch_automatic=False,single_worker=True,threads_per_process=1,renderer='OSMesa llvmpipe LP_NUM_THREADS=1',max_action_repeat=4,visual_servo_initial_step_m=.024,visual_servo_alignment_step_m=.003,visual_servo_max_iterations=36,max_subtasks=8,real_grasp_contact_only=True,artificial_object_attachment=False,policy_privileged_geometry_methods_disabled=True,minimum_tcp_height_above_station_m=.015,top_view_span_m=1.30,top_view_origin_xy_m=[0,0],pilot_cases=PILOT,
        pilot_only=False,formal_requires_explicit_launch=True,formal_independent_audit_every_episode=True,pilot_watchdog_seconds=7200,request_timeout_seconds=300,pilot_sampling_seed=PILOT_SEED,pilot_sampling_method='Same three previously fixed baseline2 pairs, declared before baseline3 inference',finish_without_official_success='valid premature_finish failure',faults='Stop, preserve, quarantine; never count infrastructure faults as model failures',
        receipt_images='PNG SHA256 and full HTTP request body SHA256 matched during independent reconstruction; initial/final PNG saved; full state trajectory allows offline replay; full input on infrastructure fault',sources=['https://huggingface.co/'+REPO+'/blob/'+REVISION+'/README.md','https://github.com/Zxy-MLlab/LIBERO-PRO'])
    write(root/'FROZEN_PROTOCOL.json',protocol)
    previous_ref=read(root/'reference.json')
    ref={k:previous_ref[k] for k in ['official_code_root','official_code_revision','official_code_hashes_sha256','dataset_revision']}
    ref.update(baseline=3,target='80GB-class GPU model server plus CPU-only RM75 simulation; CUDA/ROCm require target acceptance',model_repo=REPO,model_revision=REVISION,imported_previous_formal_scores=0,reference_package=str(package),reference_package_hashes=read(here/'reference_package_hashes.json'))
    write(root/'reference.json',ref)
    write(root/'MIGRATION_PROVENANCE.json',{'baseline':3,'model_repository':REPO,'model_revision':REVISION,'reused':'Scene/robot binding, official input bytes, kinematics and native evaluator only','new':'Native Qwen3.5 BF16+LoRA System1 visual questions, adaptive bisection, real-contact phase controller, calibrated top/front views, physical repeat accounting and independent replay','imported_formal_scores':0})
    (root/'run_status.json').write_text(json.dumps({'baseline':3,'status':'PREPARED_NOT_GPU_ACCEPTED','formal_episodes':0}))
    tasks=read(root/'tasks.json');cases=[]
    for t,i in PILOT:cases.append({'task_index':t,'init_index':i,'base_task_index':t%40,'dimension':'position' if t<40 else 'task','family':tasks[t]['family'],'task_name':tasks[t]['name']})
    write(root/'PILOT_PREREGISTERED.json',{'cases':cases,'diagnostic_only':True,'seed':PILOT_SEED,'flat_indices':[t*50+i for t,i in PILOT],'sampling_method':'Paired cases from earlier baseline2 pilot, no replacement based on scores, recorded before baseline3 inference','replacement_to_improve_scores':False})
    checkpoint=Path(a.checkpoint).resolve()
    write(root/'SERVER_CONTRACT.json',{'endpoint':'http://127.0.0.1:8003/v1/decide','identity_file':str(root/'native_server_identity.json'),'checkpoint':str(checkpoint),'official_server_sha256':sha(checkpoint/'serve_decide.py'),'environment_sha256':environment['environment_sha256'],'environment_freeze_file':environment['freeze_file'],'model_python':environment['python'],'backend':environment['backend'],'weights_verification_file':weight_receipt['receipt_file'],'weight_manifest_sha256':sha(here/'model_files_metadata.json')})
    # Do not freeze dynamic status/output files or import previous results.
    allowed={'.py','.json','.xml','.npz','.yaml'};excluded={'source_manifest.json','source_hashes.json','run_status.json'}
    frozen={str(f.relative_to(root)):sha(f) for f in sorted(root.rglob('*')) if f.is_file() and f.suffix in allowed and f.name not in excluded and (f.parent==root or f.is_relative_to(root/'source') or f.is_relative_to(root/'input') or f.is_relative_to(root/'libero_config'))}
    write(root/'source_manifest.json',{'hashes':frozen,'frozen_before_pilot':True,'baseline':3})
    print(json.dumps({'root':str(root),'status':'PREPARED_NOT_ACCEPTED','source_manifest_sha256':sha(root/'source_manifest.json'),'formal_started':False},indent=2))
if __name__=='__main__':main()

"""Create a new B4 runtime from the verified common simulation assets only."""
import argparse,json,subprocess,sys,shutil,hashlib,os
from pathlib import Path
from common import limit_threads,REPO,REVISION,MODEL,read,write,sha,PILOT,PILOT_SEED
limit_threads()
def main():
    p=argparse.ArgumentParser();p.add_argument('--reference-package',required=True);p.add_argument('--root',required=True);a=p.parse_args()
    package=Path(a.reference_package).resolve();root=Path(a.root).resolve();here=Path(__file__).resolve().parent
    if root.exists():raise RuntimeError('Choose a new runtime path; never overwrite an earlier freeze or pilot')
    for name,expected in read(here/'reference_package_hashes.json').items():
        if sha(package/name)!=expected:raise RuntimeError('Published reference asset/code mismatch: '+name)
    # Reuse only the path relocation and scene-binding preparation. This does
    # not import a model, read a key, make an API request, or start any queue.
    subprocess.run([sys.executable,str(package/'tools/prepare_run.py'),'--baseline','2','--run-root',str(root)],check=True)
    keep={'protocol.py','rm75_adapter.py','rm75_binding.py'}
    for file in root.glob('*.py'):
        if file.name not in keep:file.unlink() # Own newly created root only.
    for name in ['common.py','policy.py','rendering.py','resource_gate.py','local_client.py','controller.py','pose_solver.py','test_pose_fidelity.py','worker.py','serve.py','campaign.py','audit.py','test_offline.py','formal.py','acceptance.py','report.py','warmup.py']:
        shutil.copy2(here/name,root/name)
    shutil.copy2(here/'model_files_metadata.json',root/'model_files_metadata.json')
    # The shared B2 preparer intentionally forces OSMesa. Override only these
    # generated B4 copies; never edit the shared reference or physical code.
    old_gl="import os\nos.environ.update(PYOPENGL_PLATFORM='osmesa',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='softpipe')\n"
    for name in ['rm75_binding.py','rm75_adapter.py','protocol.py']:
        file=root/name;body=file.read_text();assert old_gl in body
        body=body.replace(old_gl,'from rendering import configure_backend\nconfigure_backend()\n')
        body=body.replace('"MUJOCO_GL":"osmesa"','"MUJOCO_GL":os.environ.get("BASELINE4_RENDER_BACKEND","osmesa")')
        compile(body,str(file),'exec');file.write_text(body)
    protocol_module=(root/'protocol.py').read_text().replace('MODEL = "jev-1.13.0"','MODEL = "matilda-decision-v1"')
    (root/'protocol.py').write_text(protocol_module)
    previous=read(root/'FROZEN_PROTOCOL.json')
    protocol={k:previous[k] for k in ['robot','dimensions','base_tasks','initial_states_per_condition','formal_scope_episodes','control_hz','physics_timestep_seconds','physics_steps_per_control_step','integrator','settling_control_steps','action_caps','rm75_neutral_home_joint_angles_rad','rm75_neutral_home_base_offset_m','rm75_neutral_home_site_rotation']}
    protocol.update(protocol_id='baseline4_matilda_decision_v1_rm75_rgb_v6_fast_primitive_repeat4',status='OFFLINE_PREPARATION_NOT_GPU_ACCEPTED',model=MODEL,model_repository=REPO,model_revision=REVISION,precision='BF16 backbone / FP32 readout',quantization=None,attention='official noncausal_full_attention',native_interface='matilda_decision_runtime.DecisionModel(cpu_threads=1) + system_one',
        official_libero_robot_policy_published=False,policy_provenance='Our zero-shot image-to-discrete-delta adaptation; no official Matilda LIBERO score claimed',observation='Actual RGB + official instruction + measured robot proprioception + last 3 commanded actions',privileged_object_geometry_exposed=False,official_goal_exposed=False,
        cameras=['agentview'],camera_resolution=[256,256],native_image_pixel_cap=1638400,image_orientation='MuJoCo Renderer upright RGB; no manual flip',model_batch_size=1,model_max_tokens=131072,model_token_budget=131072,render_backend=os.environ.get('BASELINE4_RENDER_BACKEND','osmesa'),software_render_driver='llvmpipe',
        action_space='One native 16-option Choice: six signed translations, six signed rotations, gripper open/close, hold, finish; one motion axis at a time',action_repeat=4,feedback_control_steps=4,policy_revision='V6: explicit new policy, not output-equivalent to V5; no historical scores merged',max_translation_norm_m=.006,max_rotation_norm_rad=.04,max_joint_target_delta_rad=.1,ik_iterations_per_start=2000,ik_solver='Local nonlinear 6D pose refinement in scratch data; one current-state warm start; existing final bounded FK gate retained',ik_restarts=0,
        advance_physics_during_inference=False,state_cache_refresh='mj_forward after each completed action/settling interval; qpos/qvel/time invariant',query_cadence_environment_steps=4,automatic_retries=0,response_cache=False,extra_dimensions_authorized=False,formal_launch_automatic=False,single_worker=True,threads_per_process=1,pilot_cases=PILOT,
        pilot_only=False,formal_requires_explicit_launch=True,pilot_watchdog_seconds=7200,request_timeout_seconds=300,pilot_sampling_seed=PILOT_SEED,pilot_sampling_method='Uniform random sample without replacement from all 4000 pairs, before first inference',finish_without_official_success='valid premature_finish failure',faults='Stop, preserve, quarantine; never count infrastructure faults as model failures',
        receipt_images='PNG SHA256 matched by local model server; initial/final PNG saved; full state trajectory allows offline replay; full input on infrastructure fault',sources=['https://huggingface.co/'+REPO+'/blob/'+REVISION+'/README.md','https://github.com/Zxy-MLlab/LIBERO-PRO'])
    protocol.update(protocol_id='baseline4_matilda_decision_v1_fast_v10_repeat4_bounded_ik',ik_solver='Unchanged local solver fast path up to24 iterations; only if iteration-limited, bound-aware trust-region fallback with remaining budget; same independent FK gate',ik_total_iteration_or_function_evaluation_budget=2000,ik_fast_path_iteration_limit=24)
    write(root/'FROZEN_PROTOCOL.json',protocol)
    previous_ref=read(root/'reference.json')
    ref={k:previous_ref[k] for k in ['official_code_root','official_code_revision','official_code_hashes_sha256','dataset_revision']}
    ref.update(baseline=4,target='80GB-class GPU model server plus CPU-only RM75 simulation; CUDA/ROCm require target acceptance',model_repo=REPO,model_revision=REVISION,imported_previous_formal_scores=0,reference_package=str(package),reference_package_hashes=read(here/'reference_package_hashes.json'))
    write(root/'reference.json',ref)
    write(root/'MIGRATION_PROVENANCE.json',{'baseline':4,'model_repository':REPO,'model_revision':REVISION,'reused':'Scene/robot binding, official input bytes, kinematics and native evaluator only','new':'Native noncausal BF16 model; one 16-option primitive Choice, repeat4 feedback; single-thread LLVM RGB/proprioception; persistent inference; independent image/target/repeat audit','imported_formal_scores':0})
    (root/'run_status.json').write_text(json.dumps({'baseline':4,'status':'PREPARED_NOT_GPU_ACCEPTED','formal_episodes':0}))
    tasks=read(root/'tasks.json');cases=[]
    for t,i in PILOT:cases.append({'task_index':t,'init_index':i,'base_task_index':t%40,'dimension':'position' if t<40 else 'task','family':tasks[t]['family'],'task_name':tasks[t]['name']})
    write(root/'PILOT_PREREGISTERED.json',{'cases':cases,'diagnostic_only':True,'seed':PILOT_SEED,'flat_indices':[t*50+i for t,i in PILOT],'sampling_method':'random.Random(20261016).sample(range(4000),3); flat index //50 -> task, %50 -> init; recorded before first inference','replacement_to_improve_scores':False})
    # Do not freeze dynamic status/output files or import previous results.
    allowed={'.py','.json','.xml','.npz','.yaml'};excluded={'source_manifest.json','source_hashes.json','run_status.json'}
    frozen={str(f.relative_to(root)):sha(f) for f in sorted(root.rglob('*')) if f.is_file() and f.suffix in allowed and f.name not in excluded and (f.parent==root or f.is_relative_to(root/'source') or f.is_relative_to(root/'input') or f.is_relative_to(root/'libero_config'))}
    write(root/'source_manifest.json',{'hashes':frozen,'frozen_before_pilot':True,'baseline':4})
    print(json.dumps({'root':str(root),'status':'PREPARED_NOT_ACCEPTED','source_manifest_sha256':sha(root/'source_manifest.json'),'formal_started':False},indent=2))
if __name__=='__main__':main()

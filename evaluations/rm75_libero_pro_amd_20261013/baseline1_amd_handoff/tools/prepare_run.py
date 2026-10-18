"""Create a fresh V8 placement campaign with explicit control semantics."""
import argparse
import ast
import json
from pathlib import Path
import shutil
import sys
from handoff_common import limit_threads,read,write,sha,freeze
from b1_runtime_contract import CLOCK_MODES,DEFAULT_CONTROL_CLOCK,control_protocol
from b1_place_geometry import patch_bridge,PLACE_REPAIR_VERSION
limit_threads()

def replace_function(text,name,body):
    tree=ast.parse(text);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    lines=text.splitlines(keepends=True)
    return ''.join(lines[:node.lineno-1])+body+'\n\n'+''.join(lines[node.end_lineno:])

def offline_video(text):
    # Preserve every actuator and mj_step statement; replace only observation/rendering.
    begin=text.index('        if record_video:\n',text.index('def run_episode'))
    end=text.index('        sim.operation=None',begin) if '        sim.operation=None' in text[begin:] else -1
    if end<0:
        # The exact original initializes operation on the line after renderer setup.
        end=text.index('        sim.operation = None',begin)
    text=text[:begin]+'''        video_states=[]
        next_video_time=float(sim.d.time)
        if record_video:
            metadata.update(video_mode='offline_actual_trajectory',trajectory_sampling_hz=25,inline_video_encoded=False)
            video_states.append((float(sim.d.time),sim.d.qpos.copy(),sim.d.qvel.copy(),sim.d.ctrl.copy()))
'''+text[end:]
    begin=text.index('                    if renderer and float(sim.d.time)')
    end=text.index('                q_now=',begin)
    text=text[:begin]+'''                    if record_video and float(sim.d.time)+1e-9>=next_video_time:
                        video_states.append((float(sim.d.time),sim.d.qpos.copy(),sim.d.qvel.copy(),sim.d.ctrl.copy()))
                        next_video_time+=1/25
'''+text[end:]
    text=text.replace('        if writer:writer.release()', '''        if 'video_states' in locals() and video_states:
            np.savez_compressed(output/'trajectory.npz',time=np.array([x[0] for x in video_states]),
                                qpos=np.stack([x[1] for x in video_states]),qvel=np.stack([x[2] for x in video_states]),ctrl=np.stack([x[3] for x in video_states]))
        if writer:writer.release()''')
    text=text.replace('str(output/"video.mp4") if record_video else None','None')
    text=text.replace("str(output/'video.mp4') if record_video else None",'None')
    return text

def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',type=int,choices=(1,2),required=True)
    p.add_argument('--run-root',required=True);p.add_argument('--baseline1-root')
    p.add_argument('--control-clock',choices=CLOCK_MODES,default=DEFAULT_CONTROL_CLOCK)
    p.add_argument('--acknowledge-new-control-protocol',action='store_true',help='Deprecated compatibility flag; reviewed fixed clock is now the default')
    args=p.parse_args();package=Path(__file__).resolve().parents[1];root=Path(args.run_root).resolve()
    if root.exists() and any(root.iterdir()):raise RuntimeError('Choose a new, empty run root; no overwrite or old score import')
    root.mkdir(parents=True,exist_ok=True)
    original=package/'original_runtime'
    for source in original.glob('*.py'):shutil.copy2(source,root/source.name)
    for sub in ('source','input'):shutil.copytree(original/sub,root/sub)
    official=package/'shared/official_code';meshes=package/'shared/robot_meshes'
    config=root/'libero_config';config.mkdir()
    data_root=official/'libero/libero'
    (config/'config.yaml').write_text('\n'.join(key+': '+json.dumps(str(value)) for key,value in {
        'assets':data_root/'assets','bddl_files':data_root/'bddl_files','benchmark_root':data_root,
        'datasets':root/'unused_training_datasets','init_states':data_root/'init_files'}.items())+'\n')
    replacements={
        '/root/autodl-tmp/rm_models/RM75/urdf/RM75-6F/meshes':str(meshes),
        '/root/autodl-tmp/baseline1_extra3_20261011/libero_config':str(config),
        '/root/autodl-tmp/baseline1_extra3_20261011/LIBERO_PRO':str(official),
        '/root/autodl-tmp/rm75work':str(root/'source'),'/root/autodl-tmp/LIBERO':str(official),
    }
    for file in list(root.glob('*.py'))+list((root/'source').glob('*.py'))+list((root/'source').glob('*.xml')):
        text=file.read_text()
        for before,after in replacements.items():text=text.replace(before,after.replace('\\','/'))
        file.write_text(text)
    tasks=read(original/'tasks.json')
    for index,task in enumerate(tasks):
        for key,folder in [('bddl','bddl'),('init_npy','init_numpy'),('init_original','init_original')]:
            if key not in task:continue
            suffix=Path(task[key]).suffix;new=package/'shared/benchmark_inputs'/folder/(f'{index:03d}'+suffix)
            old_hash=task.get(key+'_sha256',task.get('init_sha256') if key=='init_original' else None)
            if old_hash and sha(new)!=old_hash:raise RuntimeError('Bundled task bytes differ: '+key)
            task[key]=str(new)
    write(root/'tasks.json',tasks)
    common={'target':'AMD MI325X / ROCm','new_campaign':True,'imported_previous_formal_scores':0,
            'baseline':args.baseline,'official_code_root':str(official),
            'official_code_revision':'eafdb809426b13153aa1e4c42d6601844217dfec',
            'official_code_hashes_sha256':sha(official/'CODE_HASHES.json'),
            'dataset_revision':'c86fc3b8293185a6f373677018ff3e37f8391602',
            'migration_changes':['Paths and live process identity','ROCm model service','CPU offline video and HIP telemetry'],
            'policy_and_physics_budget_changed':False,'package':str(package)}
    if args.baseline==1:
        common.update(target='AMD MI325X / MI355X ROCm',control_clock=args.control_clock,
                      control_semantics_changed=(args.control_clock=='fixed-0.96'),
                      policy_and_physics_budget_changed=(args.control_clock=='fixed-0.96'))
    write(root/'MIGRATION_PROVENANCE.json',common)
    write(root/'migration_tool_hashes.json',{str(file):sha(file) for file in (package/'tools').glob('*.py')})
    source_guard='''    for filename,expected in json.loads((Path(root)/'migration_tool_hashes.json').read_text()).items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('Frozen migration helper changed: '+filename)
'''
    if args.baseline==1:
        write(root/'CONTROL_PROTOCOL.json',control_protocol(args.control_clock))
        shutil.copy2(package/'tools/b1_runtime_contract.py',root/'b1_runtime_contract.py')
        shutil.copy2(package/'tools/handoff_common.py',root/'handoff_common.py')
        shutil.copy2(package/'tools/b1_place_geometry.py',root/'b1_place_geometry.py')
        bridge_file=root/'source/libero_bridge.py'
        bridge_file.write_text(patch_bridge(bridge_file.read_text()))
        for name in ('manifest.json','RUN_SCOPE_TWO_PERTURBATIONS.json','v6_validation_plan.json','phase_plan.json','numerical_repair_provenance.json','ik_kinematics_equivalence_proof.json'):
            if (original/name).exists():shutil.copy2(original/name,root/name)
        manifest=read(root/'manifest.json');manifest.update(common,model_service_pid=None,model_checkpoint=None,
            results_reuse=False,video_mode='offline_actual_trajectory',monitoring='server fault gates plus senior-owned monitor',
            control_clock=args.control_clock,platform_revision='AMD_PLACE_REPAIR_V8_20261018',placement_controller=PLACE_REPAIR_VERSION,cross_device_matching_required=False,
            comparison_group='RM75_AMD_'+args.control_clock,old_nvidia_scores_merge_allowed=False)
        write(root/'manifest.json',manifest)
        text=(root/'baseline1_v3_integrity.py').read_text()
        text=replace_function(text,'verify_official_code', '''def verify_official_code(root):
    manifest=json.loads((Path(root)/'manifest.json').read_text())
    repo=Path(manifest['official_code_root'])
    if (repo/'EXPORTED_REVISION.txt').read_text().strip()!=manifest['official_code_revision']:
        raise RuntimeError('Exported official source revision differs')
    if digest(repo/'CODE_HASHES.json')!=manifest['official_code_hashes_sha256']:
        raise RuntimeError('Official source hash inventory changed')
    for name,expected in json.loads((repo/'CODE_HASHES.json').read_text()).items():
        if digest(repo/name)!=expected:raise RuntimeError('Official source code changed: '+name)
    return manifest['official_code_revision']''')
        text=text.replace('    return True\n\n\ndef verify_task',source_guard+'    return True\n\n\ndef verify_task',1)
        marker="    service=json.loads((root/'model_service_source_snapshot.json').read_text())"
        assert text.count(marker)==1
        text=text.replace(marker,"    if not snap.get('runtime_fingerprint') or health.get('runtime_fingerprint')!=snap['runtime_fingerprint']:\n        raise RuntimeError('Frozen model runtime fingerprint changed')\n"+marker,1)
        (root/'baseline1_v3_integrity.py').write_text(text)
        for name in ('rm75_pro_interface.py','v5_adapter_reference.py'):
            text=offline_video((root/name).read_text())
            # All observation vectors already share this runtime origin. Record
            # both frames so a relative TCP above 1m is not mistaken for world Z.
            old='"tcp_xyz":(tcp-z).tolist(),"cube_xyz":(src-z).tolist(),'
            assert text.count(old)==1
            text=text.replace(old,'"coordinate_frame":"support_relative","support_origin_world_xyz_m":z.tolist(),"tcp_world_xyz_m":tcp.tolist(),"source_world_xyz_m":src.tolist(),"target_center_world_xyz_m":target.tolist(),'+old,1)
            old='        # A target above the support plane requires a correspondingly safe carry height.\n        if result["intent"] in ("lift","carry"):\n            target[2]=max(target[2],sim.goal_point()[2]+.16)\n'
            assert text.count(old)==1
            text=text.replace(old,'        # The dependent motor request already saw this exact target.\n',1)
            if text.count('"MUJOCO_GL":"egl"')!=1:raise RuntimeError('Original renderer block changed')
            text=text.replace('"MUJOCO_GL":"egl"','"MUJOCO_GL":"osmesa"',1)
            text=text.replace('import os\n','import os\nfrom b1_runtime_contract import configure_cpu_renderer,validate_clock,control_frames,record_control\nconfigure_cpu_renderer()\n',1)
            marker='    output.mkdir(parents=True,exist_ok=False)\n'
            assert text.count(marker)==1
            text=text.replace(marker,marker+"    control_protocol=validate_clock(json.loads((Path(root)/'CONTROL_PROTOCOL.json').read_text()))\n",1)
            marker="        (output/'binding.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))"
            assert text.count(marker)==1
            text=text.replace(marker,"        metadata.update(control_clock=control_protocol['mode'],control_protocol=control_protocol,execution_revision=8 if control_protocol['new_protocol'] else 6,controller_duration='fixed_0.96_seconds' if control_protocol['new_protocol'] else 'actual_inference_time_plus_reused_HTTP_duration')\n"+marker,1)
            marker='                record={"step":step'
            assert text.count(marker)==1
            text=text.replace(marker,"                actuation_duration=.96 if control_protocol['mode']=='fixed-0.96' else dt\n"+marker,1)
            text=text.replace('"controller_duration_s":dt,','"controller_duration_s":actuation_duration,"latency_duration_s":dt,',1)
            marker='                n=max(1,min(int(round(dt/(8*sim.m.opt.timestep))),60))'
            assert text.count(marker)==1
            text=text.replace(marker,'                n=control_frames(dt,float(sim.m.opt.timestep),control_protocol)',1)
            # Record solver evidence without changing the target, solver or actuator statements.
            marker='                    if bad_ik>=5:reason="unreachable_target"; break'
            assert text.count(marker)==1
            text=text.replace(marker,'                    record_control(output,step=step,sim=sim,q_now=q_now,q_goal=q_goal,error=error,target=sim.tcp()+offset,bad_ik=bad_ik,held=False)\n'+marker,1)
            marker='                    q_goal=q_now.copy(); error=0.; motor=dict(motor); motor["fingers"]="close"'
            assert text.count(marker)==1
            text=text.replace(marker,marker+'\n                    record_control(output,step=step,sim=sim,q_now=q_now,q_goal=q_goal,error=error,target=sim.tcp(),bad_ik=bad_ik,held=True)',1)
            (root/name).write_text(text)
        text=(root/'rm75_pro_queue.py').read_text().replace('import argparse','import urllib.request\nimport argparse',1)
        assert text.count("MUJOCO_GL='egl'")==1
        text=text.replace("MUJOCO_GL='egl'","MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa'",1)
        old="""sample=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu',
                                                       '--format=csv,noheader,nounits'],text=True,timeout=10)
                        memory,use=[int(s.strip()) for s in sample.strip().split(',')]"""
        new="""with urllib.request.urlopen('http://127.0.0.1:8899/health',timeout=10) as response: sample=json.load(response)
                        memory,use=int(sample['allocated_mib']),None"""
        if old not in text:raise RuntimeError('Original GPU telemetry block changed; manual review required')
        text=text.replace(old,new).replace("'gpu_peak_total_used_mib':", "'gpu_peak_model_allocated_mib':").replace("'total_gpu_used_mib'","'model_allocated_mib'")
        text=text.replace('            while (base/f\'init_{init_index:02d}_attempt_{attempt}\').exists():attempt+=1',
            "            if (base/f'init_{init_index:02d}_attempt_{attempt}').exists():\n                raise RuntimeError('Uncompleted prior output exists; preserve and diagnose before any recovery')")
        (root/'rm75_pro_queue_core.py').write_text(text)
        (root/'rm75_pro_queue.py').write_text('''"""Guarded public formal queue entry. The core is private implementation."""
import argparse
import runpy
from pathlib import Path
from b1_runtime_contract import configure_cpu_renderer,require_acceptance
configure_cpu_renderer()
p=argparse.ArgumentParser();p.add_argument('--root',required=True)
p.add_argument('--stage',choices=['evaluation'],required=True)
p.add_argument('--phase',choices=['phase1_position_task'],required=True)
p.add_argument('--episodes',type=int,choices=[50],default=50)
args=p.parse_args();root=Path(args.root).resolve()
from baseline1_v3_integrity import verify_sources,verify_model,verify_official_code
verify_sources(root);verify_official_code(root);verify_model(root)
require_acceptance(root,require_final=True)
runpy.run_path(str(root/'rm75_pro_queue_core.py'),run_name='__main__')
''')
        # Exercise the actual private queue fault engine against fake workers,
        # never disable the public entry's numerical/acceptance gate.
        guard=root/'test_baseline1_phase_fault_guard.py'
        guard_text=guard.read_text().replace("shutil.copy2(workspace/'rm75_pro_queue.py',root/'rm75_pro_queue.py')",
            "shutil.copy2(workspace/'rm75_pro_queue_core.py',root/'rm75_pro_queue.py')",1)
        guard.write_text(guard_text)
        (root/'coordinate_split_v3.py').write_text((package/'tools/b1_coordinator.py').read_text())
        write(root/'run_status.json',{'status':'PREPARED_NEW_AMD_CAMPAIGN','planned_episodes':4000})
    else:
        for name in ('FROZEN_PROTOCOL.json','PILOT_PREREGISTERED.json'):shutil.copy2(original/name,root/name)
        protocol=read(root/'FROZEN_PROTOCOL.json');protocol.update(protocol_id=root.name,
            status='AMD_MIGRATION_REQUIRES_FRESH_ACCEPTANCE',cloud_resume_authorized=True,
            formal_launch_authorized_by_this_step=False,api_route='TYPESAFE_PROXY or direct verified TLS',
            infrastructure_watchdog_note='Existing action budget and per-case watchdog preserved')
        write(root/'FROZEN_PROTOCOL.json',protocol)
        b1=Path(args.baseline1_root).resolve() if args.baseline1_root else None
        write(root/'reference.json',{**common,'baseline1_root':str(b1) if b1 else None,
             'baseline1_manifest_sha256':sha(b1/'manifest.json') if b1 else None,'standalone_cpu_validation_allowed':b1 is None})
        text=(root/'queue.py').read_text()
        old="    b1=Path(ref['baseline1_root'])"
        text=text.replace(old,"    if not ref.get('baseline1_root'): return {'healthy':True,'baseline1_configured':False,'gpu_access_disabled':True}\n"+old)
        old_modes="choices=('offline','pilot','summary')"
        if text.count(old_modes)!=1:raise RuntimeError('Historical CLI modes changed; review before migration')
        text=text.replace(old_modes,"choices=('offline','summary')",1)
        # Keep the historical queue.py in original_runtime only. A queue.py
        # beside worker.py shadows Python's stdlib queue and breaks otherwise
        # unrelated dependencies (e.g. concurrent.futures.ThreadPoolExecutor).
        (root/'baseline2_offline_queue.py').write_text(text)
        assert (root/'queue.py').resolve().is_relative_to(root)
        (root/'queue.py').unlink()
        (root/'validate_before_resume.py').write_text(
            "raise SystemExit('Historical automatic resume entry point is retired; follow the package README and b2_campaign.py acceptance/funding gates')\n")
        text=(root/'worker.py').read_text()
        text=text.replace('import argparse','import hashlib\nimport argparse',1)
        text=text.replace('    return digest(root / "source_manifest.json")',source_guard+'    return digest(root / "source_manifest.json")',1)
        official_guard='''    ref=json.loads((root/'reference.json').read_text())
    repo=Path(ref['official_code_root'])
    if digest(repo/'CODE_HASHES.json')!=ref['official_code_hashes_sha256']:
        raise InterfaceFault('Official source inventory drift')
    if (repo/'EXPORTED_REVISION.txt').read_text().strip()!=ref['official_code_revision']:
        raise InterfaceFault('Official source revision drift')
    for name,expected in json.loads((repo/'CODE_HASHES.json').read_text()).items():
        if digest(repo/name)!=expected:raise InterfaceFault('Official source drift: '+name)
'''
        text=text.replace('    return digest(root / "source_manifest.json")',official_guard+'    return digest(root / "source_manifest.json")',1)
        text=text.replace("credential = Path('/root/autodl-tmp/baseline2_prepare_20261012/credentials/typesafe.key')",
            "credential = Path(os.environ['TYPESAFE_API_KEY_FILE']).expanduser()")
        text=text.replace("proxy='http://127.0.0.1:17890'","proxy=os.environ.get('TYPESAFE_PROXY') or None")
        text=text.replace('"not_formal_metrics": True','"not_formal_metrics": os.environ.get("BASELINE2_CAMPAIGN_MODE") != "formal"',1)
        (root/'worker.py').write_text(text)
        text=(root/'test_runtime_chain.py').read_text()
        text=text.replace("    atomic_json(root/'REQUEST_CHAIN_VALIDATED.json',value)",
            "    from protocol import digest\n    value['source_manifest_sha256']=digest(root/'source_manifest.json')\n    atomic_json(root/'REQUEST_CHAIN_VALIDATED.json',value)")
        (root/'test_runtime_chain.py').write_text(text)
        text=(root/'cloud_client.py').read_text()
        marker='    def decide(self, state, questions):\n'
        guard='''    def decide(self, state, questions):
        limit=os.environ.get('BASELINE2_EPISODE_SPEND_LIMIT_USD')
        if limit is not None and self.transport is None:
            # Reserve one maximum-context request; no partial episode is scored
            # when the owner budget is reached. Actual cost still uses receipts.
            if self.input_tokens*.042/1e6 + 65536*.042/1e6 > float(limit):
                raise CloudFault('Declared API spending limit reached; no request sent')
'''
        assert marker in text
        text=text.replace(marker,guard,1)
        text=text.replace('import http.client','from cost_accounting import before_request, after_response\nimport http.client',1)
        text=text.replace('        self.requests += 1','        before_request(self)\n        self.requests += 1',1)
        append_hook='                f.flush(); os.fsync(f.fileno())'
        if text.count(append_hook)!=1:raise RuntimeError('Receipt append hook changed; review before patching')
        text=text.replace(append_hook,append_hook+'\n        if self.transport is None:after_response(self,event)',1)
        (root/'cloud_client.py').write_text(text)
        for name in ('cost_accounting.py','handoff_common.py'):shutil.copy2(package/'tools'/name,root/name)
        # This old test stubs _send, never HTTPS. Mock only accounting hooks
        # inside its raw-malformed-response test. Separate shipped regressions
        # exercise the real accounting hooks and prove refusal before HTTP.
        test=root/'test_protocol.py';text=test.read_text()
        node=next(n for n in ast.walk(ast.parse(text)) if isinstance(n,ast.FunctionDef)
            and n.name=='test_malformed_http_json_and_nonfinite_reply_keep_raw_body')
        lines=text.splitlines(keepends=True)
        body=''.join('    '+line for line in lines[node.lineno:node.end_lineno])
        wrapper="        from unittest.mock import patch\n        with patch('cloud_client.before_request'), patch('cloud_client.after_response'):\n"
        test.write_text(''.join(lines[:node.lineno])+wrapper+body+''.join(lines[node.end_lineno:]))
    freeze(root,args.baseline)
    print(json.dumps({'status':'PREPARED_NOT_RUNTIME_ACCEPTED','root':str(root),'baseline':args.baseline,'imported_formal_scores':0},indent=2))

if __name__=='__main__':main()


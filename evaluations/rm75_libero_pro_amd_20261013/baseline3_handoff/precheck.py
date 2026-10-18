"""Run target acceptance checks without calling the model or starting a pilot."""
from common import limit_threads,read,write,verify_runtime,sha
limit_threads()
import argparse,subprocess,sys,time,traceback
from pathlib import Path
def main(root):
    from resource_gate import simulation_gate
    simulation_gate()
    began=time.monotonic();verify_runtime(root)
    try:
        for script in ['test_policy.py','test_pose_fidelity.py','check_projection.py','check_front_projection.py','check_interfaces.py']:
            write(root/'PRECHECK_PROGRESS.json',dict(stage=script,model_calls=0,formal_started=False))
            cmd=[sys.executable,str(root/script)]
            if script!='test_policy.py':cmd+=['--root',str(root)]
            subprocess.run(cmd,check=True)
        write(root/'PRECHECKS_PASS.json',dict(status='PASS',wall_seconds=time.monotonic()-began,
            source_manifest_sha256=verify_runtime(root),real_scene_conditions=80,initial_states_checked=4000,
            pose_directions=12,model_calls=0,scored_episodes=0,formal_started=False))
    except BaseException as e:
        write(root/'PRECHECK_FAULT.json',dict(error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc()));raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();main(Path(a.root).resolve())

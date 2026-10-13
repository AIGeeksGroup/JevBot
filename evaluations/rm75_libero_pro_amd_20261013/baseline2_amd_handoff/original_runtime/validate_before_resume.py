import subprocess,sys,json
from pathlib import Path
root=Path('/root/autodl-tmp/baseline2_rm75_jev113_v5_20261013')
old=Path('/root/autodl-tmp/baseline2_rm75_jev113_v3_20261012')
subprocess.run([sys.executable,'-m','unittest','-v','test_protocol'],cwd=root,check=True)
subprocess.run([sys.executable,str(root/'test_saved_servo.py'),'--root',str(root),'--old',str(old)],cwd=root,check=True)
subprocess.run([sys.executable,str(root/'test_runtime_chain.py'),'--root',str(root)],cwd=root,check=True)
subprocess.run([sys.executable,str(root/'queue.py'),'--root',str(root),'--mode','offline'],cwd=root,check=True)
blocked=subprocess.run([sys.executable,str(root/'queue.py'),'--root',str(root),'--mode','pilot'],cwd=root,capture_output=True,text=True)
assert blocked.returncode!=0 and 'explicitly authorizes recovery' in blocked.stdout
(root/'V5_READY_NO_CLOUD_RESUME.json').write_text(json.dumps({'status':'OFFLINE_PASS_CLOUD_RESUME_REQUIRES_USER_DECISION','new_cloud_requests':0,'paid_recovery_gate_test':'PASS'}))

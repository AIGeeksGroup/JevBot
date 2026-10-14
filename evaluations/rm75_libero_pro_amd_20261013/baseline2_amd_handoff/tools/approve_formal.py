"""Record the operator's completed pilot review; never runs or pays for a model."""
import argparse
from pathlib import Path
from handoff_common import read,write,sha
from cost_accounting import policy,budget_status,now,forecast
p=argparse.ArgumentParser();p.add_argument('--run-root',required=True);p.add_argument('--reviewer',required=True)
p.add_argument('--confirm-video-and-control-review',action='store_true',required=True)
p.add_argument('--confirm-no-unresolved-code-bugs',action='store_true',required=True)
a=p.parse_args();root=Path(a.run_root).resolve()
if policy(root).get('pilot_only_authorization'):
    raise RuntimeError('Pilot-only allowance cannot authorize formal review; verified provider funding and owner approval required')
source=sha(root/'source_manifest.json')
for name in ('INTERFACE_VALIDATED.json','REQUEST_CHAIN_VALIDATED.json','INDEPENDENT_AUDIT_PASS.json','SERVO_TARGET_AUDIT_PASS.json'):
    marker=read(root/name);assert marker['status']=='PASS' and marker['source_manifest_sha256']==source,name
assert read(root/'PILOT_COMPLETE.json')['status']=='COMPLETE'
assert read(root/'PILOT_SUMMARY.json')['valid_completed']==3
for i in range(1,4):
    qa=read(root/'pilot'/f'case_{i:02d}'/'VIDEO_QA_PASS.json');assert qa['status']=='PASS' and qa['gpu_used'] is False
for name in ('pilot/UNRESOLVED_FAULT.json','formal/UNRESOLVED_FAULT.json','STOPPED_FOR_INFRASTRUCTURE.json'):
    assert not (root/name).exists(),'Unresolved attempt: '+name
assert budget_status(root)['unpriced_requests']==0
samples=[read(root/'pilot'/f'case_{i:02d}'/'result.json') for i in range(1,4)]
tasks=read(root/'tasks.json');cases=[{'family':tasks[t]['family']} for t in range(80) for init in range(50)]
plan=forecast(root,cases,samples)
write(root/'FORMAL_READY.json',{'status':'PASS','source_manifest_sha256':source,'reviewer':a.reviewer,
    'reviewed_at_beijing':now(),'video_and_control_review_confirmed':True,'no_unresolved_code_bugs_confirmed':True,
    'budget_policy_sha256':sha(root/'BUDGET_POLICY.json'),'budget_forecast':plan,'formal_started':False})
print({'status':'FORMAL_REVIEW_PASS','formal_started':False})

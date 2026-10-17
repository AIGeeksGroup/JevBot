"""Fixed-three complete-episode pilot; never dispatch a formal campaign."""
import argparse,datetime,json,statistics,subprocess,sys,time,os,signal,shutil
from pathlib import Path
from common import limit_threads,read,write,append,verify_runtime,PILOT
limit_threads()
def report(root):
    attempts=[]
    if (root/'PILOT_ATTEMPTS.jsonl').exists():attempts=[json.loads(x) for x in (root/'PILOT_ATTEMPTS.jsonl').read_text().splitlines()]
    valid=[x['result'] for x in attempts if x['result'].get('metric_eligible') and x['result']['status']=='VALID_EPISODE']
    times=[x['wall_seconds'] for x in valid]
    result={'status':'PILOT_AUDIT_ACCEPTED' if (root/'PILOT_ACCEPTED.json').exists() else 'PILOT_RESULTS_REQUIRE_AUDIT','valid_complete_episodes':len(valid),'successes':sum(x['success'] for x in valid),'attempts':len(attempts),'planned_pilot_episodes':3,'formal_completed':0,'formal_planned':4000,'external_api_cost_usd':0.,'timing_basis':'Complete real GPU + simulation episodes only; excludes install/download/model load and offline tests','full_episode_wall_seconds':times,'mean_complete_episode_wall_seconds':statistics.mean(times) if times else None,'naive_4000_episode_days':statistics.mean(times)*4000/86400 if len(times)==3 else None,'estimate_limitations':'Only three preregistered random cases (Object/Spatial), no Goal/Long coverage; early model finish is not representative of full-cap episodes. Do not promise an exact completion date.'}
    result['episodes']=[{'task_index':x['task_index'],'init_index':x['init_index'],'success':x['success'],'termination':x['termination'],'wall_seconds':x['wall_seconds'],'control_steps':x['control']['control_steps'],'at_action_cap':x['control']['control_steps']==x['max_control_steps'],'logical_requests':x['model']['logical_requests'],'forward_batches':x['model']['forward_batches'],'question_count':x['model']['question_count'],'input_tokens':x['model']['input_tokens'],'model_wall_seconds':x['model']['model_wall_seconds']} for x in valid]
    write(root/'PILOT_SUMMARY.json',result)
    text=['# baseline4 三题测试报告','',f"有效完整回合：{len(valid)}/3；成功：{result['successes']}。正式回合：0/4000。",'','模型：Maincode/matilda-decision-v1，官方 BF16 原精度与非因果完整注意力。','',f"完整回合实测耗时（秒）：{times or '尚无 GPU 完整回合'}。",'','三题不覆盖所有任务族。未完成真实 GPU 回合时不输出预计测评天数。','',json.dumps(result,ensure_ascii=False,indent=2)]
    (root/'REPORT_BASELINE4.md').write_text('\n'.join(text),encoding='utf-8');return result
def pilot(root):
    verify_runtime(root)
    from resource_gate import simulation_gate
    simulation_gate()
    if (root/'PILOT_ATTEMPTS.jsonl').exists():raise RuntimeError('Prior pilot exists; preserve it. Diagnose infrastructure faults before preparing a new version. Never reroll valid failures.')
    import urllib.request
    with urllib.request.urlopen('http://127.0.0.1:8904/health',timeout=10) as r:health=json.load(r)
    if health.get('status')!='READY' or health.get('source_manifest_sha256')!=verify_runtime(root):raise RuntimeError('Matching native model service not ready')
    os.environ['BASELINE4_CAMPAIGN_MODE']='pilot'
    (root/'pilot').mkdir(exist_ok=False)
    for number,(task,init) in enumerate(PILOT,1):
        if shutil.disk_usage(root).free<4*2**30:raise RuntimeError('Stop before disk reserve exhausted')
        output=root/'pilot'/f'case_{number:02d}'
        command=[sys.executable,str(root/'worker.py'),'--root',str(root),'--task-index',str(task),'--init-index',str(init),'--output',str(output)]
        began=time.monotonic()
        with (root/'pilot'/f'case_{number:02d}.log').open('x') as log:
            p=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            start=(Path('/proc')/str(p.pid)/'stat').read_text().rsplit(')',1)[1].split()[19]
            write(root/'active_worker.json',{'pid':p.pid,'start_ticks':start,'task_index':task,'init_index':init,'output':str(output)})
            try:code=p.wait(timeout=read(root/'FROZEN_PROTOCOL.json')['pilot_watchdog_seconds'])
            except BaseException:
                stat=Path('/proc')/str(p.pid)/'stat'
                if stat.exists() and stat.read_text().rsplit(')',1)[1].split()[19]==start and os.getpgid(p.pid)==p.pid:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=20)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                write(root/'PILOT_STOPPED.json',{'reason':'Watchdog or queue interruption; preserve and diagnose','task_index':task,'init_index':init,'output':str(output)})
                raise
            finally:write(root/'active_worker.json',{'state':'NONE','last_worker_exit':p.poll()})
        result=read(output/'result.json') if (output/'result.json').exists() else {'status':'INFRASTRUCTURE_FAULT','metric_eligible':False,'error':'Missing result receipt'}
        append(root/'PILOT_ATTEMPTS.jsonl',{'case':{'task_index':task,'init_index':init},'output':str(output),'result':result,'queue_wall_seconds':time.monotonic()-began,'worker_exit':code})
        report(root)
        if code or result['status']!='VALID_EPISODE' or not result['metric_eligible']:
            write(root/'PILOT_STOPPED.json',{'reason':'Worker/interface/model fault; preserve and diagnose','task_index':task,'init_index':init,'output':str(output)});raise RuntimeError('Pilot stopped; no automatic rerun')
    write(root/'PILOT_COMPLETE.json',{'status':'THREE_EPISODES_COMPLETE_AUDIT_PENDING','valid_complete_episodes':3,'formal_started':False})
    subprocess.run([sys.executable,str(root/'audit.py'),'--root',str(root)],check=True)
    report(root)
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('mode',choices=['pilot','summary']);a=p.parse_args();root=Path(a.root).resolve()
    if a.mode=='pilot':
        from formal import campaign_lock
        with campaign_lock(root):pilot(root)
    else:print(json.dumps(report(root),indent=2))
if __name__=='__main__':main()

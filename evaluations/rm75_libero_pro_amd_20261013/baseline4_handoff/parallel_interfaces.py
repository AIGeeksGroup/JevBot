"""Optional parallel CPU-only preflight; scored episodes remain single-worker."""
import argparse,os,signal,subprocess,sys,time
from pathlib import Path
from common import limit_threads,read,write,verify_runtime,sha
limit_threads()
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='softpipe')

def main(root,requested):
    from resource_gate import simulation_gate,available_ram
    simulation_gate();source=verify_runtime(root);active={};records=[];next_task=0
    quota=Path('/sys/fs/cgroup/cpu.max').read_text().split();cores=os.cpu_count() if quota[0]=='max' else max(1,int(quota[0])//int(quota[1]))
    jobs=max(1,min(requested,cores,max(1,int(available_ram()/2**30-3)//3)))
    def stop(item):
        proc=item['proc'];p=Path('/proc')/str(proc.pid)/'stat'
        if proc.poll() is not None:return
        if not p.exists() or p.read_text().rsplit(')',1)[1].split()[19]!=item['ticks'] or os.getpgid(proc.pid)!=proc.pid:raise RuntimeError('Preflight worker identity changed')
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            if p.exists() and p.read_text().rsplit(')',1)[1].split()[19]==item['ticks']:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    try:
        while next_task<80 or active:
            while next_task<80 and len(active)<jobs:
                t=next_task;next_task+=1;output=root/'interface_acceptance'/f'task_{t:03d}_init_00';output.parent.mkdir(parents=True,exist_ok=True)
                if output.exists():raise RuntimeError('Never overwrite existing interface output')
                log=output.with_suffix('.log').open('x')
                proc=subprocess.Popen([sys.executable,str(root/'worker.py'),'--root',str(root),'--task-index',str(t),'--init-index','0','--output',str(output),'--interface-only'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                ticks=(Path('/proc')/str(proc.pid)/'stat').read_text().rsplit(')',1)[1].split()[19]
                active[t]={'proc':proc,'ticks':ticks,'output':output,'log':log,'began':time.monotonic()}
            changed=False
            for t,item in list(active.items()):
                code=item['proc'].poll()
                if code is None:
                    if time.monotonic()-item['began']>240:raise RuntimeError('Interface preflight exceeded 240 seconds: '+str(t))
                    continue
                item['log'].close();output=item['output'];r=read(output/'result.json') if (output/'result.json').exists() else {}
                if code or r.get('status')!='INTERFACE_PASS' or r.get('source_manifest_sha256')!=source or any(r.get('mujoco_warnings',{}).values()):
                    write(root/'INTERFACE_ACCEPTANCE_FAULT.json',{'task_index':t,'result':r,'worker_exit':code,'output':str(output)});raise RuntimeError('Interface acceptance stopped')
                assert r['counterfactual_goal_leakage_check']=='PASS' and r['initial_nonrobot_exact_match']
                records.append({'task_index':t,'family':r['family'],'counterfactual_goal_leakage_check':'PASS','initial_nonrobot_exact_match':True});del active[t];changed=True
                write(root/'INTERFACE_ACCEPTANCE_PROGRESS.json',{'completed':len(records),'planned':80,'last_task':t,'preflight_workers':jobs,'scored_workers':1})
            write(root/'interface_active_workers.json',{'workers':[{'task_index':t,'pid':x['proc'].pid,'start_ticks':x['ticks'],'output':str(x['output'])} for t,x in active.items()]})
            if not changed:time.sleep(.1)
        assert {r['task_index'] for r in records}==set(range(80))
        value={'status':'PASS','conditions':80,'model_requests':0,'source_manifest_sha256':source,'diagnostic_orchestrator_sha256':sha(Path(__file__)),'preflight_workers':jobs,'scored_workers':1,'records':sorted(records,key=lambda x:x['task_index'])}
        write(root/'FULL_INTERFACE_AUDIT_PASS.json',value);return value
    finally:
        for item in active.values():
            stop(item);item['log'].close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--workers',type=int,choices=range(1,5),default=1);a=p.parse_args()
    def interrupted(*_):raise RuntimeError('Preflight intentionally interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    from formal import campaign_lock
    with campaign_lock(Path(a.root).resolve()):value=main(Path(a.root).resolve(),a.workers)
    print(__import__('json').dumps(value,indent=2))

"""Separate robot groups; smoke results never fill the formal main table."""
import argparse,csv,hashlib,json,re,statistics,html
from pathlib import Path
def references(folder):
    meta=json.loads((folder/'SOURCE.json').read_text());raw=(folder/'LIBERO_PRO_README.md').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=meta['readme_sha256']:raise ValueError('Public snapshot changed')
    rows=[]
    for markup in re.findall(r'<tr\b[^>]*>(.*?)</tr>',raw.decode(),re.S):
        c=[html.unescape(re.sub('<[^>]*>','',x)).strip() for x in re.findall(r'<td\b[^>]*>(.*?)</td>',markup,re.S)]
        if len(c)!=22 or c[0] not in {'OpenVLA','Pi0','Pi0.5','Molmoact','NORA','x-VLA'}:continue
        v=[None if x=='-' else float(x) for x in c[1:]];pos=[v[j*5+1] for j in range(4)];task=[v[j*5+3] for j in range(4)]
        rows.append(dict(group='Published Panda reference; no cross-group ranking',method=c[0],robot='Panda',input='Published method-specific input',position_percent=100*statistics.mean(pos),task_percent=100*statistics.mean(task),position_task_mean_percent=100*statistics.mean(pos+task),formal_valid_episodes=None,provenance='Our macro average of the eight Pos/Task cells, not the five-dimension Total',source=meta['source_url']))
    if len(rows)!=6:raise ValueError('Unexpected official leaderboard schema')
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument('--b4-summary');p.add_argument('--output',required=True);a=p.parse_args();here=Path(__file__).resolve().parent;rows=[]
    for name,obs in [('baseline1 / open FP4 policy','Geometry + text; method-specific control'),('baseline2 / TypeSafe jev-1.13.0','Geometry + text; native closed-source API'),('baseline3 / AutoTrust JEV-27B-VL','Not configured'),('baseline4 / Matilda Decision v1 + our adapter','RGB + instruction + proprioception; native Choice')]:
        rows.append(dict(group='RM75 experiments (this work)',method=name,robot='RM75',input=obs,position_percent=None,task_percent=None,position_task_mean_percent=None,formal_valid_episodes=0,provenance='Pending complete accepted evaluation; smoke excluded',source=''))
    if a.b4_summary:
        v=json.loads(Path(a.b4_summary).read_text())
        if v.get('complete_verified') and v.get('completed_valid')==4000 and v.get('planned')==4000 and v.get('quarantined_faults')==0:
            for d in ['position','task']:
                g=[x for x in v['groups'] if x['dimension']==d]
                if len(g)!=4 or any(x['completed_valid']!=500 for x in g):raise ValueError('Bad formal summary')
                rows[-1][d+'_percent']=100*sum(x['successes'] for x in g)/2000
            rows[-1].update(position_task_mean_percent=100*v['main_table_success_rate'],formal_valid_episodes=4000,provenance='4000 unique formal pairs; source_manifest_sha256='+v['source_manifest_sha256'])
    rows+=references(here/'comparison_sources');out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    (out/'MAIN_TABLE.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'MAIN_TABLE.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    columns=['group','method','robot','position_percent','task_percent','position_task_mean_percent'];lines=['# 分组主实验表（模板）','','RM75 实测与公开 Panda 文献参考值分组，不跨组排名。各方法保留自己的输入、策略和预算，属于完整系统比较；三题 smoke 不填主表。','','| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    for r in rows:lines.append('| '+' | '.join('—' if r[k] is None else str(r[k]) for k in columns)+' |')
    lines+=['','Panda 两扰动指标由固定官方 README 的四任务族 Pos/Task 八个格子等权平均得到，不能当作榜单五扰动 Total。baseline1/2/3 完整验收后再填自己的正式成绩。']
    (out/'MAIN_TABLE.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':main()

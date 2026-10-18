"""Collect comparable native outputs from an already running loopback service."""
import argparse
import json
from pathlib import Path
import urllib.request
from handoff_common import limit_threads, read, write, sha
from golden_model_check import http_request


def main():
    limit_threads()
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--package',default=str(Path(__file__).resolve().parents[1]))
    args=p.parse_args();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    package=Path(args.package).resolve();inputs=package/'shared/model_golden_queries.json'
    cases=read(inputs)['cases'];assert len(cases)==18
    with urllib.request.urlopen('http://127.0.0.1:8899/health',timeout=10) as response:health=json.load(response)
    rows=[]
    try:
        for i,case in enumerate(cases):
            first=http_request(case['state'],case['questions'],120)
            write(out/f'case_{i:02d}_first.json',dict(input=case,response=first))
            repeat=http_request(case['state'],case['questions'],120)
            write(out/f'case_{i:02d}_repeat.json',dict(input=case,response=repeat))
            rows.append(dict(case=i,first_sha256=sha(out/f'case_{i:02d}_first.json'),repeat_sha256=sha(out/f'case_{i:02d}_repeat.json')))
        write(out/'COLLECTION.json',dict(schema=1,status='DIAGNOSTIC_COLLECTION_COMPLETE_NOT_ACCEPTANCE',
              input_sha256=sha(inputs),health=health,cases=rows,http_requests=36,new_robot_episodes=0,
              formal_authorized=False))
        print(json.dumps(dict(schema=1,status='DIAGNOSTIC_COLLECTION_COMPLETE_NOT_ACCEPTANCE',output=str(out))))
    except BaseException as exc:
        write(out/'COLLECTION_FAILED.json',dict(error=type(exc).__name__+': '+str(exc),completed_cases=len(rows),formal_authorized=False))
        raise


if __name__=='__main__':main()

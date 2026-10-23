"""Verify completed position/task evidence before any supplemental work."""
import argparse,json
from pathlib import Path
from sup_common import verify_stage

def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',required=True,type=int,choices=(1,2,3,4));p.add_argument('--root',required=True);a=p.parse_args()
    value=verify_stage(Path(a.root),a.baseline,require_complete=True)
    print(json.dumps({k:value[k] for k in ('baseline','root','source_sha256','ledger_sha256','complete_verified')},indent=2))

if __name__=='__main__':main()

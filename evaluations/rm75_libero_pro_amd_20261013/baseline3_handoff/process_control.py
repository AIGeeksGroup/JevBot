"""Signal only a positively identified process owned by this runtime."""
import os,signal
from pathlib import Path
def identity(pid):
    p=Path('/proc',str(pid));parts=(p/'stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid,start_ticks=parts[19],argv=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x],state=parts[0])
def active(record):
    try:actual=identity(record['pid'])
    except FileNotFoundError:return False
    return actual['start_ticks']==str(record['start_ticks']) and actual['state']!='Z'
def stop_child(process,record):
    if process.poll() is not None:return
    actual=identity(process.pid)
    if actual['start_ticks']!=record['start_ticks'] or actual['argv']!=record['argv'] or os.getpgid(process.pid)!=process.pid:raise RuntimeError('Worker identity changed; no signal sent')
    os.killpg(process.pid,signal.SIGTERM)
    try:process.wait(timeout=20)
    except __import__('subprocess').TimeoutExpired:
        if active(record) and identity(process.pid)['argv']==record['argv']:os.killpg(process.pid,signal.SIGKILL)
        process.wait(timeout=20)

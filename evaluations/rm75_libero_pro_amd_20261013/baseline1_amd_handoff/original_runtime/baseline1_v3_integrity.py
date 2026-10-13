"""Runtime assertions and provenance for the frozen implicitfast evaluation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.request


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_sources(root):
    root = Path(root)
    expected = json.loads((root / 'source_hashes.json').read_text())
    changed = [name for name, value in expected.items() if digest(root / name) != value]
    if changed:
        raise RuntimeError('Frozen evaluation files changed: ' + ', '.join(changed))
    return True


def verify_task(task):
    for path_key, hash_key in [('bddl', 'bddl_sha256'), ('init_npy', 'init_npy_sha256'),
                               ('init_original', 'init_sha256')]:
        if digest(task[path_key]) != task[hash_key]:
            raise RuntimeError('Frozen task input changed: ' + task[path_key])
    return True


def verify_official_code(root):
    manifest = json.loads((Path(root) / 'manifest.json').read_text())
    repo = manifest['official_code_root']
    head = subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip()
    if head != manifest['official_code_revision']:
        raise RuntimeError('Official LIBERO-Pro revision changed')
    subprocess.run(['git', '-C', repo, 'diff', '--quiet', 'HEAD', '--'], check=True)
    return head


def checkpoint_inventory(checkpoint):
    checkpoint = Path(checkpoint)
    return [{'file': str(p.relative_to(checkpoint)), 'bytes': p.stat().st_size,
             'mtime_ns': p.stat().st_mtime_ns}
            for p in sorted(checkpoint.rglob('*')) if p.is_file()]


def verify_model(root):
    root = Path(root)
    snap = json.loads((root / 'model_server_snapshot.json').read_text())
    proc = Path('/proc') / str(snap['pid'])
    argv = [a.decode() for a in (proc / 'cmdline').read_bytes().split(b'\0') if a]
    stat = (proc / 'stat').read_text()
    start_ticks = stat[stat.rfind(')') + 2:].split()[19]
    if argv != snap['argv'] or start_ticks != snap['start_ticks']:
        raise RuntimeError('Original frozen model service identity changed')
    inventory = json.loads((root / 'checkpoint_inventory.json').read_text())
    if checkpoint_inventory(snap['checkpoint']) != inventory:
        raise RuntimeError('Model checkpoint file metadata changed')
    with urllib.request.urlopen('http://127.0.0.1:8899/health', timeout=10) as response:
        health = json.load(response)
    if health.get('ok') is not True or health.get('model') != 'matilda-jev-fp4':
        raise RuntimeError('Frozen model service unavailable')
    service=json.loads((root/'model_service_source_snapshot.json').read_text())
    if digest(service['path'])!=service['sha256']:raise RuntimeError('Frozen model service source changed')
    return {'pid': snap['pid'], 'ok': True, 'model': health['model']}


def instrument_interface(interface):
    """Record actual runtime options without changing the tested adapter bytes."""
    if getattr(interface, '_v3_instrumented', False):
        return
    original = interface.build_episode

    def checked_build(root, task, index, output):
        sim, oracle, bridge, policy, metadata = original(root, task, index, output)
        try:
            import mujoco
            if int(sim.m.opt.integrator) != int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST):
                raise RuntimeError('Formal simulator is not using implicitfast')
            if abs(float(sim.m.opt.timestep) - .002) > 1e-12:
                raise RuntimeError('Frozen simulator timestep changed')
            metadata.update(integrator='implicitfast', integrator_id=int(sim.m.opt.integrator),
                            physics_timestep_seconds=float(sim.m.opt.timestep),
                            protocol_version=3)
            (output / 'binding.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
            return sim, oracle, bridge, policy, metadata
        except BaseException:
            oracle.close()
            raise

    interface.build_episode = checked_build
    interface._v3_instrumented = True


def own_thread_count():
    return next(int(line.split(':')[1]) for line in Path('/proc/self/status').read_text().splitlines()
                if line.startswith('Threads:'))

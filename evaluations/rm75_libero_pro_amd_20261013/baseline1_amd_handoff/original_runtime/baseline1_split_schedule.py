"""50 trials per task and perturbation; measured duration, sparse video samples."""
import hashlib
import json
from pathlib import Path

PHASES = [
    {'id': 'phase1_position_task', 'dimensions': ['position', 'task'],
     'indices': list(range(80)), 'planned': 4000},
]

VIDEO_BASE_TASKS = {3,6,9,13,16,19,23,26,29,33,36,39}


def record_video_for(task_index, init_index):
    # Three preselected tasks per original suite and perturbation; no outcome-based selection.
    return init_index == 0 and task_index % 40 in VIDEO_BASE_TASKS


def task_order(phase):
    # Cover both dimensions and all four task families early, still using one worker.
    blocks = sorted({index // 40 * 40 for index in phase['indices']})
    return [block + suite*10 + offset for offset in range(10) for suite in range(4) for block in blocks]


def phase_folder(root, phase):
    return Path(root) / 'phases' / phase['id']


def history_rows(folder):
    path = Path(folder) / 'episodes.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def timing_reference_rows(root, phase):
    # Diagnostic episodes never enter formal averages or ETA.
    return []


def require_complete(root, phase):
    folder = phase_folder(root, phase)
    marker = folder / 'COMPLETE.json'
    if not marker.exists():
        raise RuntimeError('Previous phase completion marker is absent: ' + phase['id'])
    summary = json.loads(marker.read_text())
    if summary.get('status') != 'COMPLETE' or summary.get('completed') != phase['planned']:
        raise RuntimeError('Previous phase is not fully complete: ' + phase['id'])
    rows = history_rows(folder)
    expected = {(task, init) for task in phase['indices'] for init in range(50)}
    actual = {(r['task_index'], r['init_index']) for r in rows}
    if len(rows) != phase['planned'] or actual != expected:
        raise RuntimeError('Phase history is incomplete or duplicated: ' + phase['id'])
    if not all(r.get('metric_eligible') is True for r in rows):
        raise RuntimeError('Phase has infrastructure-invalid scored episodes')
    invalid = folder / 'invalid_episodes.jsonl'
    if invalid.exists() and invalid.read_text().strip():
        raise RuntimeError('Unresolved infrastructure failures in previous phase')
    return {'phase': phase['id'], 'completed': len(rows), 'success': sum(bool(r['success']) for r in rows),
            'history_sha256': hashlib.sha256((folder / 'episodes.jsonl').read_bytes()).hexdigest()}


def time_estimate(phase, rows, reference_rows=None):
    reference_rows = reference_rows or []
    videos = [r['wall_seconds'] for r in rows if r.get('record_video') is True]
    plain = [r['wall_seconds'] for r in rows if r.get('record_video') is False]
    reference_video = [r['wall_seconds'] for r in reference_rows if r.get('record_video') is True]
    reference_plain = [r['wall_seconds'] for r in reference_rows if r.get('record_video') is False]
    plain_sample = plain or reference_plain
    video_sample = videos or reference_video
    plain_mean = sum(plain_sample) / len(plain_sample) if plain_sample else None
    video_mean = sum(video_sample) / len(video_sample) if video_sample else None
    done = {(r['task_index'], r['init_index']) for r in rows}
    video_remaining = sum((task, init) not in done and record_video_for(task,init)
                          for task in phase['indices'] for init in range(50))
    plain_remaining = phase['planned'] - len(done) - video_remaining
    remaining = None if plain_mean is None else plain_remaining*plain_mean + video_remaining*(video_mean or plain_mean)
    return {'remaining_days_estimate': remaining/86400 if remaining is not None else None,
            'remaining_hours_estimate': remaining/3600 if remaining is not None else None,
            'measured_video_episodes': len(videos), 'measured_nonvideo_episodes': len(plain),
            'video_mean_seconds': video_mean, 'nonvideo_mean_seconds': plain_mean,
            'nonvideo_estimate_from': 'current_phase_complete_formal_episodes' if plain else
                                     (reference_rows[0].get('_timing_source','other_phase_complete_formal_episodes') if reference_plain else 'not_measured'),
            'timing_reference_episodes':len(reference_plain),
            'measured_task_conditions': len({r['task_index'] for r in rows}),
            'measured_task_families': sorted({r['suite'].rsplit('_',1)[0] for r in rows}),
            'remaining_video_episodes': video_remaining,
            'unmeasured_video_overhead': video_remaining>0 and not video_sample,
            'short_validation_scaled_to_100': False,
            'warning': 'Provisional full-episode average; early task completion and 100-decision failures are included. Unmeasured video overhead and unseen tasks keep this estimate uncertain.'}

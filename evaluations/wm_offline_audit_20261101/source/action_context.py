"""Shared physical action/history encoding for collection, WM and PolicyHead.

One context is the preceding executed decision's per-control command: reps/horizon
once for six axes, and open/close/hold = -1/+1/0. A fresh episode uses seven zeros.
"""
from __future__ import annotations
import numpy as np

ACTION_DIM = 7
GRIPPER_VALUES = (-1., 1., 0.)
CONTEXT_CONTRACT = "previous_executed_physical_action_v1"


def action_features(actions, reps, horizon):
    actions = np.asarray(actions)
    one = actions.ndim == 1
    if one:
        actions = actions[None]
    reps = np.asarray(reps)
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM or actions.dtype.kind not in "iu":
        raise ValueError("Actions must be integer option indices shaped [7] or [N,7]")
    if reps.ndim != 2 or reps.shape[0] != 6 or not reps.shape[1] or not np.isfinite(reps).all():
        raise ValueError("reps must be a finite [6,K] array")
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon must be positive and finite")
    if len(actions) and (actions[:, :6].min() < 0 or actions[:, :6].max() >= reps.shape[1]
                         or actions[:, 6].min() < 0 or actions[:, 6].max() > 2):
        raise ValueError("Action index out of range")
    out = np.empty((len(actions), ACTION_DIM), np.float32)
    for axis in range(6):
        out[:, axis] = reps[axis, actions[:, axis]] / float(horizon)
    out[:, 6] = np.asarray(GRIPPER_VALUES, np.float32)[actions[:, 6]]
    return out[0] if one else out


def previous_action_features(actions, episode_ids, reps, horizon):
    actions = np.asarray(actions)
    ids = np.asarray(episode_ids)
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM or ids.shape != (len(actions),):
        raise ValueError("actions/episode_ids shape mismatch")
    encoded = action_features(actions, reps, horizon)
    out = np.zeros_like(encoded)
    if len(actions) > 1:
        same = ids[1:] == ids[:-1]
        out[1:][same] = encoded[:-1][same]
    return out

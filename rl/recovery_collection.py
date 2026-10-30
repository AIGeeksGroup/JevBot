"""Bounded perturbations and trajectory identity; no simulator imports."""
from __future__ import annotations
import hashlib
import json
import numpy as np

PHASE_POLICY, PHASE_PERTURB, PHASE_RECOVERY = 0, 1, 2


def rollout_uid(case_uid, policy_fingerprint, seed, repeat, spec):
    payload = {"case_uid": case_uid, "policy": policy_fingerprint,
               "seed": int(seed), "repeat": int(repeat), "recovery": spec}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def bounded_translation_perturbation(action, n_bins, rng, max_offset):
    """Keep rotations/gripper from the reference policy; only offset XYZ bins."""
    result = np.asarray(action).copy()
    if result.shape != (7,) or result.dtype.kind not in "iu":
        raise ValueError("Expected seven integer action option indices")
    if max_offset < 1 or n_bins < 3:
        raise ValueError("Positive perturbation offset and at least 3 bins required")
    result[:3] = np.clip(result[:3] + rng.integers(-max_offset, max_offset + 1, size=3), 0, n_bins - 1)
    return result.astype(np.int64)

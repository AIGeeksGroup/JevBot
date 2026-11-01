"""Separate physical initial cases from individual rollout identities."""
import numpy as np


def episode_case_uids(data):
    """One stable physical-case identity per episode; legacy UID was a case UID."""
    values = np.asarray(data.get("case_uids", data.get("episode_uids", [])))
    if values.ndim != 1 or values.dtype.kind not in "US" or any(not str(v) for v in values):
        raise ValueError("case_uids/episode_uids must be a nonempty-string vector")
    return values.astype(str)


def row_case_uids(data):
    cases = episode_case_uids(data)
    ids = np.asarray(data["episode_ids"])
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or (len(ids) and (ids.min() < 0 or ids.max() >= len(cases))):
        raise ValueError("episode_ids do not index case_uids")
    return cases[ids]

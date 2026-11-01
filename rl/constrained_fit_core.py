"""Causal, train-only constrained WM diagnostics on a frozen physical-case split.

These helpers do not launch policy optimization or claim a task success rate.
The state-delta context is a per-decision difference, not physical velocity.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import world_model as wm


CONTEXT_MODES = ("none", "prev_action", "state_delta")
DELTA_INDICES = (0, 1, 2, 6, 7, 8, 9)
PLAN_SCHEMA = "jevbot-constrained-fit-plan-v1"
MAX_FIT_STEPS = 128
PLAN_SCOPE = "train-only failed-rollout fitting diagnostic; not independent validation or task SR"
SELECTION_RULE = "failed training rollout; recovery phase preferred, longest rollout, then lexical UID"


@dataclass
class FitData:
    S: np.ndarray
    S2: np.ndarray
    A: np.ndarray
    M: np.ndarray
    state_masks: np.ndarray
    next_masks: np.ndarray
    D: np.ndarray
    eids: np.ndarray
    row_cases: np.ndarray
    episode_uids: np.ndarray
    episode_success: np.ndarray
    phase: np.ndarray
    train_rows: np.ndarray
    val_rows: np.ndarray
    identity: str
    contract: dict
    scheme_fp: str
    case_plan_sha256: str
    source_hashes: dict
    contact_flags: np.ndarray | None = None
    contact_valid: np.ndarray | None = None


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rows(values, n, label="rows"):
    array = np.asarray(values)
    if (array.ndim != 1 or array.dtype.kind not in "iu" or not len(array)
            or array.min() < 0 or array.max() >= n or len(np.unique(array)) != len(array)):
        raise ValueError(f"{label} must be unique, nonempty in-range integer indices")
    return array.astype(np.int64)


def _checkpoint_rows(checkpoint, name, n):
    value = checkpoint.get(name)
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return _rows(value, n, name)


def load_fit_data(data, scheme, case_plan, reference_checkpoint):
    """Validate new schema3 arrays against the exact frozen reference artifacts.

    The reference checkpoint is read with the restricted torch weights loader.
    Changing the plan's sealed boundary cannot authorize init40 or above.
    """
    try:
        contract = wm.validate_data_contract(data)
        arrays = wm.read_arrays(data)
        required = ("case_uids", "collection_phase", "episode_success")
        if any(key not in arrays for key in required):
            raise ValueError("Constrained fitting requires the merged recovery schema3 dataset")
        S, actions, S2, _, D, _ = wm.load_npz(data)
        S, S2, M = wm.clean_states(data, S, S2)
        eids = wm.load_episode_ids(data)
        row_cases = wm.row_case_uids(arrays)
        reps, _, horizon = wm.load_scheme(scheme)
        scheme_fp = wm.scheme_fingerprint(reps, horizon)
        if contract.get("scheme_fp") != scheme_fp:
            raise ValueError("The data and action scheme differ")
        A = wm.normalize_action(actions, reps, horizon)
        plan = json.loads(Path(case_plan).read_text(encoding="utf-8"))
        for group in ("train", "validation"):
            for entry in plan.get(group, []):
                index = entry.get("init_idx")
                if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < 40:
                    raise ValueError("Frozen case plan uses an invalid or sealed init index")
        train_rows, val_rows, split = wm.split_from_case_plan(case_plan, row_cases, contract)
        checkpoint = torch.load(reference_checkpoint, map_location="cpu", weights_only=True)
        identity = wm.data_fingerprint(data)
        if checkpoint.get("data_identity") != identity:
            raise ValueError("Reference checkpoint does not identify this exact dataset")
        if checkpoint.get("data_contract") != contract:
            raise ValueError("Reference checkpoint/data semantic contracts differ")
        if checkpoint.get("config", {}).get("scheme_fp") != scheme_fp:
            raise ValueError("Reference checkpoint and action scheme differ")
        plan_sha = _digest(case_plan)
        if (checkpoint.get("case_plan_sha256") != plan_sha
                or checkpoint.get("split", {}).get("case_plan_sha256") != plan_sha
                or checkpoint.get("split", {}).get("by") != "case"):
            raise ValueError("Reference checkpoint does not preserve this frozen case plan")
        reference_train = _checkpoint_rows(checkpoint, "train_idx", len(S))
        reference_val = _checkpoint_rows(checkpoint, "val_idx", len(S))
        if (not np.array_equal(np.sort(reference_train), train_rows)
                or not np.array_equal(np.sort(reference_val), val_rows)):
            raise ValueError("Reference train/validation indices differ from the frozen plan")
        if set(row_cases[train_rows]) & set(row_cases[val_rows]):
            raise ValueError("Training and validation share a physical case")
        calibration = set(wm.calibration_episode_uids(data))
        if calibration & set(row_cases[val_rows]):
            raise ValueError("Calibration cases overlap validation")
        if split.get("missing_plan_cases"):
            raise ValueError("The merged dataset is missing frozen physical cases")
    except SystemExit as exc:
        raise ValueError(str(exc)) from None

    success = np.asarray(arrays["episode_success"])
    uids = np.asarray(arrays["episode_uids"]).astype(str)
    if success.shape != uids.shape or not np.isin(success, [0, 1]).all():
        raise ValueError("episode_success must be a boolean value for every rollout")
    if "episode_success_of_transition" in arrays:
        row_success = np.asarray(arrays["episode_success_of_transition"])
        if row_success.shape != eids.shape or not np.array_equal(row_success, success[eids]):
            raise ValueError("Per-transition and per-episode success labels disagree")
    contact_flags = contact_valid = None
    contact_keys = ("contact_flags", "next_contact_flags", "contact_valid", "next_contact_valid")
    if any(key in arrays for key in contact_keys):
        if not all(key in arrays for key in contact_keys):
            raise ValueError("Contact diagnostics require all current/next contact fields")
        for key in contact_keys:
            if arrays[key].shape != eids.shape or not np.isin(arrays[key], [0, 1]).all():
                raise ValueError("Contact flags must be per-transition boolean arrays")
        contact_flags = arrays["contact_flags"].astype(bool) | arrays["next_contact_flags"].astype(bool)
        contact_valid = arrays["contact_valid"].astype(bool) & arrays["next_contact_valid"].astype(bool)
    return FitData(
        S=S, S2=S2, A=A.astype(np.float32), M=M.astype(np.float32),
        state_masks=arrays["state_masks"].astype(np.float32),
        next_masks=arrays["next_state_masks"].astype(np.float32),
        D=D.astype(bool), eids=eids, row_cases=row_cases.astype(str),
        episode_uids=uids, episode_success=success.astype(bool),
        phase=arrays["collection_phase"].astype(np.int64),
        train_rows=train_rows, val_rows=val_rows, identity=identity, contract=contract,
        scheme_fp=scheme_fp, case_plan_sha256=plan_sha,
        source_hashes={"data_sha256": _digest(data), "scheme_sha256": _digest(scheme),
                       "case_plan_sha256": plan_sha,
                       "reference_checkpoint_sha256": _digest(reference_checkpoint)},
        contact_flags=contact_flags, contact_valid=contact_valid)


def _episode_rows(data, episode_uid):
    match = np.flatnonzero(data.episode_uids == str(episode_uid))
    if len(match) != 1:
        raise ValueError("The selected rollout UID is missing or ambiguous")
    eid = int(match[0])
    rows = np.flatnonzero(data.eids == eid)
    if not len(rows) or not np.array_equal(rows, np.arange(rows[0], rows[-1] + 1)):
        raise ValueError("Selected rollout is empty or noncontiguous")
    if data.episode_success[eid]:
        raise ValueError("Constrained fitting requires a failed rollout")
    if not set(rows).issubset(set(data.train_rows)) or set(rows) & set(data.val_rows):
        raise ValueError("Constrained fitting may only use a training rollout")
    if len(set(data.row_cases[rows])) != 1 or set(data.row_cases[rows]) & set(data.row_cases[data.val_rows]):
        raise ValueError("Selected rollout shares a physical case with validation")
    return rows


def create_plan(data, max_steps=128, episode_uid=None):
    """Freeze a deterministic failed training rollout and a bounded full prefix."""
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or not 1 <= max_steps <= MAX_FIT_STEPS:
        raise ValueError(f"max_steps must be between 1 and {MAX_FIT_STEPS}")
    manual = episode_uid is not None
    if episode_uid is None:
        candidates = []
        for uid in data.episode_uids:
            try:
                rows = _episode_rows(data, uid)
            except ValueError:
                continue
            candidates.append((not bool((data.phase[rows] == 2).any()), -len(rows), str(uid)))
        if not candidates:
            raise ValueError("No eligible failed training rollout exists")
        episode_uid = min(candidates)[2]
    rows = _episode_rows(data, episode_uid)
    fit_rows = rows[:max_steps]
    return {"schema": PLAN_SCHEMA, "scope": PLAN_SCOPE,
            "data_identity": data.identity, "scheme_fp": data.scheme_fp,
            "case_plan_sha256": data.case_plan_sha256,
            "source_hashes": dict(data.source_hashes),
            "episode_uid": str(episode_uid), "case_uid": str(data.row_cases[rows[0]]),
            "max_steps": max_steps, "fit_rows": fit_rows.tolist(),
            "fit_row_count": len(fit_rows), "rollout_rows": len(rows),
            "selection_rule": SELECTION_RULE, "selection_mode": "explicit_uid" if manual else "deterministic"}


def validate_plan(data, plan):
    """Reject stale identities, validation exposure, edited subsets and shifted prefixes."""
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA or plan.get("scope") != PLAN_SCOPE:
        raise ValueError("Unsupported constrained-fit plan or scope")
    for key, value in (("data_identity", data.identity), ("scheme_fp", data.scheme_fp),
                       ("case_plan_sha256", data.case_plan_sha256), ("source_hashes", data.source_hashes)):
        if plan.get(key) != value:
            raise ValueError(f"Constrained-fit plan has a stale {key}")
    if plan.get("selection_rule") != SELECTION_RULE or plan.get("selection_mode") not in ("explicit_uid", "deterministic"):
        raise ValueError("Constrained-fit selection provenance differs")
    rows = _episode_rows(data, plan.get("episode_uid"))
    maximum = plan.get("max_steps")
    if not isinstance(maximum, int) or isinstance(maximum, bool) or not 1 <= maximum <= MAX_FIT_STEPS:
        raise ValueError("Constrained-fit prefix exceeds its bounded budget")
    fit_rows = _rows(plan.get("fit_rows"), len(data.S), "fit_rows")
    if not np.array_equal(fit_rows, rows[:maximum]):
        raise ValueError("Fit rows must be the complete frozen rollout prefix")
    if (plan.get("case_uid") != str(data.row_cases[rows[0]])
            or plan.get("fit_row_count") != len(fit_rows) or plan.get("rollout_rows") != len(rows)):
        raise ValueError("Constrained-fit rollout identity or counts differ")
    if plan["selection_mode"] == "deterministic":
        expected = create_plan(data, maximum)
        if expected["episode_uid"] != plan["episode_uid"]:
            raise ValueError("The deterministic selection rule was changed")
    return fit_rows


def context_features(data, mode):
    """Observed causal context; state_delta is a masked per-decision difference."""
    if mode not in CONTEXT_MODES:
        raise ValueError("Unknown context mode")
    out = np.zeros((len(data.S), 0 if mode == "none" else 7), dtype=np.float32)
    if mode == "none" or len(data.S) < 2:
        return out
    dims = np.asarray(DELTA_INDICES)
    for row in range(1, len(data.S)):
        if data.eids[row] != data.eids[row-1] or data.D[row-1]:
            continue
        observed = (data.next_masks[row-1] * data.state_masks[row]) > .5
        if not np.allclose(data.S2[row-1, observed], data.S[row, observed], rtol=1e-5, atol=1e-6):
            continue
        if mode == "prev_action":
            out[row] = data.A[row-1]
        else:
            mask = data.state_masks[row, dims] * data.state_masks[row-1, dims]
            out[row] = (data.S[row, dims] - data.S[row-1, dims]) * mask
    return out


class ContextResidual(nn.Module):
    """Small residual model with an immutable goal anchor and explicit context."""
    def __init__(self, mode, hidden=128, layers=2):
        super().__init__()
        if mode not in CONTEXT_MODES or hidden < 1 or layers < 1:
            raise ValueError("Invalid residual model context or dimensions")
        self.mode = mode
        self.context_dim = 0 if mode == "none" else 7
        nets = [nn.Linear(20 + self.context_dim, hidden), nn.SiLU()]
        for _ in range(layers-1):
            nets += [nn.Linear(hidden, hidden), nn.SiLU()]
        nets += [nn.Linear(hidden, 13)]
        self.net = nn.Sequential(*nets)
        self.register_buffer("delta_mask", torch.tensor([1.] * 10 + [0.] * 3))

    def forward(self, S, A, C):
        if S.shape[:-1] != A.shape[:-1] or S.shape[-1] != 13 or A.shape[-1] != 7:
            raise ValueError("State/action tensor shapes differ")
        if C.shape != (*S.shape[:-1], self.context_dim):
            raise ValueError("Context tensor shape differs from the declared mode")
        return self.net(torch.cat((S, A, C), dim=-1)) * self.delta_mask

    def step(self, S, A, C):
        return S + self(S, A, C)


def rollout_tensors(model, Sseq, Aseq, initial_context, mode):
    """Differentiable recorded-action rollout, using only the true initial state.

    Sseq may be [B,H,13] or [B,13]. Future true states/context never feed the
    prediction. state_delta is updated from the model's own consecutive states.
    """
    if mode not in CONTEXT_MODES or Aseq.ndim != 3 or Aseq.shape[-1] != 7 or Aseq.shape[1] < 1:
        raise ValueError("Invalid rollout mode or action sequence")
    if Sseq.ndim not in (2, 3) or Sseq.shape[-1] != 13 or Sseq.shape[0] != Aseq.shape[0]:
        raise ValueError("Initial rollout state has an invalid shape")
    if Sseq.ndim == 3 and Sseq.shape[1] != Aseq.shape[1]:
        raise ValueError("State/action sequence lengths differ")
    state = Sseq[:, 0] if Sseq.ndim == 3 else Sseq
    context = initial_context
    expected = (len(state), 0 if mode == "none" else 7)
    if context.shape != expected:
        raise ValueError("Initial context shape differs from the mode")
    outputs = []
    for time in range(Aseq.shape[1]):
        action = Aseq[:, time]
        next_state = model.step(state, action, context)
        outputs.append(next_state)
        if mode == "prev_action":
            context = action
        elif mode == "state_delta":
            context = (next_state-state)[:, DELTA_INDICES]
        state = next_state
    return torch.stack(outputs, dim=1)


def eligible_starts(data, rows, horizon):
    """Exact complete-window starts used by both fitting and evaluation."""
    rows = _rows(rows, len(data.S))
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    lengths = wm.trajectory_lengths(data.S, data.S2, data.eids, data.D, data.M, rows)
    return rows[lengths[rows] >= horizon].astype(np.int64)


def evaluate_model(model, data, rows, horizons=(1, 8), device="cpu", batch_size=512):
    """Compare learned dynamics and persistence on identical complete windows.

    Groups contain world_model.endpoint_diagnostics fields, including the single
    root-after-case-MSE metric. Ground-truth masks determine scoring/subgroups;
    they are never supplied as future prediction inputs.
    """
    rows = _rows(rows, len(data.S))
    if batch_size < 1 or not horizons or any(not isinstance(h, int) or h < 1 for h in horizons):
        raise ValueError("Positive batch size and horizons are required")
    mode = getattr(model, "mode", None)
    if mode not in CONTEXT_MODES:
        raise ValueError("Model must declare its context mode")
    contexts = context_features(data, mode)
    result = {}
    was_training = model.training
    model.eval()
    try:
        for horizon in horizons:
            starts = eligible_starts(data, rows, horizon)
            errors, persistence_errors, score_masks = [], [], []
            contact, observed, moving, recovery, perturb = [], [], [], [], []
            for offset in range(0, len(starts), batch_size):
                current = starts[offset:offset+batch_size]
                indices = current[:, None] + np.arange(horizon)[None, :]
                state = torch.as_tensor(data.S[current], dtype=torch.float32, device=device)
                actions = torch.as_tensor(data.A[indices], dtype=torch.float32, device=device)
                context = torch.as_tensor(contexts[current], dtype=torch.float32, device=device)
                with torch.no_grad():
                    prediction = rollout_tensors(model, state, actions, context, mode)[:, -1].cpu().numpy()
                truth = data.S2[indices[:, -1]]
                errors.append(prediction - truth)
                persistence_errors.append(data.S[current] - truth)
                score_masks.append(data.M[indices].prod(axis=1))
                moving.append((np.linalg.norm(data.S2[indices, 7:10] - data.S[indices, 7:10], axis=2) > .001).any(axis=1))
                recovery.append((data.phase[indices] == 2).any(axis=1))
                perturb.append((data.phase[indices] == 1).any(axis=1))
                contact.append(np.zeros(len(current), bool) if data.contact_flags is None
                               else data.contact_flags[indices].any(axis=1))
                observed.append(np.zeros(len(current), bool) if data.contact_valid is None
                                else data.contact_valid[indices].all(axis=1))

            def array(parts, shape, dtype=float):
                return np.concatenate(parts).astype(dtype) if parts else np.empty(shape, dtype)

            mask = array(score_masks, (0, 13))
            raw_moving = array(moving, (0,), bool)
            known_motion = (mask[:, 7:10] > .5).all(axis=1)
            touched = array(contact, (0,), bool)
            known = array(observed, (0,), bool)
            args = dict(starts=starts, episode_ids=data.eids, contact=touched & known,
                        moving=raw_moving & known_motion,
                        episode_success=data.episode_success[data.eids],
                        no_contact=(~touched) & known, contact_unknown=~known,
                        case_ids=data.row_cases, recovery=array(recovery, (0,), bool),
                        perturb=array(perturb, (0,), bool))
            learned = wm.endpoint_diagnostics(array(errors, (0, 13)), mask, **args)
            baseline = wm.endpoint_diagnostics(array(persistence_errors, (0, 13)), mask, **args)
            # Stationary means no observed >1 mm object displacement anywhere
            # in this same window. Empty strata retain missing metrics, not 0.
            stationary_args = {**args, "moving": (~raw_moving) & known_motion}
            learned["stationary"] = wm.endpoint_diagnostics(array(errors, (0, 13)), mask,
                                                           **stationary_args)["moving"]
            baseline["stationary"] = wm.endpoint_diagnostics(array(persistence_errors, (0, 13)), mask,
                                                            **stationary_args)["moving"]
            result[f"H{horizon}"] = {
                "n_windows": len(starts), "n_episodes": len(np.unique(data.eids[starts])),
                "n_cases": len(np.unique(data.row_cases[starts])),
                "motion_readable_windows": int(known_motion.sum()),
                "motion_unknown_windows": int((~known_motion).sum()),
                "learned": learned, "persistence": baseline}
    finally:
        model.train(was_training)
    return result

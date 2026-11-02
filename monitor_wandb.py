#!/usr/bin/env python3
"""Read-only W&B snapshots and changes, using the selected new key file.

Use --full for a complete snapshot. Otherwise the v2 cache reports new runs,
status changes, training activity and H8/BC diagnostic changes.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import math
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

from wandb_credentials import WANDB_BASE_URL, read_wandb_key


ROOT = Path(__file__).resolve().parent.parent
ENDPOINT = WANDB_BASE_URL + "/graphql"
ENTITY = "zhy1780-university-of-electronic-science-and-technology-"
PROJECT = "jevbot-training"
STATE_FILE = ROOT / "_watch" / "wandb_state_v2.json"
STALE_MIN = 25
CLIENT_TIMEZONE = timezone(timedelta(hours=8))

QUERY = """
query($entity: String!, $project: String!) {
  project(name: $project, entityName: $entity) {
    runs(first: 30, order: "-created_at") {
      edges { node { name displayName state createdAt heartbeatAt
                      summaryMetrics historyLineCount } }
    }
  }
}
"""


class MonitorError(RuntimeError):
    """A safe, user-facing read failure; never include credentials or bodies."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


HTTP_OPENER = urllib.request.build_opener(_NoRedirect)


def api_key(key_file=None) -> str:
    return read_wandb_key(key_file)


def gql(query: str, variables: dict, key_file=None) -> dict:
    key = api_key(key_file)
    authorization = "Basic " + base64.b64encode(("api:" + key).encode()).decode()
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps({"query": query, "variables": variables}).encode(),
        headers={"Content-Type": "application/json", "Authorization": authorization},
        method="POST",
    )
    try:
        with HTTP_OPENER.open(request, timeout=30) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        content_type = (exc.headers.get("Content-Type", "") if exc.headers else "").lower()
        if exc.code == 403 and "html" in content_type:
            raise MonitorError(
                "W&B endpoint returned HTML HTTP 403; network/egress or service-side access filtering "
                "may block the API. This response does not establish a credential failure") from None
        if exc.code == 401:
            raise MonitorError("W&B official API rejected authentication (HTTP 401); verify the selected new key file") from None
        if exc.code == 403:
            raise MonitorError("W&B official API denied the request (HTTP 403); check account/project access or service policy") from None
        raise MonitorError(f"W&B official API returned HTTP {exc.code}") from None
    except (urllib.error.URLError, OSError, TimeoutError, http.client.HTTPException):
        raise MonitorError("Cannot reach api.wandb.ai (DNS/network failure); no fallback endpoint was used") from None
    except (ValueError, UnicodeError):
        raise MonitorError("W&B official API returned an invalid JSON response") from None
    if not isinstance(payload, dict) or payload.get("errors"):
        raise MonitorError("W&B GraphQL request failed; check project access")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise MonitorError("W&B GraphQL response has no data")
    return data


def parse_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return stamp.replace(tzinfo=timezone.utc).timestamp() if stamp.tzinfo is None else stamp.timestamp()
    except (AttributeError, ValueError):
        return None


def summarize(node: dict) -> dict:
    raw = node.get("summaryMetrics")
    try:
        metrics = json.loads(raw) if isinstance(raw, str) and raw else (raw or {})
    except ValueError:
        raise MonitorError("A W&B run has invalid summary metrics") from None
    if not isinstance(metrics, dict):
        raise MonitorError("A W&B run has invalid summary metrics")

    def first(*keys):
        return next((metrics[key] for key in keys if metrics.get(key) is not None), None)

    horizon = first("gate/horizon")
    if horizon is None:
        horizon = 8
    if not isinstance(horizon, (int, float)) or not math.isfinite(horizon) or horizon < 1 or int(horizon) != horizon:
        raise MonitorError("A W&B run has an invalid gate horizon")
    horizon = int(horizon)
    # Select one aggregation family for the entire run. Mixing a new case-equal
    # value with a stale episode-equal fallback would mislabel the statistic.
    case_prefix = f"wm/case_h{horizon}_"
    episode_prefix = f"wm/episode_h{horizon}_"
    case_metrics = any(key.startswith(case_prefix) and value is not None for key, value in metrics.items())
    prefix = case_prefix if case_metrics else episode_prefix
    has_wm_metrics = any(key.startswith(prefix) and value is not None for key, value in metrics.items())

    return {
        "state": node.get("state"),
        "created": parse_ts(node.get("createdAt")),
        "heartbeat": parse_ts(node.get("heartbeatAt")),
        "step": first("_step"),
        "iter": first("rl/iteration"),
        "updates": first("rl/optimizer_updates"),
        "succ_rate": first("grpo/sampled_trajectory_success_rate", "ppo/sampled_trajectory_success_rate"),
        "n_traj": first("grpo/sampled_trajectories", "ppo/sampled_trajectories"),
        "trunc": first("grpo/horizon_truncated_trajectories"),
        "pg_loss": first("grpo/pg_loss", "ppo/pg_loss"),
        "clip": first("grpo/clip_fraction", "ppo/clip_fraction"),
        "gn": first("grpo/grad_norm", "ppo/grad_norm"),
        "iter_s": first("grpo/iteration_wall_seconds", "ppo/iteration_wall_seconds"),
        "val_loss": first("val/loss", "val_loss"),
        "train_loss": first("train/loss", "train_loss"),
        "history": node.get("historyLineCount"),
        "bc_history_success_rate": first("bc/history_success_rate"),
        "bc_teacher_success_rate": first("bc/teacher_success_rate"),
        "bc_history_mean_steps": first("bc/history_mean_steps"),
        "bc_teacher_mean_steps": first("bc/teacher_mean_steps"),
        "bc_history_val_action_mae": first("bc/history_val_action_mae"),
        "wm_aggregation": ("case-equal" if case_metrics else "episode-equal") if has_wm_metrics else None,
        "wm_horizon": horizon if has_wm_metrics else None,
        "wm_eef_rms_mm": first(prefix + "eef_rms_mm"),
        "wm_object_rms_mm": first(prefix + "object_rms_mm"),
        "wm_failure_eef_rms_mm": first(prefix + "failure_eef_rms_mm"),
        "wm_failure_object_rms_mm": first(prefix + "failure_object_rms_mm"),
        "wm_recovery_eef_rms_mm": first(prefix + "recovery_eef_rms_mm"),
        "wm_recovery_object_rms_mm": first(prefix + "recovery_object_rms_mm"),
        "world_model_pass": first("gate/world_model_pass", "gate/pass"),
        "gate_status": first("gate/status"),
        "bptt_started": first("gate/bptt_started"),
        "fit_objective": first("fit/objective"),
        "fit_best_objective": first("fit/best_objective"),
        "fit_status": first("diagnostic/status"),
        "fit_h8_eef_mm": first("diagnostic/fit_h8_eef_mm"),
        "fit_h8_object_mm": first("diagnostic/fit_h8_obj_mm"),
        "fit_validation_h8_eef_mm": first("diagnostic/validation_h8_eef_mm"),
        "fit_validation_h8_object_mm": first("diagnostic/validation_h8_obj_mm"),
        "fit_moving_h8_object_mm": first("diagnostic/fit_h8_moving_obj_mm"),
        "fit_moving_h8_object_baseline_mm": first("diagnostic/fit_h8_moving_obj_persistence_mm"),
        "fit_stationary_h8_object_mm": first("diagnostic/fit_h8_stationary_obj_mm"),
        "fit_stationary_h8_object_baseline_mm": first("diagnostic/fit_h8_stationary_obj_persistence_mm"),
        "shared_object_h1_moving_mm": first("shared_object_h1/dev_moving_learned_mm"),
        "shared_object_h1_stationary_mm": first("shared_object_h1/dev_stationary_learned_mm"),
        "shared_object_h1_stationary_base_mm": first("shared_object_h1/dev_stationary_persistence_mm"),
    }


def load_runs(key_file=None) -> dict:
    data = gql(QUERY, {"entity": ENTITY, "project": PROJECT}, key_file)
    project = data.get("project")
    if project is None:
        raise MonitorError(f"W&B project {ENTITY}/{PROJECT} is unavailable or not accessible")
    try:
        edges = project["runs"]["edges"]
        return {edge["node"]["name"]: summarize(edge["node"]) for edge in edges}
    except (KeyError, TypeError):
        raise MonitorError("W&B project response has an invalid run list") from None


def fmt(value, spec="{:.3f}", dash="—"):
    if value is None:
        return dash
    if isinstance(value, (int, float)):
        return spec.format(value)
    return str(value)


def metric_value(value, kind):
    if value is None:
        return "—"
    if kind == "rate":
        return f"{value * 100:.1f}%"
    if kind == "gate":
        return "PASS" if value else "FAIL"
    if kind == "started":
        return "started" if value else "not started"
    return fmt(value, kind)


CHANGE_METRICS = (
    ("iter", "iteration", "{:.0f}"),
    ("succ_rate", "rollout SR", "rate"),
    ("val_loss", "val_loss", "{:.4f}"),
    ("bc_history_success_rate", "BC history SR", "rate"),
    ("bc_teacher_success_rate", "teacher SR", "rate"),
    ("bc_history_mean_steps", "BC mean decisions", "{:.1f}"),
    ("bc_teacher_mean_steps", "teacher mean decisions", "{:.1f}"),
    ("bc_history_val_action_mae", "BC val action MAE", "{:.4f}"),
    ("wm_eef_rms_mm", "EEF RMS mm", "{:.2f}"),
    ("wm_object_rms_mm", "object RMS mm", "{:.2f}"),
    ("wm_failure_eef_rms_mm", "failure EEF RMS mm", "{:.2f}"),
    ("wm_failure_object_rms_mm", "failure object RMS mm", "{:.2f}"),
    ("wm_recovery_eef_rms_mm", "recovery EEF RMS mm", "{:.2f}"),
    ("wm_recovery_object_rms_mm", "recovery object RMS mm", "{:.2f}"),
    ("world_model_pass", "world-model gate", "gate"),
    ("gate_status", "world-model status", "{}"),
    ("bptt_started", "BPTT", "started"),
    ("fit_objective", "fit objective", "{:.6g}"),
    ("fit_best_objective", "best fit objective", "{:.6g}"),
    ("fit_status", "fit diagnostic status", "{}"),
    ("fit_h8_eef_mm", "fit H8 EEF mm", "{:.2f}"),
    ("fit_h8_object_mm", "fit H8 object mm", "{:.2f}"),
    ("fit_validation_h8_eef_mm", "diagnostic validation H8 EEF mm", "{:.2f}"),
    ("fit_validation_h8_object_mm", "diagnostic validation H8 object mm", "{:.2f}"),
    ("fit_moving_h8_object_mm", "fit moving H8 object mm", "{:.2f}"),
    ("fit_moving_h8_object_baseline_mm", "fit moving H8 persistence object mm", "{:.2f}"),
    ("fit_stationary_h8_object_mm", "fit stationary H8 object mm", "{:.2f}"),
    ("fit_stationary_h8_object_baseline_mm", "fit stationary H8 persistence object mm", "{:.2f}"),
    ("shared_object_h1_moving_mm", "shared Object H1 dev moving mm", "{:.2f}"),
    ("shared_object_h1_stationary_mm", "shared Object H1 dev stationary mm", "{:.2f}"),
    ("shared_object_h1_stationary_base_mm", "shared Object H1 dev stationary persistence mm", "{:.2f}"),
)


def wm_scope(state):
    aggregation = state.get("wm_aggregation")
    if aggregation is None and any(state.get(key) is not None for key in
                                   ("wm_eef_rms_mm", "wm_object_rms_mm")):
        aggregation = "episode-equal"  # Older v2 monitor caches used only this family.
    return (state.get("wm_horizon") or 8, aggregation)


def metric_label(key, label, state):
    if key.startswith("wm_"):
        horizon, aggregation = wm_scope(state)
        return f"H{horizon} {aggregation or 'unspecified'} {label}"
    return label


def metric_changes(name, old, current):
    changes = []
    scope_changed = wm_scope(old) != wm_scope(current)
    if scope_changed:
        old_horizon, old_aggregation = wm_scope(old)
        horizon, aggregation = wm_scope(current)
        changes.append(f"`{name}` WM aggregation H{old_horizon} {old_aggregation or '—'} → "
                       f"H{horizon} {aggregation or '—'}")
    for key, label, kind in CHANGE_METRICS:
        if key == "world_model_pass" and (old.get("gate_status") is not None or current.get("gate_status") is not None):
            continue
        before, after = old.get(key), current.get(key)
        label = metric_label(key, label, current)
        if key.startswith("wm_") and scope_changed:
            if after is not None:
                changes.append(f"`{name}` {label} = {metric_value(after, kind)}")
            continue
        if before == after:
            continue
        if isinstance(before, (int, float)) and isinstance(after, (int, float)) \
                and math.isclose(before, after, rel_tol=0., abs_tol=1e-9):
            continue
        changes.append(f"`{name}` {label} {metric_value(before, kind)} → {metric_value(after, kind)}")
    return changes


def line_metrics(name: str, state: dict) -> str:
    bits = [f"`{name}`", f"[{state.get('state')}]"]
    if state.get("iter") is not None:
        bits.append(f"iter {state['iter']:.0f}")
        for key, label, pattern in (("succ_rate", "rollout SR", "rate"),
                                    ("n_traj", "traj", "{:.0f}"),
                                    ("trunc", "truncated", "{:.0f}"),
                                    ("pg_loss", "pg", "{:+.4f}"),
                                    ("gn", "gn", "{:.2f}")):
            if state.get(key) is not None:
                bits.append(f"{label} {metric_value(state[key], pattern)}")
        if state.get("iter_s") is not None:
            bits.append(f"{state['iter_s'] / 60:.0f}min/iter")
    for key, label, pattern in CHANGE_METRICS[3:]:
        if key == "world_model_pass" and state.get("gate_status") is not None:
            continue
        if state.get(key) is not None:
            bits.append(f"{metric_label(key, label, state)} {metric_value(state[key], pattern)}")
    if state.get("val_loss") is not None or state.get("train_loss") is not None:
        bits.extend((f"val {fmt(state.get('val_loss'), '{:.4f}')}",
                     f"train {fmt(state.get('train_loss'), '{:.4f}')}"))
        if state.get("step") is not None:
            bits.append(f"step {state['step']:.0f}")
    if len(bits) == 2 and state.get("history") is not None:
        bits.append(f"{state['history']} rows")
    return " · ".join(bits)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--api-key-file", default=None,
                        help="New key file; otherwise JEVBOT_WANDB_KEY_FILE or key/wandb2.txt")
    args = parser.parse_args(argv)
    try:
        runs = load_runs(args.api_key_file)
    except (MonitorError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    previous = {}
    if STATE_FILE.exists() and not args.full:
        try:
            previous = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if not isinstance(previous, dict):
                previous = {}
        except (OSError, ValueError):
            previous = {}
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError, ValueError):
        pass

    now = time.time()
    stamp = datetime.fromtimestamp(now, CLIENT_TIMEZONE).strftime("%m-%d %H:%M:%S")
    print(f"### W&B @ {stamp} UTC+08:00")
    alerts, activity = [], []
    for name in sorted(runs, key=lambda value: runs[value].get("created") or 0, reverse=True):
        state, old = runs[name], previous.get(name)
        if not args.full and state.get("created") and now - state["created"] > 3 * 86400 and old is None:
            continue
        if old is None:
            alerts.append(f"[NEW] {line_metrics(name, state)}")
        else:
            if old.get("state") != state.get("state"):
                alerts.append(f"[STATE] `{name}`: {old.get('state')} → {state.get('state')}")
            activity.extend(metric_changes(name, old, state))
        if state.get("state") == "running" and state.get("heartbeat"):
            stale = (now - state["heartbeat"]) / 60
            if stale > STALE_MIN:
                alerts.append(f"[STALE] `{name}` running, heartbeat stopped {stale:.0f} minutes ago")
        if state.get("state") == "crashed" and (old is None or old.get("state") != "crashed"):
            alerts.append(f"[CRASH] `{name}` crashed")
    if alerts:
        print("\n**Alerts**")
        for alert in alerts:
            print(f"- {alert}")
    if activity:
        print("\n**Changes**")
        for change in activity:
            print(f"- {change}")
    running = [name for name, state in runs.items() if state.get("state") == "running"]
    if running:
        print("\n**Running**")
        for name in running:
            print(f"- {line_metrics(name, runs[name])}")
    elif not alerts and not activity:
        print("\n(No changes; no running runs.)")
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(runs, indent=1), encoding="utf-8")
    except OSError:
        print("[ERROR] Cannot write W&B monitor cache", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

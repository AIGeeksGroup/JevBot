#!/usr/bin/env python3
"""Single-task LIBERO BPTT data: explicit goals, distinct cases, contacts and loader provenance."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_libero import LiberoRLEnv
from world_model import load_scheme, scheme_fingerprint
from world_state_contract import STATE_CONTRACT, episode_uid
from action_context import action_features
from recovery_collection import rollout_uid, bounded_translation_perturbation


GOAL_BINDING_KEYS = ("predicate", "object", "target", "target_kind", "goal_offset")


def physical_goal_spec(spec):
    """Fields determined by the simulator; shaping metadata is calibrated separately."""
    return {key: spec.get(key) for key in GOAL_BINDING_KEYS}


def choose_actions(model, batch, counts7, rng, random_policy):
    """Return option indices; environment conversion happens only at step()."""
    if random_policy:
        return np.asarray([rng.integers(c) for c in counts7], np.int64)
    import torch
    with torch.no_grad():
        logits = model(batch)
    return torch.stack([lg[:c].argmax() for lg, c in zip(logits, counts7)]).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    pg = ap.add_mutually_exclusive_group(required=True)
    pg.add_argument("--ckpt", help="Complete BC deployment including LoRA and runtime")
    pg.add_argument("--head", help="PolicyHead checkpoint for another real-data round")
    pg.add_argument("--random", action="store_true", help="Legal random actions; no VLM loaded")
    ap.add_argument("--scheme", required=True)
    ap.add_argument("--bddl-dir", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--init-dir")
    ap.add_argument("--init-offset", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--episodes-per-task", type=int)
    ap.add_argument("--max-steps", type=int, default=300)
    goal = ap.add_mutually_exclusive_group(required=True)
    goal.add_argument("--goal-offset", type=float, nargs=3,
                      help="Explicit world offset; 0 0 0 is for goal calibration data only")
    goal.add_argument("--goal-calibration", help="Independent BC success calibration JSON")
    ap.add_argument("--epsilon", type=float, default=0.)
    ap.add_argument("--device")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--case-plan", help="Frozen make_recovery_plan.py case membership")
    ap.add_argument("--collection-split", choices=("train", "validation"))
    ap.add_argument("--case-limit", type=int, help="Pilot only the first N cases in the frozen split")
    ap.add_argument("--episodes-per-init", type=int, default=1)
    ap.add_argument("--perturb-at", type=int, default=-1, help="Decision index for a bounded XYZ burst; -1 disables")
    ap.add_argument("--perturb-steps", type=int, default=2)
    ap.add_argument("--perturb-max-bin-offset", type=int, default=2)
    ap.add_argument("--collection-run-id", default=None)
    args = ap.parse_args()
    calibration = None
    if args.goal_calibration:
        calibration = json.loads(Path(args.goal_calibration).read_text(encoding="utf-8"))
        if calibration.get("state_contract") != STATE_CONTRACT:
            ap.error("Goal calibration state contract mismatch")
        args.goal_offset = calibration["goal_spec"]["goal_offset"]
    n_cases = args.episodes_per_task if args.episodes_per_task is not None else (args.episodes if args.episodes is not None else 2)
    plan = None
    if args.case_plan:
        if not args.collection_split or args.episodes is not None or args.episodes_per_task is not None or args.init_offset:
            ap.error("A case plan requires --collection-split; use --case-limit rather than episodes/init-offset")
        plan = json.loads(Path(args.case_plan).read_text(encoding="utf-8"))
        if plan.get("schema") != "jevbot-recovery-case-plan-v1":
            ap.error("Unsupported collection plan")
        entries = plan[args.collection_split]
        train_cases = {r['case_uid'] for r in plan['train']}
        val_cases = {r['case_uid'] for r in plan['validation']}
        if train_cases & val_cases:
            ap.error("Case plan leaks physical initial cases between train and validation")
        if args.case_limit is not None:
            if args.case_limit < 1: ap.error("case-limit must be positive")
            entries = entries[:args.case_limit]
        n_cases = len(entries)
    elif args.collection_split or args.case_limit is not None:
        ap.error("collection-split/case-limit require a frozen case plan")
    if args.episodes_per_init < 1 or args.seed < 0:
        ap.error("episodes-per-init must be positive and seed nonnegative")
    if args.perturb_at < -1:
        ap.error("perturb-at must be -1 (disabled) or a nonnegative decision index")
    if args.perturb_at >= 0 and args.epsilon != 0:
        ap.error("Controlled XYZ bursts cannot be combined with full-action epsilon exploration")
    if (args.episodes_per_init > 1 or args.perturb_at >= 0) and not plan:
        ap.error("Repeated/perturbed collection requires a frozen case plan to preserve case separation")
    if args.episodes_per_init > 1 and args.perturb_at < 0 and args.epsilon == 0:
        ap.error("Repeated deterministic rolls add no new cases; enable a controlled perturbation")
    if args.perturb_at >= 0 and (not args.head or args.perturb_steps < 1
            or args.perturb_at + args.perturb_steps > args.max_steps or args.perturb_max_bin_offset < 1):
        ap.error("A bounded recovery burst requires --head and valid perturbation timing/offset")
    n_ep = n_cases * args.episodes_per_init
    if len(args.tasks) != 1 or n_ep < 1 or args.max_steps < 1 or args.init_offset < 0:
        ap.error("Select exactly one task, positive episodes/max-steps and nonnegative init-offset")
    if not 0 <= args.epsilon <= 1 or not np.isfinite(args.goal_offset).all():
        ap.error("epsilon must be in [0,1], goal-offset finite")
    out = Path(args.out)
    if out.suffix.lower() != ".npz":
        ap.error("--out must end in .npz")
    if out.exists() or out.with_suffix(".meta.json").exists():
        ap.error("Output exists; choose a fresh shard name")
    task = Path(args.tasks[0]).stem
    if calibration and calibration.get("task") != task:
        ap.error("Goal calibration belongs to another task")
    bddl = Path(args.bddl_dir) / (task + ".bddl")
    if not bddl.is_file():
        ap.error(f"BDDL does not exist: {bddl}")
    reps, n_bins, horizon = load_scheme(args.scheme)
    fp = scheme_fingerprint(reps, horizon)
    if plan and (plan.get("task") != task or plan.get("scheme_fp") != fp
                 or plan.get("state_contract") != STATE_CONTRACT):
        ap.error("Collection plan task/state/action scheme differs")
    if plan and not args.init_dir:
        ap.error("A frozen physical-case plan requires the original init directory")
    recovery_spec = {"mode": "bounded_xyz_burst" if args.perturb_at >= 0 else "none",
                     "at_decision": args.perturb_at, "decisions": args.perturb_steps,
                     "max_bin_offset": args.perturb_max_bin_offset, "epsilon": args.epsilon,
                     "rotations_and_gripper": ("uniform_random_actions_possible" if args.random or args.epsilon
                                               else "reference_policy_unchanged")}
    counts = tuple([n_bins] * 6 + [3])
    rng = np.random.default_rng(args.seed)
    env = LiberoRLEnv(bddl_files_dir=args.bddl_dir, scheme_artifact=args.scheme,
                      max_steps=args.max_steps, init_dir=args.init_dir, dense_reward=False,
                      world_state_goal_offset=args.goal_offset)
    model = head = None
    head_meta = {}
    provenance = {"loader": "uniform_random"}
    if args.ckpt:
        from policy_loading import load_collection_policy
        model, provenance = load_collection_policy(args.ckpt, args.device)
    elif args.head:
        from mbrl_jev import load_policy_head
        head, head_meta = load_policy_head(args.head, args.device or "cpu")
        for key, expected in [("scheme_fp", fp), ("state_contract", STATE_CONTRACT), ("task", task)]:
            if head_meta.get(key) != expected:
                raise ValueError(f"Head {key} mismatch")
        provenance = {"loader": "mbrl_jev.load_policy_head", "checkpoint": args.head,
                      "sha256": hashlib.sha256(Path(args.head).read_bytes()).hexdigest()}
    keys = ("states", "actions", "next_states", "rewards", "dones", "successes",
            "state_masks", "next_state_masks", "task_ids", "episode_ids", "contact_flags",
            "next_contact_flags", "contact_valid", "next_contact_valid", "collection_phase")
    chunks = {k: [] for k in keys}
    records, uids, physical_cases = [], [], []
    policy_fp = provenance.get("sha256") or hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    goal_spec = None
    try:
        inits = env.load_inits(task) if args.init_dir else []
        if args.init_dir and (not inits or (not plan and args.init_offset + n_cases > len(inits))):
            raise ValueError("Not enough distinct inits; reduce episodes or change init-offset")
        if not args.init_dir:
            print("[collect] seed-only dynamics pilot, not a Pro score", flush=True)
        for ep in range(n_ep):
            case_number, repeat = divmod(ep, args.episodes_per_init)
            entry = entries[case_number] if plan else None
            index = int(entry["init_idx"]) if entry else args.init_offset + case_number
            seed = int(entry["seed"]) if entry else args.seed + index
            if plan and (index < 0 or index >= len(inits) or index >= int(plan["sealed_init_start"])):
                raise ValueError("Planned case index is missing or sealed")
            init = inits[index] if inits else None
            env.set_init_state(init, apply_now=False)
            obs = env.reset(task, seed=seed)
            env_spec = env.world_state_goal_spec()
            if calibration and physical_goal_spec(calibration["goal_spec"]) != physical_goal_spec(env_spec):
                raise ValueError("Calibration goal binding differs from BDDL source/target")
            spec = dict(env_spec)
            if calibration and "goal_representation" in calibration["goal_spec"]:
                spec["goal_representation"] = calibration["goal_spec"]["goal_representation"]
            if goal_spec is not None and spec != goal_spec:
                raise ValueError("Goal binding changed within shard")
            goal_spec = spec
            if plan and plan.get("goal_spec") != spec:
                raise ValueError("Frozen plan goal definition changed")
            if head is not None and head_meta.get("goal_spec") != spec:
                raise ValueError("Head goal binding differs from simulator task")
            case = episode_uid(bddl.read_bytes(), init, seed, env_spec)
            if entry and case != entry["case_uid"]:
                raise ValueError("Actual BDDL/init does not match the frozen physical-case UID")
            uid = rollout_uid(case, policy_fp, args.seed, repeat, recovery_spec)
            if uid in uids:
                raise ValueError("Repeated identical rollout identity")
            uids.append(uid)
            physical_cases.append(case)
            rollout_rng = np.random.default_rng(np.random.SeedSequence([args.seed, int(case[:8], 16), repeat]))
            state, mask = env.world_state()
            if not np.all(mask):
                raise ValueError("All 13 state coordinates must be readable")
            contact, valid = env.world_state_contact()
            success = truncated = False
            steps = 0
            previous_action = np.zeros(7, np.float32)
            was_perturbed = False
            for t in range(args.max_steps):
                random_action = args.random or rollout_rng.random() < args.epsilon
                if random_action:
                    action = choose_actions(None, None, counts, rollout_rng, True)
                elif head is not None:
                    import torch
                    dev = next(head.parameters()).device
                    history_mode = head_meta.get("history_mode", "none")
                    policy_input = (state if history_mode == "none" else
                                    np.concatenate([state, previous_action]))
                    if history_mode not in ("none", "prev_action"):
                        raise ValueError("Unknown PolicyHead history_mode")
                    with torch.no_grad():
                        ax, gr = head(torch.as_tensor(policy_input, dtype=torch.float32, device=dev)[None])
                    action = np.r_[ax.argmax(-1)[0].cpu().numpy(), int(gr.argmax(-1)[0])].astype(np.int64)
                else:
                    from rl_common import counts7_of, rows_for_obs
                    batch = model.prepare(rows_for_obs(obs, env.questions))
                    if counts7_of(batch, 1) != counts:
                        raise ValueError("Question option counts differ from scheme")
                    action = choose_actions(model, batch, counts, rng, False)
                burst = args.perturb_at >= 0 and args.perturb_at <= t < args.perturb_at + args.perturb_steps
                if burst:
                    action = bounded_translation_perturbation(action, n_bins, rollout_rng, args.perturb_max_bin_offset)
                phase = 1 if burst or random_action else (2 if was_perturbed else 0)
                was_perturbed = was_perturbed or burst or random_action
                from rl_common import to_env_action
                obs, reward, done, info = env.step(to_env_action(action, counts))
                previous_action = action_features(action, reps, horizon)
                nxt, next_mask = env.world_state()
                if not np.all(next_mask):
                    raise ValueError("State coordinate became unavailable")
                nc, nv = env.world_state_contact()
                values = (state, action, nxt, float(reward), bool(done), bool(info.get("success")),
                          mask, next_mask, 0, ep, contact, nc, valid, nv, phase)
                for key, value in zip(keys, values):
                    chunks[key].append(value)
                state, mask, contact, valid = nxt, next_mask, nc, nv
                steps, success, truncated = t + 1, bool(info.get("success")), bool(info.get("truncated", False))
                if done:
                    break
            records.append({"episode": ep, "uid": uid, "case_uid": case, "repeat": repeat,
                            "task": task, "init_idx": index if inits else None,
                            "seed": seed, "collection_seed": args.seed,
                            "steps": steps, "success": success, "truncated": truncated})
            print(f"[collect] {ep+1}/{n_ep} steps={steps} success={success}", flush=True)
    finally:
        env.close()
    bools = {"dones", "successes", "contact_flags", "next_contact_flags", "contact_valid", "next_contact_valid"}
    ints = {"actions", "task_ids", "episode_ids", "collection_phase"}
    data = {k: np.asarray(v, dtype=bool if k in bools else np.int64 if k in ints else np.float32)
            for k, v in chunks.items()}
    es = np.asarray([r["success"] for r in records], bool)
    data.update(episode_success=es, episode_truncated=np.asarray([r["truncated"] for r in records], bool),
                episode_steps=np.asarray([r["steps"] for r in records], np.int64),
                episode_task=np.zeros(n_ep, np.int64), episode_uids=np.asarray(uids),
                case_uids=np.asarray(physical_cases),
                episode_success_of_transition=es[data["episode_ids"]], tasks=np.asarray([task]),
                schema_version=np.int64(3), scheme_fp=np.str_(fp), state_contract=np.str_(STATE_CONTRACT),
                data_source=np.str_("libero"), goal_specs_json=np.str_(json.dumps({task: goal_spec}, sort_keys=True)))
    calibration_uids = calibration.get("calibration_episode_uids", []) if calibration else []
    if set(physical_cases) & set(calibration_uids):
        raise ValueError("Calibration and dynamics datasets reuse initial cases; change init-offset")
    data["calibration_episode_uids"] = np.asarray(sorted(set(calibration_uids)), dtype=str)
    data["recovery_spec_json"] = np.str_(json.dumps(recovery_spec, sort_keys=True))
    data["policy_source_fp"] = np.str_(policy_fp)
    data["collection_run_id"] = np.str_(args.collection_run_id or out.stem)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    meta = {"schema_version": 3, "state_contract": STATE_CONTRACT, "goal_specs": {task: goal_spec},
            "data_source": "libero", "policy": provenance, "epsilon": args.epsilon,
            "scheme": args.scheme, "scheme_fp": fp, "horizon": horizon,
            "episodes": n_ep, "independent_cases": len(set(physical_cases)),
            "transitions": len(data["states"]), "max_steps": args.max_steps,
            "init_dir": args.init_dir, "init_offset": args.init_offset, "episode_records": records}
    meta["goal_calibration"] = args.goal_calibration
    meta.update(case_plan=args.case_plan, collection_split=args.collection_split,
                recovery_spec=recovery_spec, policy_source_fp=policy_fp,
                collection_run_id=str(data["collection_run_id"]))
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[collect] saved {out}: {n_ep} unique cases, {len(data['states'])} transitions")


if __name__ == "__main__":
    main()

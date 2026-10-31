# JevBot history-recovery pilot01 final audit

Source commit: `c4422af`.

This is a single-task privileged-state world-model diagnostic. It is not a visual VLA or LIBERO-Pro success-rate result.

## Evidence

- Collection: 60 rollouts, 20 independent physical cases, 4,917 transitions.
- Frozen split: 3,310 train rows / 1,607 validation rows.
- Sealed init40-49: not used.
- CPU regressions after merge fix: 96/96 passed.
- BPTT was not started.

## H8 case-equal RMS

| Group | none EEF mm | none object mm | prev_action EEF mm | prev_action object mm |
|---|---:|---:|---:|---:|
| all | 245.56 | 73.92 | 242.97 | 77.97 |
| success | 20.58 | 39.39 | 20.45 | 40.35 |
| failure | 288.35 | 83.70 | 284.89 | 89.93 |
| contact | 42.12 | 115.72 | 43.39 | 119.68 |
| moving | 54.25 | 112.82 | 66.08 | 115.66 |
| recovery | 279.25 | 75.96 | 282.68 | 77.70 |

Engineering gate: EEF <30 mm and object <50 mm for all relevant groups. Both models fail the all/contact/moving/recovery/failure checks.

The previous-action model lowers all-case EEF by 2.59 mm but raises all-case object RMS by 4.06 mm. It is worse on both contact, moving, and recovery object/EEF pairs, so action history does not provide a reliable physical-dynamics improvement in this run.

The best selection objective is lower for prev_action (0.0120555 vs 0.0128299), but that improvement does not transfer to the physical H8 gate.

## W&B

- [none](https://wandb.ai/zhy1780-university-of-electronic-science-and-technology-/jevbot-training/runs/history-recovery-pilot01-none-seed0)
- [prev_action](https://wandb.ai/zhy1780-university-of-electronic-science-and-technology-/jevbot-training/runs/history-recovery-pilot01-prev_action-seed0)

Raw hashes and complete metrics are in `final_summary.json`.

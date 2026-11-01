# JevBot constrained-fit pilot01

This is a train-only capacity diagnostic on one failed training rollout. It is not BPTT, policy RL, LIBERO-Pro evaluation, or a production world model.

- Source commit: `a5662489d126257e7fb3484187098b8ed409fc99`
- Slurm job: `80195` (`COMPLETED`, exit `0:0`, 46 seconds, CPU-only)
- Fixed episode: `0d60b84c3654a6fe5ac28d0db1a8e3cefb5dc48b641b81bcedee413b10961c89`; first `128` of `300` transitions
- CPU checks: `122` passed
- Data identity: `e73f16b89969df99b0f67fd83f7bed27904d4bf3aecbd69f2aca5a942a6e2ef2`
- Model selection used fit rows only; other train cases and validation were evaluated after selection.

Values below are case-equal EEF/object position error in millimetres, written as `learned/persistence`.

## Selected fit rollout

| Context | H1 EEF learned/base | H1 Obj learned/base | H8 EEF learned/base | H8 Obj learned/base |
|---|---:|---:|---:|---:|
| none | 15.70/47.73 | 1.86/0.30 | 28.43/211.45 | 6.06/0.56 |
| prev_action | 14.96/47.73 | 2.01/0.30 | 26.46/211.45 | 6.44/0.56 |
| state_delta | 15.53/47.73 | 2.03/0.30 | 29.00/211.45 | 6.88/0.56 |

## Other training cases (15 independent cases)

| Context | H1 EEF learned/base | H1 Obj learned/base | H8 EEF learned/base | H8 Obj learned/base |
|---|---:|---:|---:|---:|
| none | 57.10/52.85 | 37.61/34.75 | 314.61/217.35 | 169.97/154.28 |
| prev_action | 38.43/52.85 | 35.63/34.75 | 207.01/217.35 | 171.82/154.28 |
| state_delta | 34.61/52.85 | 35.87/34.75 | 212.05/217.35 | 172.82/154.28 |

## Validation (4 independent cases)

| Context | H1 EEF learned/base | H1 Obj learned/base | H8 EEF learned/base | H8 Obj learned/base |
|---|---:|---:|---:|---:|
| none | 92.50/65.21 | 29.26/23.67 | 453.11/290.16 | 158.87/103.95 |
| prev_action | 88.05/65.21 | 27.63/23.67 | 411.03/290.16 | 143.42/103.95 |
| state_delta | 72.35/65.21 | 27.47/23.67 | 355.96/290.16 | 137.19/103.95 |

## Interpretation

All three variants learn the selected rollout's EEF motion: fit H8 EEF drops from the 211.45 mm persistence baseline to 26.46–29.00 mm. The object is almost static on that segment, so persistence remains much better for object position (0.56 mm versus 6.06–6.88 mm).

The result does not generalize strongly. On validation H8, every learned variant is worse than persistence for both EEF and object position. State-delta is the best learned validation variant (355.96 mm EEF, 137.19 mm object), but persistence is still 290.16 mm and 103.95 mm. This supports context sensitivity and rollout-specific fit capacity; it does not establish state sufficiency and does not clear a production or BPTT gate.

Raw worst-window arrays, per-case metrics, checkpoints, histories, W&B links, source hashes, and Slurm logs are included in this package.

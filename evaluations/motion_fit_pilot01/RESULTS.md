# JevBot motion-fit pilot01

This train-only diagnostic fits three independent none/seed0 models. It is not a shared world model, BPTT, policy RL, or LIBERO-Pro evaluation.

- Source commit: `2dd717f02e9934f9681ca57c819fe74762e95661`
- Slurm job: `80244` (`COMPLETED`, exit `0:0`, 45 seconds, CPU-only)
- CPU checks: `137` passed
- Cohort identity: `21dec76b2cf1ffe847ba8c7caa9aadccaf4cb547179ee6353ba85e2cb6672dd4`
- Every reported split has zero motion-unknown windows.

Cells are `learned/persistence (learned - persistence)` in millimetres; negative deltas improve on persistence.

## Selected fit prefixes, H8

| Case | EEF all | Object all | Object moving | Object stationary |
|---:|---:|---:|---:|---:|
| 1 | 62.65/341.50 (-278.85) | 31.53/56.58 (-25.05) | 53.89/119.77 (-65.88) | 21.11/0.06 (+21.04) |
| 2 | 29.61/214.90 (-185.29) | 20.89/75.74 (-54.85) | 35.01/177.62 (-142.61) | 16.15/0.07 (+16.09) |
| 3 | 32.22/168.12 (-135.90) | 22.44/78.43 (-55.99) | 38.68/188.26 (-149.58) | 17.19/0.29 (+16.90) |

## Selected fit prefixes, H1

| Case | EEF all | Object all | Object moving | Object stationary |
|---:|---:|---:|---:|---:|
| 1 | 42.80/84.64 (-41.84) | 15.68/16.48 (-0.80) | 34.68/41.70 (-7.02) | 8.29/0.06 (+8.23) |
| 2 | 14.64/44.13 (-29.49) | 17.49/27.54 (-10.05) | 45.58/80.45 (-34.86) | 8.40/0.06 (+8.35) |
| 3 | 15.51/40.22 (-24.71) | 18.78/29.12 (-10.34) | 48.72/88.05 (-39.34) | 10.22/0.08 (+10.14) |

## Other training cases, H8

| Case | EEF all | Object all | Object moving | Object stationary |
|---:|---:|---:|---:|---:|
| 1 | 299.39/206.28 (+93.11) | 144.36/154.52 (-10.16) | 126.87/185.17 (-58.30) | 130.46/0.59 (+129.87) |
| 2 | 216.25/217.27 (-1.03) | 145.96/153.85 (-7.88) | 96.79/181.38 (-84.59) | 157.16/0.59 (+156.57) |
| 3 | 258.08/216.87 (+41.20) | 113.86/154.09 (-40.23) | 97.88/182.53 (-84.65) | 115.22/0.58 (+114.63) |

## Validation, H8

| Case | EEF all | Object all | Object moving | Object stationary |
|---:|---:|---:|---:|---:|
| 1 | 492.93/290.16 (+202.77) | 118.08/103.95 (+14.13) | 135.81/146.73 (-10.92) | 98.80/0.44 (+98.35) |
| 2 | 461.92/290.16 (+171.76) | 275.90/103.95 (+171.95) | 176.24/146.73 (+29.51) | 283.70/0.44 (+283.26) |
| 3 | 521.76/290.16 (+231.60) | 274.77/103.95 (+170.82) | 145.74/146.73 (-0.99) | 284.87/0.44 (+284.42) |

## Validation, H1

| Case | EEF all | Object all | Object moving | Object stationary |
|---:|---:|---:|---:|---:|
| 1 | 105.45/65.21 (+40.24) | 29.64/23.67 (+5.97) | 44.58/49.94 (-5.36) | 23.37/0.10 (+23.27) |
| 2 | 83.58/65.21 (+18.37) | 49.99/23.67 (+26.32) | 35.76/49.94 (-14.18) | 49.69/0.10 (+49.59) |
| 3 | 108.65/65.21 (+43.44) | 58.19/23.67 (+34.52) | 42.26/49.94 (-7.68) | 58.53/0.10 (+58.43) |

## Interpretation

The moving-window signal is real: fit H8 object error improves by 65.88, 142.61, and 149.58 mm for cases 1–3. Fit H1 moving-object error also improves for all three cases. The same models invent motion on stationary controls: fit H8 stationary object error is 21.11, 16.15, and 17.19 mm while persistence is 0.065, 0.067, and 0.290 mm.

Validation confirms the tradeoff rather than resolving it. H1 moving-object error beats persistence for all three probes, but H8 moving-object improvement is inconsistent and stationary drift becomes severe. The evidence supports partial nonzero-motion fit capacity and a failure to distinguish when the object should remain still. It does not establish a reliable shared model, state sufficiency, or a production/BPTT gate.

The package includes checkpoints, histories, full per-split metrics, source/input hashes, raw worst moving/stationary arrays, plots, Slurm logs, and W&B links.

# JevBot world-model offline audit

This is an offline privileged-state diagnostic. It is not a visual VLA or LIBERO-Pro score.

## Integrity

- Rows / rollouts / physical cases: **4917 / 60 / 20**
- Transition-chain violations: **0**
- Train/validation rows: **3310 / 1607**; case overlap: **0**
- All checkpoint reads use `torch.load(..., weights_only=True)`: **yes**

## Case-equal endpoint RMS

| Model | Split | H | Group | Learned EEF/Object mm | Persistence EEF/Object mm |
|---|---|---:|---|---:|---:|
| none | train | 1 | all | 18.59 / 11.84 | 51.91 / 33.81 |
| none | train | 1 | success | 11.39 / 10.38 | 59.87 / 43.55 |
| none | train | 1 | failure | 25.06 / 13.59 | 38.14 / 9.79 |
| none | train | 1 | perturb | 12.61 / 2.27 | 60.78 / 0.00 |
| none | train | 1 | recovery | 18.88 / 13.30 | 51.69 / 39.93 |
| none | train | 8 | all | 58.20 / 38.63 | 213.53 / 149.87 |
| none | train | 8 | success | 23.06 / 29.37 | 235.10 / 195.14 |
| none | train | 8 | failure | 84.61 / 47.34 | 174.33 / 28.99 |
| none | train | 8 | perturb | 27.97 / 54.42 | 205.50 / 110.76 |
| none | train | 8 | recovery | 59.16 / 39.15 | 211.96 / 150.91 |
| none | validation | 1 | all | 61.05 / 17.59 | 65.21 / 23.67 |
| none | validation | 1 | success | 11.23 / 15.51 | 60.85 / 45.99 |
| none | validation | 1 | failure | 72.35 / 19.70 | 67.68 / 2.99 |
| none | validation | 1 | perturb | 14.86 / 2.17 | 58.83 / 0.00 |
| none | validation | 1 | recovery | 70.81 / 19.81 | 71.26 / 28.40 |
| none | validation | 8 | all | 245.56 / 73.92 | 290.16 / 103.95 |
| none | validation | 8 | success | 20.58 / 39.39 | 234.94 / 201.39 |
| none | validation | 8 | failure | 288.35 / 83.70 | 309.98 / 11.21 |
| none | validation | 8 | perturb | 27.74 / 86.01 | 199.57 / 96.22 |
| none | validation | 8 | recovery | 279.25 / 75.96 | 315.29 / 101.33 |
| prev_action | train | 1 | all | 21.11 / 14.20 | 51.91 / 33.81 |
| prev_action | train | 1 | success | 14.93 / 13.57 | 59.87 / 43.55 |
| prev_action | train | 1 | failure | 27.10 / 15.25 | 38.14 / 9.79 |
| prev_action | train | 1 | perturb | 12.23 / 4.88 | 60.78 / 0.00 |
| prev_action | train | 1 | recovery | 21.67 / 15.81 | 51.69 / 39.93 |
| prev_action | train | 8 | all | 66.66 / 46.83 | 213.53 / 149.87 |
| prev_action | train | 8 | success | 23.56 / 32.31 | 235.10 / 195.14 |
| prev_action | train | 8 | failure | 97.86 / 60.13 | 174.33 / 28.99 |
| prev_action | train | 8 | perturb | 31.75 / 57.62 | 205.50 / 110.76 |
| prev_action | train | 8 | recovery | 67.44 / 46.51 | 211.96 / 150.91 |
| prev_action | validation | 1 | all | 58.66 / 17.41 | 65.21 / 23.67 |
| prev_action | validation | 1 | success | 15.25 / 18.00 | 60.85 / 45.99 |
| prev_action | validation | 1 | failure | 69.08 / 18.99 | 67.68 / 2.99 |
| prev_action | validation | 1 | perturb | 12.92 / 4.70 | 58.83 / 0.00 |
| prev_action | validation | 1 | recovery | 68.46 / 18.70 | 71.26 / 28.40 |
| prev_action | validation | 8 | all | 242.97 / 77.97 | 290.16 / 103.95 |
| prev_action | validation | 8 | success | 20.45 / 40.35 | 234.94 / 201.39 |
| prev_action | validation | 8 | failure | 284.89 / 89.93 | 309.98 / 11.21 |
| prev_action | validation | 8 | perturb | 30.99 / 85.85 | 199.57 / 96.22 |
| prev_action | validation | 8 | recovery | 282.68 / 77.70 | 315.29 / 101.33 |

## Reference reproduction

- `none`: maximum absolute delta **1.13e-05 mm**; within 1e-4 mm: **True**.
- `prev_action`: maximum absolute delta **1.1e-05 mm**; within 1e-4 mm: **True**.

## Checkpoint selection

- `none`: minimum logged selection loss **0.01282988** at epoch **113**; checkpoint `best_val` **0.01282988**; match: **True**.
- `prev_action`: minimum logged selection loss **0.01205552** at epoch **28**; checkpoint `best_val` **0.01205552**; match: **True**.
- The checkpoint metadata does not store the selected epoch; the epoch mapping above is established from the complete 300-epoch logs.

## Main findings

- H1 error is already substantial on held-out failure/recovery trajectories, so H8 drift is not only autoregressive accumulation.
- On validation failures, H1 object error is 19.70/18.99 mm (none/prev_action) versus 2.99 mm for persistence; H8 is 83.70/89.93 mm versus 11.21 mm. The learned models are worse than holding the object fixed on this critical stratum.
- The train-to-validation gap is large: none H1/H8 EEF rises from 18.59/58.20 mm to 61.05/245.56 mm; prev_action rises from 21.11/66.66 mm to 58.66/242.97 mm.
- Previous-action context gives only a small held-out EEF gain and worsens H8 object RMS; it is not a sufficient fix for the recovery dynamics.
- The split, transition chain, state units, H=8 action decode, and previous-action reset/update contract are recorded in `offline_audit.json`.
- `worst_windows_*.csv` and `plots/*.png` identify the largest held-out windows. init40–49 remain sealed.

# data_prep/ — 从 LIBERO 示范数据生成训练 JSONL

Generates training JSONL from LIBERO demonstration datasets.

This directory is the data-generation half of the training pipeline. It is not run
during training; run it once (locally) to produce the `train.jsonl` / `val.jsonl`
that `jev_train.py` consumes.

## Files

| File | Role |
|---|---|
| `download_data.py` | Pull the LIBERO demo HDF5 files from HuggingFace. No LIBERO/robosuite install needed — pure HF download. |
| `schemes.py` | Discretization schemes (per-axis quantile/uniform bins, k-means codebook) + unit constants. |
| `make_questions.py` | The entry point. Reads the HDF5 demos and writes one ≤255-option multiple-choice question per line (JSONL). |

`make_questions.py` imports `schemes.py` from the same directory, so keep them together.

## Output schema

One JSON object per line. A single decision step yields `6 + 1 = 7` questions —
one per pose axis (`x y z rx ry rz`) plus one gripper question.

```json
{
  "state":    { "...": "observation fed to the model" },
  "question": { "type": "choice", "instructions": "...", "criteria": { "b000": "...", "...": "..." } },
  "answer":   "option_key",
  "images":   ["/abs/path/to.png", "..."]
}
```

Field details:

- **`state`** — proprioception + task text only, by design **with no geometric leakage**:
  - `task` (canonicalized task string), `step`, `t_norm` (progress 0..1)
  - `eef_pos_m` (end-effector xyz), `eef_rotvec` (rotation vector), `gripper_open_m`
  - optional `last_cmd` (previous action vector)
  - It deliberately contains **no** object/goal positions, no relative vectors, and no
    alignment/contact booleans — the whole point is that the model must judge from the image.
- **`question`** — `{"type":"choice", "instructions":"...", "criteria":{"<key>":"<human-readable bin>"}}`.
  Axis questions have up to 33 bins (`b000`..`b032`); gripper questions have keys `open`/`close`/`hold`.
- **`answer`** — the correct option key (`"b027"`, `"close"`, ...).
- **`images`** — optional; absolute paths to exported PNG frames (agentview / wrist).
- **`meta`** — `{suite, task, ep, step, axis, split}`. Diagnostic only.
- **`soft`** — optional; `{option_key: weight}` soft label for samples near a bin boundary
  (only emitted with `--soft-max > 0`).

## Usage

```bash
# 1. Download the demo data (default: libero_spatial, ~6.2 GB).
python download_data.py

# 2. Generate training JSONL.
python make_questions.py --suite libero_spatial --out train.jsonl
```

> Note: the on-disk scripts use argparse flags `--data` / `--suites` / `--out`
> (see below), not the shorthand shown above. The canonical invocation is:

```bash
# defaults: --data ./data/libero  --out ./questions.jsonl
python make_questions.py --data ./data/libero --suites libero_spatial --out train.jsonl
```

Common options:

| Flag | Meaning |
|---|---|
| `--data` | Root dir holding `<suite>/*_demo.hdf5` (default `./data/libero`). |
| `--suites` | One or more suite names, e.g. `libero_spatial libero_object`. |
| `--out` | Output JSONL path. |
| `--horizon` | Steps covered by one decision (default 8). |
| `--n-bins` | Bins per axis, odd (default 33 = 16 neg + stop + 16 pos). |
| `--images` | `none` \| `agentview` \| `wrist` \| `both`; exports frames next to `--image-dir`. |
| `--image-dir` | Where exported PNGs go (default `./images`). |
| `--soft-max` | Max soft-label weight (0 = hard labels only). |
| `--split` | `all` \| `train` \| `val`. |
| `--audit-leak` | Scan `state` for geometric leakage and print suspicious fields. |
| `--limit` | Cap the number of output rows (0 = no cap). |

Verify the `state` carries no leakage before training:

```bash
python make_questions.py --data ./data/libero --suites libero_spatial --out train.jsonl --audit-leak
```

## See also

- `../example_sample.jsonl` — a 4-row sanitized sample of the expected format.
- `../README.md` / `../SETUP.md` — training scaffold and environment.

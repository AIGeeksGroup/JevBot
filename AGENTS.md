# JevBot working instructions

- W&B credentials were rotated on 2026-10-30. Use the new `key/wandb2.txt` via `wandb_credentials.py`, `--api-key-file`, or `JEVBOT_WANDB_KEY_FILE`. Never read the legacy key file or silently reuse a cached `WANDB_API_KEY`.
- Do not put credential contents in source, Markdown, logs, commits, command arguments, or reports. The helper may set the SDK's process environment from the selected new file.
- The official W&B endpoint is `https://api.wandb.ai`. `monitor_wandb.py` is the read-only progress entry point.
- Preserve the distinction between physical cases and rollouts. Repeated recovery rolls from the same initial state must remain in the same train/validation group.
- The current experiment is a single-task privileged-state prototype. Its SR is not a visual VLA or full LIBERO-Pro score. Keep init 40–49 sealed until the experiment configuration is frozen.

"""Load the selected W&B key file without using cached or legacy credentials.

File precedence is CLI, JEVBOT_WANDB_KEY_FILE, then the workspace's
key/wandb2.txt. Linux callers should pass the new file explicitly. An existing
WANDB_API_KEY is deliberately never a credential source.
"""
from __future__ import annotations

import os
from pathlib import Path


WANDB_BASE_URL = "https://api.wandb.ai"
KEY_FILE_ENV = "JEVBOT_WANDB_KEY_FILE"
DEFAULT_KEY_FILE = Path(__file__).resolve().parent.parent / "key" / "wandb2.txt"


def _selected_key_file(key_file=None) -> Path:
    selected = key_file if key_file is not None else os.environ.get(KEY_FILE_ENV, DEFAULT_KEY_FILE)
    if not str(selected).strip():
        raise ValueError("W&B API key file path must not be empty")
    return Path(selected).expanduser()


def _read_key_file(path: Path) -> str:
    try:
        key = path.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError):
        raise ValueError(f"Cannot read W&B API key file: {path}") from None
    if not key or any(character.isspace() for character in key):
        raise ValueError(f"W&B API key file must contain one nonempty key: {path}")
    return key


def read_wandb_key(key_file=None) -> str:
    """Read only the selected file; missing or invalid files never fall back."""
    return _read_key_file(_selected_key_file(key_file))


def configure_wandb(key_file=None) -> dict[str, str]:
    """Set SDK process credentials and the official host; return safe metadata.

    Call before importing/initializing the SDK. This neither logs in nor writes
    a netrc file, and it never returns the key in configuration metadata.
    """
    path = _selected_key_file(key_file)
    key = _read_key_file(path)
    os.environ["WANDB_API_KEY"] = key
    os.environ["WANDB_BASE_URL"] = WANDB_BASE_URL
    return {"key_file": str(path), "base_url": WANDB_BASE_URL}

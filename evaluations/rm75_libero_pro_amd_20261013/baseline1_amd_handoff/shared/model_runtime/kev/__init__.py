"""Kev: one-pass decision model training."""

import os
import sys

if os.environ.get("KEV_DISABLE_FLA") == "1":
    # Blocking the import makes transformers fall back to its torch reference gated-delta path.
    sys.modules["fla"] = None  # type: ignore[assignment]

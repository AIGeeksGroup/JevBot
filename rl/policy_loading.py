"""Use the checkpoint's audited assembly; never silently drop an unmerged adapter."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def load_collection_policy(checkpoint, device=None):
    checkpoint = Path(checkpoint).resolve()
    deployment = checkpoint / "decision_deployment.py"
    if deployment.is_file():
        name = "jevbot_deployment_" + hashlib.sha256(str(checkpoint).encode()).hexdigest()[:12]
        spec = importlib.util.spec_from_file_location(name, deployment)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        model, _ = module.load_rl_model(str(checkpoint), device=device, with_value_head=False)
        model.eval()
        return model, {"loader": "decision_deployment.load_rl_model",
                       "checkpoint": str(checkpoint),
                       "deployment_sha256": hashlib.sha256(deployment.read_bytes()).hexdigest()}
    config_file = checkpoint / "decision_config.json"
    config = json.loads(config_file.read_text(encoding="utf-8")) if config_file.is_file() else {}
    if (config.get("lora_adapter") or config.get("lora_merged") is False
            or (checkpoint / "lora_adapter").exists()
            or (checkpoint / "adapter_config.json").exists()):
        raise ValueError("Unmerged LoRA requires the audited decision_deployment.py loader; "
                         "restore the complete BC deployment, not just its base/readout")
    from rl_common import load_rl_model
    model, _ = load_rl_model(str(checkpoint), device=device, with_value_head=False)
    model.eval()
    return model, {"loader": "rl_common.load_rl_model", "checkpoint": str(checkpoint)}

"""Identify local checkpoints without exposing machine or path information."""
import hashlib
import json
from pathlib import Path


def native_format(model, *, teacher_format=None):
    from ..native_protocol import QWEN38_TOOL
    config = json.loads((Path(model)/"config.json").read_text())
    if config.get("model_type") != "qwen3_5" or teacher_format not in (None, QWEN38_TOOL):
        raise ValueError("Expected the SkyCUA dense Qwen backbone and tool protocol")
    return QWEN38_TOOL


def model_identity(model, delta=None):
    identity = {"format_version":native_format(model)}
    for key, path in [("model", model), ("delta", delta)]:
        if path is not None:
            data = (Path(path) / "config.json").read_bytes()
            identity[key+"_config_sha256"] = hashlib.sha256(data).hexdigest()
    return identity

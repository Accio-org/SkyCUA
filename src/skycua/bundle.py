"""Self-contained SkyCUA model directories for local inference."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

REQUIRED = ("config.json", "preprocessor_config.json", "tokenizer.json",
            "tokenizer_config.json", "chat_template.jinja")
OPTIONAL = ("merges.txt", "vocab.json", "generation_config.json",
            "video_preprocessor_config.json", "LICENSE", "NOTICE")
INDEX = "model.safetensors.index.json"


def policy_weights(directory):
    root = Path(directory)
    weights = root / "model.safetensors"
    return weights if weights.is_file() else root / "delta.safetensors"


def backbone_files(base):
    files = list(REQUIRED) + [name for name in OPTIONAL if (base / name).is_file()]
    if (base / INDEX).is_file():
        shards = set(json.loads((base / INDEX).read_text())["weight_map"].values())
        if not shards or not all(re.fullmatch(r"model-\d+-of-\d+\.safetensors", s) for s in shards):
            raise ValueError("Invalid backbone shard index")
        files.extend([INDEX, *sorted(shards)])
    else:
        files.append("model.safetensors")
    return files


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_model(directory, *, verify=False):
    """Check the full layout before allocating a model. Optionally hash every file."""
    root = Path(directory)
    config = json.loads((root / "config.json").read_text())
    if config.get("model_type") != "skycua" or config.get("format_version") != 1:
        raise ValueError("Expected a complete SkyCUA model directory")
    base, policy = root / "backbone", root / "policy"
    names = {"policy/config.json", "policy/model.safetensors"}
    names.update("backbone/" + name for name in backbone_files(base))
    files = config["files"]
    if set(files) != names:
        raise ValueError("Incomplete SkyCUA file manifest")

    def check(name):
        path = root / name
        if not path.is_file() or path.stat().st_size != files[name]["size"]:
            raise ValueError(f"Missing or incomplete file: {name}")
        if verify and checksum(path) != files[name]["sha256"]:
            raise ValueError(f"Checksum mismatch: {name}")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check, sorted(names)))
    return base, policy

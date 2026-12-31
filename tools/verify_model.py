"""Verify a local inference checkpoint by reading the metadata and file digests."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def check(base, delta=None):
    from skycua.bundle import policy_weights, resolve_model
    from skycua.native_checkpoint import verify_checkpoint
    from safetensors import safe_open
    if (delta is not None and base.name == "backbone" and delta.name == "policy"
            and base.parent.resolve() == delta.parent.resolve() and (base.parent / "config.json").is_file()):
        base, delta = base.parent, None
    if delta is None:
        base, delta = resolve_model(base, verify=True)
        index = base / "model.safetensors.index.json"
        if index.is_file():
            mapping = json.loads(index.read_text())["weight_map"]
            for shard in set(mapping.values()):
                with safe_open(base / shard, framework="pt", device="cpu") as f:
                    if set(f.keys()) != {k for k, name in mapping.items() if name == shard}:
                        raise ValueError(f"Invalid tensor index for {shard}")
        else:
            with safe_open(base / "model.safetensors", framework="pt", device="cpu") as f:
                if not f.keys():
                    raise ValueError("Empty backbone")
    else:
        reference = json.loads((ROOT / "configs/checkpoint.json").read_text())
        for name, expected in reference["sha256"].items():
            with (delta / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Checkpoint checksum mismatch in {name}")
    signatures = verify_checkpoint(base, delta, format_version="qwen38_tool_v1", action_version=4)
    with safe_open(policy_weights(delta), framework="pt", device="cpu") as reader:
        count = len(reader.keys())
    if len(signatures) != 4 or not count:
        raise ValueError("Incomplete model")
    print(f"Verified {len(signatures)} protocol signatures and {count} policy tensors.")
    return base, delta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("delta", type=Path, nargs="?", help="Optional reference checkpoint when model is the backbone")
    args = p.parse_args()
    check(args.model, args.delta)

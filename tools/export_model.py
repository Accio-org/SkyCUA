"""Export an independent SkyCUA model with both inference paths."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skycua.bundle import backbone_files, checksum, policy_weights, resolve_model


def export(base, checkpoint, output):
    from skycua.native_checkpoint import verify_checkpoint
    from skycua.serving.identity import native_format

    if output.exists():
        raise FileExistsError(f"Choose a new model directory: {output}")
    native_format(base)
    verify_checkpoint(base, checkpoint, format_version="qwen38_tool_v1", action_version=4)
    sources = {"backbone/" + name: base / name for name in backbone_files(base)}
    sources["policy/config.json"] = checkpoint / "config.json"
    sources["policy/model.safetensors"] = policy_weights(checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / "model"
        (root / "backbone").mkdir(parents=True)
        (root / "policy").mkdir()

        def copy(name):
            src, dst = sources[name], root / name
            shutil.copyfile(src, dst)
            return name, {"size": src.stat().st_size, "sha256": checksum(src)}

        with ThreadPoolExecutor(4) as pool:
            files = dict(pool.map(copy, sources))
        metadata = {"model_type": "skycua", "format_version": 1, "files": files}
        (root / "config.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        resolve_model(root, verify=True)
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "checkpoint", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    export(args.base, args.checkpoint, args.output)
    print(f"Exported SkyCUA model to {args.output}")

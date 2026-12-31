"""Verify the local training snapshot before launching a phase."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs/stages.json").read_text())
STAGES = {phase: (files["train"]["path"], files["validation"]["path"])
          for phase, files in CONFIG.items()}
MEDIA_INDEX_SHA256 = "670445007010decd813a45cd53db4752d0e6cb720001b5603745d3dbc21f913f"


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path}")


def verify(root, phase):
    for spec in CONFIG[phase].values():
        check(root / spec["path"], spec["sha256"])


def verify_media(root):
    index = (root / "media.json").read_bytes()
    if hashlib.sha256(index).hexdigest() != MEDIA_INDEX_SHA256:
        raise ValueError("Media index mismatch")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda s: check(root / s["path"], s["sha256"]), json.loads(index)))
    print("Media verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for phase in STAGES:
        verify(args.root, phase)
        print(f"{phase} verified", flush=True)
    verify_media(args.root)


if __name__ == "__main__":
    main()

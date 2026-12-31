"""Read-only CPU preflight. No model forward, API requests or optimizer steps."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from tools.verify_data import STAGES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("delta", type=Path, nargs="?", help="Policy directory for a separate backbone")
    args = p.parse_args()
    args.data = args.data.resolve()
    os.environ.update(SKYCUA_DATA_DIR=str(args.data), CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    from skycua.unified_agent import UnifiedConfig
    from skycua.prompt_compiler import load_processor
    from scripts.launch import reasoning_trainer
    from tools.verify_model import check
    args.base, args.delta = check(args.base, args.delta)
    trainer = reasoning_trainer()
    proc = load_processor(str(args.base))
    final = UnifiedConfig(**json.loads((args.delta / "config.json").read_text())["model"])
    for stage, (train, val) in STAGES.items():
        idx = list(STAGES).index(stage)
        cfg = final if idx >= 3 else UnifiedConfig.for_backbone(
            args.base, format_version="qwen38_tool_v1", action_version=4,
            num_latent_slots=8 if idx == 2 else 4, max_images=3 if idx == 2 else 1,
            fast_state_feedback=True, fast_system_prompt_variant="compact")
        for split, name in [("train", train), ("validation", val)]:
            pool = trainer.read_rows(args.data / name)
            if split == "train" and idx == 2:
                row = next(r for r in pool if r.get("teacher") and len(trainer.image_paths(r)) == 3)
            elif split == "train" and idx >= 3:
                row = next(r for r in pool if len(trainer.image_paths(r)) == 10 and any(
                    e.get("native_response_optional") for e in r.get("history", [])))
            else:
                row = next(pool)
            prompt = trainer.compile_native_row(row, proc, cfg)
            if idx == 2 and split == "train":
                tp = trainer.verified_teacher_prompt(prompt, proc.tokenizer, row["teacher"],
                                                      row=row, processor=proc, config=cfg)
                if tp is None or tp.boundary_pos != tp.input_ids.size(1) - 1:
                    raise ValueError("Missing or invalid decision boundary")
            print(stage, split, "frames", len(prompt.image_grid_thw), "tokens", prompt.input_ids.size(1),
                  "plan", prompt.plan_visible, flush=True)


if __name__ == "__main__":
    main()

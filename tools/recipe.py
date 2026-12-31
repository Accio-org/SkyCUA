"""Preview a stage by default. Execute only with --run and a trusted local dataset."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.launch import command
from tools.verify_data import STAGES, verify, verify_media

FORMAT = "qwen38_tool_v1"


def build(phase, data, base, output):
    train, val = [data / f for f in STAGES[phase]]
    if phase in ("grounding", "action", "reasoning"):
        n = list(STAGES).index(phase) + 1
        args = argparse.Namespace(family="27b", data_dir=data, model_dir=base, output_dir=output,
                                  stage3_distillation=True, moe=False, steps=None, resume=False, init_stage1=None)
        cmd = command(args, n)
        for flag, file in [("--data",train),("--val-data",val)]:
            cmd[cmd.index(flag)+1] = str(file)
        return cmd
    final = phase == "collaboration"
    init = output / ("handoff/step-800" if final else "stage3/best")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8",
           "scripts/train_skycua.py", "--stage", "stage3", "--model-path", str(base),
           "--init", str(init), "--data", str(train), "--val-data", str(val), "--output-dir", str(output/phase),
           "--steps", "150" if final else "800", "--grad-accum", "8" if final else "4",
           "--seed", "20261228" if final else "20261226", "--save-every", "50" if final else "200",
           "--eval-every", "150" if final else "200", "--format-version", FORMAT]
    cmd += """--action-version 4 --system-prompt-variant compact --native-system-prompt-variant full
              --fast-keep-last-think --fast-think-max-tokens 384 --slow-plan-handoff
              --drag-end-condition start_conditioned --variable-browser-scroll --fast-state-feedback
              --max-images 10 --far-history-max-pixels 131072 --recent-history-frames 1 --mixed-history-dropout
              --recovery-loss-weight 2.0 --prefix-bidir --lora-all-full-attn --lora-start-layer 12
              --lora-rank 64 --lora-alpha 128 --lr 2e-5 --adapter-lr 2e-5 --head-lr 2e-5
              --router-lr 3e-4 --slot-lr 2e-5 --offset-l1-weight 1 --anchor-kl-weight 0.25
              --attention sdpa --checkpointing --check-native --wandb-project skycua --wandb-run-name""".split()
    cmd.append("27b_" + phase)
    if final:
        cmd.extend(["--prefetch-workers","4","--prefetch-size","12","--collaboration"])
    return cmd


def launch_command(phase, data, base, output, *, smoke=False, wandb=False):
    cmd = build(phase, data, base, output)
    if not wandb:
        for flag in ("--wandb-project", "--wandb-run-name"):
            i = cmd.index(flag)
            del cmd[i:i+2]
    if smoke:
        cmd.extend(["--smoke"])
        for flag, value in (("--steps", "2"), ("--grad-accum", "1"),
                            ("--save-every", "2"), ("--eval-every", "2")):
            cmd[cmd.index(flag) + 1] = value
        if "--init" in cmd:
            i = cmd.index("--init") + 1
            cmd[i] = str(Path(cmd[i]).with_name("step-2"))
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["all", *STAGES])
    for arg in ("data", "base", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--run", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Two test updates per phase in a separate subdirectory")
    p.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    args = p.parse_args()
    root, base, output = args.data.resolve(), args.base.resolve(), args.output.resolve()
    if args.smoke:
        output = output / "smoke"
    phases = list(STAGES) if args.phase == "all" else [args.phase]
    commands = [launch_command(phase, root, base, output, smoke=args.smoke, wandb=args.wandb)
                for phase in phases]
    for cmd in commands:
        print(shlex.join(cmd), flush=True)
    if not args.run:
        return
    if not (base / "config.json").is_file():
        p.error("Backbone missing")
    for cmd in commands:
        if Path(cmd[cmd.index("--output-dir")+1]).exists():
            p.error("Choose a fresh output directory")
    for phase in phases:
        verify(root, phase)
    verify_media(root)
    env = dict(os.environ, SKYCUA_DATA_DIR=str(root), HF_HUB_OFFLINE="1")
    for phase, cmd in zip(phases, commands):
        if "--init" in cmd:
            source = Path(cmd[cmd.index("--init")+1])
            if not all((source / f).is_file() for f in ("config.json", "delta.safetensors")):
                p.error(f"Previous stage checkpoint missing at {source}")
        print(f"Starting {phase}", flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()

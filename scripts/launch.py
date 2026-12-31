"""Recipe arguments and the audited Stage 3 teacher binding. Use tools/recipe.py."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


PROFILES = {
    "9b": ("UI-Venus-2-9B", "venus2_native_v1", "9B", "9b"),
    "27b": ("Qwen3.8-27B", "qwen38_tool_v1", "27B", "27b"),
    "35b": ("Agent-Venus-35BA3B", "agent_venus_v1", "AV35_unified", "av35"),
}


def refusal_call(row):
    """Only the two audited infeasibility executors bind a specific CallUser to fail."""
    from skycua import native_protocol as native
    domain = row["domain"]
    source = row.get("verification")
    desktop = source == "osgenesis_programmatic_verify" and domain == "desktop"
    reviewed = (source == "independent_visual_review_and_calluser_roundtrip"
                and row.get("executor_binding") == "CallUser_as_infeasible_only"
                and domain in ("desktop", "browser") and row["fail_text_only"]["verified"] is True)
    if (not (desktop or reviewed) or row.get("verified") is not True
            or row.get("terminal_reason") != "task_infeasible" or row["action"] != {"kind":"fail"}):
        raise ValueError("Unbound refusal")
    op = native.parse_native_action(domain, row["api_teacher_response"])
    if op.name != "CallUser" or not op.kwargs.get("content", "").strip():
        raise ValueError("Missing refusal explanation")
    if reviewed and op.kwargs["content"] != row["refusal"]:
        raise ValueError("Refusal payload changed")
    return op


def reasoning_trainer():
    """Bind only an audited terminal action during teacher comparison.

    The fast fail label has no general native inverse. The original executor
    payload supplies it here. All token, image and identity checks still run.
    The protocol module, ordinary inference and history projection are untouched.
    """
    from contextvars import ContextVar
    from scripts import train_skycua as trainer
    if getattr(trainer, "_teacher_bound", False):
        return trainer
    protocol = trainer.native
    verify = trainer.verified_teacher_prompt
    bound = ContextVar("verified_refusal", default=None)

    class TeacherProtocol:
        def __getattr__(self, key):
            return getattr(protocol, key)

        def native_from_fast(self, domain, action):
            binding = bound.get()
            if binding and binding[0] == domain and action.kind == "fail":
                return binding[1]
            return protocol.native_from_fast(domain, action)

    def verified(prompt, tokenizer, teacher, *, row=None, **kwargs):
        if row is None or row["action"]["kind"] != "fail":
            return verify(prompt, tokenizer, teacher, row=row, **kwargs)
        token = bound.set((row["domain"], refusal_call(row)))
        try:
            return verify(prompt, tokenizer, teacher, row=row, **kwargs)
        finally:
            bound.reset(token)

    trainer.native = TeacherProtocol()
    trainer.verified_teacher_prompt = verified
    trainer._teacher_bound = True
    return trainer


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifests(data, stage, moe, distill=False):
    if distill and stage == 3:
        folder = data / "stage3" if (data / "stage3").is_dir() else data
        return folder/"stage3_train.jsonl", folder/"stage3_val.jsonl"
    prefix = f"stage{stage}"
    pair = data/f"{prefix}_train.jsonl", data/f"{prefix}_val.jsonl"
    if any(file.exists() for file in pair):
        if not all(file.is_file() for file in pair):
            raise FileNotFoundError("Incomplete portable manifest pair")
        return pair
    sub = ("processed", "stage2", "stage3_9b" if moe else "stage3_27b")[stage-1]
    name = "stage1_unified_grounding_v1.jsonl" if stage == 1 else f"stage{stage}_exposures.jsonl"
    val = "val_stage1.jsonl" if stage == 1 else "dev.jsonl"
    for folder in (data/sub, data/f"stage{stage}", data):
        if (folder/name).is_file():
            return folder/name, folder/val
    return data/sub/name, data/sub/val


def output(root, stage):
    return root / f"stage{stage}"


def reasoning_files(path, val, family):
    meta = read(path.parent/"stage3_manifest.json")
    audit = meta["leakage_audit"]
    if (type(audit["total_hits"]) is not int or audit["total_hits"] != 0
            or meta["action_version"] != 4 or meta["rows"] != 64000 + audit["rows"]
            or meta["unique_teacher_ids"] != 24224 + audit["rows"]):
        raise ValueError("Invalid enhanced data audit")
    stats = meta["validation"]["models"][family]
    if stats["new"] != audit["rows"] or stats["errors"] or stats["invalid_boundaries"]:
        raise ValueError("Incomplete cross-model validation")
    files = meta["files"]
    native = path.parent / "stage3_9b.jsonl"
    for f in [path, val] + ([native] if family == "9b" else []):
        entry = files[f.name]
        if (f.stat().st_size != entry["bytes"] or digest(f) != entry["sha256"]
                or entry["rows"] != (3001 if f == val else meta["rows"])):
            raise ValueError(f"Enhanced manifest mismatch: {f}")
    if files[val.name]["sha256"] != "83b36ab4773b61d268a1b857e4b00c4e6965a305eb55816ca27e8336e668f60b":
        raise ValueError("Expected validation set changed")
    return meta, native if family == "9b" else path


def validate_data(path, val, stage, processor, config, moe, model, family=None):
    from scripts import train_skycua as trainer
    summary = path.parent / ("teacher_summary.json" if stage == 3 else "assembly_summary.json")
    portable = path.name.endswith("_train.jsonl")
    entries = {}
    if family:
        trainer = reasoning_trainer()
        meta, path = reasoning_files(path, val, family)
        entries = meta["files"]
        new_ids = set()
        base_ids = set()
        images = set()
    elif portable:
        for metadata in (path.parent/"data_bundle_manifest.json",
                         path.parent/"manifests"/"data_bundle_manifest.json"):
            if not metadata.exists():
                continue
            records = read(metadata)["manifests"]
            entries = {r["portable"]: r for r in records}
            if len(entries) != len(records):
                raise ValueError("Duplicate portable manifest entry")
            for file in (path, val):
                item = entries.get(file.name)
                if not item or item["sha256"] != digest(file) or file.stat().st_size != item["bytes"]:
                    raise ValueError(f"Portable manifest hash or size mismatch: {file}")
    elif stage > 1 and (not moe or summary.exists()):
        info = read(summary)
        if info["leakage"]["total_hits"] or info["action_version"] != 4:
            raise ValueError("Unverified data assembly")
        for file in (path, val):
            if digest(file) != info["sha256"][file.name]:
                raise ValueError(f"Changed data: {file}")
        if stage == 3 and not moe and (info.get("format_version") != config.format_version
                                      or info["tokenizer_sha256"] != digest(model/"tokenizer.json")):
            raise ValueError("Teacher tokenizer mismatch")
    teachers = set()
    checked = False
    for file in (path, val):
        count = 0
        for count, row in enumerate(trainer.read_rows(file), 1):
            if row.get("dry_run") or (stage > 1 and row.get("action_version") != 4):
                raise ValueError(f"Invalid training row {file}:{count}")
            if family:
                paths = [row["image_path"], *row["image_paths"]]
                paths.extend(e[key]["image_path"] for e in row["history"]
                             for key in ("observation_before", "observation_after"))
                if any(not p.startswith(str(path.parent)+os.sep) or ".." in Path(p).parts for p in paths):
                    raise ValueError("Image outside data root")
                images.update(paths)
                if Path(row["image_path"]).parent.parent.name == "images_plus":
                    if file != path or not row.get("teacher") or row["id"] in new_ids:
                        raise ValueError("Invalid or duplicate enhanced row")
                    new_ids.add(row["id"])
                else:
                    base_ids.add(row["id"])
            if count == 1:
                trainer.compile_native_row(row, processor, config)
            t = row.get("teacher")
            if stage == 3 and t is not None:
                if t.get("verified") is not True or not t.get("cot") or family and not t["cot"].strip():
                    raise ValueError("Unverified teacher")
                teachers.add(row["id"])
                if not checked and len(trainer.image_paths(row)) == 3:
                    fast = trainer.compile_native_row(row, processor, config)
                    tp = trainer.verified_teacher_prompt(fast, processor.tokenizer, t, row=row,
                                                         processor=processor, config=config)
                    if tp is None or len(tp.image_grid_thw) != 3 or tp.boundary_pos != tp.input_ids.size(1) - 1:
                        raise ValueError("Teacher boundary mismatch")
                    checked = True
        if entries and count != entries[file.name]["rows"]:
            raise ValueError(f"Incorrect portable row count in {file}")
        if not count or file == path and count != (meta["rows"] if family else {1: 88955, 2: 96000, 3: 64000}[stage]):
            raise ValueError(f"Incomplete manifest: {file} ({count})")
        print(f"Stage {stage} {file.name} rows={count}", flush=True)
    if stage == 3:
        if family:
            if new_ids & base_ids or len(new_ids) != meta["leakage_audit"]["rows"]:
                raise ValueError("New ID collision or count mismatch")
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(16) as pool:
                if (len(images) != meta["base"]["images"] + meta["images_plus"]["count"]
                        or not all(pool.map(os.path.isfile, images))):
                    raise ValueError("Missing enhanced dataset images")
        if len(teachers) != (meta["unique_teacher_ids"] if family else 24224) or not checked:
            raise ValueError(f"Unexpected teacher coverage: {len(teachers)}")
        print(f"Verified {len(teachers)} unique teacher IDs and a three-frame boundary")


def source_checkpoint(args, stage):
    if stage == 2 and args.init_stage1:
        return args.init_stage1.resolve()
    return output(args.output_dir, stage-1)/"best"


def enhanced(args, stage):
    return stage == 3 and getattr(args, "stage3_distillation", False)


def steps(args, stage):
    return (args.steps or 2300) if enhanced(args, stage) else {1: 2780, 2: 3000, 3: 2000}[stage]


def command(args, stage):
    data, val = manifests(args.data_dir, stage, args.moe or getattr(args, "family", None) == "9b", enhanced(args, stage))
    out = output(args.output_dir, stage)
    family = getattr(args, "family", "35b" if args.moe else "27b")
    distill = enhanced(args, stage)
    worker = ["scripts/train_skycua.py"]
    if distill:
        worker = ["scripts/launch.py", "--reasoning-worker"]
        if family == "9b":
            data = data.parent / "stage3_9b.jsonl"
    lr, router, slot = [("5e-4", "5e-4", "5e-5"), ("1e-4", ".002", "5e-5"),
                        ("3e-5", ".0005", "3e-5")][stage-1]
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8",
           *worker, "--stage", f"stage{stage}", "--model-path", args.model_dir,
           "--data", data, "--val-data", val, "--output-dir", out, "--grad-accum", "4", "--seed", "42",
           "--save-every", "500", "--eval-every", "500", "--format-version", PROFILES[family][1],
           "--action-version", "4", "--system-prompt-variant", "compact", "--native-system-prompt-variant", "full",
           "--drag-end-condition", "start_conditioned", "--variable-browser-scroll", "--fast-state-feedback",
           "--check-native", "--lr", lr, "--adapter-lr", lr, "--head-lr", lr, "--router-lr", router,
           "--slot-lr", slot, "--offset-l1-weight", "1.0", "--anchor-kl-weight", "0.25", "--attention", "sdpa"]
    cmd += ["--steps", str(steps(args, stage))]
    if stage > 1:
        cmd += ["--prefix-bidir", "--lora-all-full-attn",
                "--lora-start-layer", "12", "--lora-rank", "64", "--lora-alpha", "128"]
    if args.resume and (out/"latest.json").is_file():
        cmd += ["--resume", out]
    elif stage > 1:
        cmd += ["--init", source_checkpoint(args, stage)]
    if args.resume and not (out/"latest.json").exists() and (out/"native_baseline.pt").is_file():
        cmd.append("--restart-before-save")
    if args.moe:
        cmd += ["--no-cpu-ngram-offload", "--no-reshard-after-forward", "--no-fsdp2",
                "--checkpointing" if stage == 3 and args.stage3_checkpointing else "--no-checkpointing"]
    else:
        cmd += ["--no-checkpointing" if getattr(args, "fast_dense", False) and stage == 2 else "--checkpointing"]
    if distill or not args.moe or os.environ.get("WANDB_API_KEY"):
        cmd += ["--wandb-project", "skycua", "--wandb-run-name", f"{PROFILES[family][3]}_stage{stage}"]
    return list(map(str, cmd))


if __name__ == "__main__":
    if sys.argv[1:2] != ["--reasoning-worker"]:
        raise SystemExit("Use tools/recipe.py for the supported 27B workflow")
    del sys.argv[1]
    reasoning_trainer().main()

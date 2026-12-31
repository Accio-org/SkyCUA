# Training SkyCUA-27B

Use Python 3.12. Set `BASE` to the local [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) backbone or the `backbone` directory in a complete SkyCUA model, `DATA` to the SkyCUA dataset snapshot from Hugging Face, and `OUT` to a fresh output directory.

```bash
python -m pip install -c constraints.txt -e '.[train]'
python tools/recipe.py all --data "$DATA" --base "$BASE" --output "$OUT" --run
```

This verifies the manifests and media, then runs four stages with eight workers. Stage 4 has two consecutive phases, `handoff` and `collaboration`. The loader reads the media archives directly. Training writes metrics to each phase's `metrics.jsonl`. To log to W&B as well, install `.[tracking]`, sign in and add `--wandb`.

- With a complete model, run `python tools/preflight.py "$DATA" "$MODEL"` to verify its files and compile training and validation prompts on CPU.
- Omit `--run` to preview the commands.
- Add `--smoke` to test two updates per phase under `$OUT/smoke`. Each phase loads the previous phase's second checkpoint.
- Replace `all` with a phase name to run one phase with the input shown below.

| Stage | Phase | Input under OUT | Output | Updates | Batch |
|---|---|---|---|---:|---:|
| 1 | grounding | base | stage1 | 2,780 | 32 |
| 2 | action | stage1/best | stage2 | 3,000 | 32 |
| 3 | reasoning | stage2/best | stage3 | 2,300 | 32 |
| 4 | handoff | stage3/best | handoff | 800 | 32 |
| 4 | collaboration | handoff/step-800 | collaboration | 150 | 64 |

## Export a complete model

Package the trained policy, backbone, tokenizer and image processor into a new directory. Use the [inference environment](../README.md) to serve it.

```bash
python tools/export_model.py --base "$BASE" --checkpoint "$OUT/collaboration/step-150" --output "$OUT/SkyCUA-27B"
skycua-serve --model "$OUT/SkyCUA-27B"
```

# Interactive evaluation

Start the [SkyCUA service](../README.md). Run the evaluator from the repository root in a second environment.

```bash
uv venv --python 3.12 .eval
source .eval/bin/activate
uv pip install -c constraints.txt -e '.[evaluation]'
python -m playwright install chromium
```

## Environments

Use trusted local checkouts and disposable benchmark environments. The runner executes the benchmark's app servers and grading code.

| Benchmark | Required local files | Tasks | Step limit |
|---|---|---:|---:|
| [OSWorld](https://github.com/xlang-ai/OSWorld) | Install DesktopEnv following the upstream setup guide. Point the runner at `evaluation_examples/examples` and supply a resettable VM. Ubuntu guests use `xclip` for clipboard operations. | 50 | 100 |
| [WebArena-Infinity](https://github.com/web-arena-x/webarena-infinity) | Repository root at revision `1ca77813` containing `apps/*/server.py`, `real-tasks.json` and the task verifiers | 282 | 50 |
| [ScaleWoB](https://huggingface.co/datasets/hysi-lab/scalewob-verl) | Dataset root containing `train.parquet`, `validation.parquet` and extracted apps under `env_root/scalewob-env` | 162 | 25 |
| [WebGames](https://github.com/convergence-ai/webgames) | Web app directory containing `src/router/routes.ts` and `dist/index.html`. Run `npm ci && npm run build` there. | 22 | 25 |

## Run

```bash
python tools/evaluate_dynamic.py webarena "$ARENA" --check
python tools/evaluate_dynamic.py webarena "$ARENA" --check-env
python tools/evaluate_dynamic.py webarena "$ARENA" --limit 1 --output first.jsonl
```

`--check` validates the inventory without launching an environment. `--check-env` runs a center click and calls the first task's grader without contacting a model.

```bash
python tools/evaluate_dynamic.py osworld "$OSWORLD/evaluation_examples/examples" --provider vmware --vm "$VM" --output desktop.jsonl
python tools/evaluate_dynamic.py webarena "$ARENA" --output browser.jsonl
python tools/evaluate_dynamic.py scalewob "$SCALEWOB" --output mobile.jsonl
python tools/evaluate_dynamic.py webgames "$WEBGAMES" --output games.jsonl
```

Use `--endpoint http://127.0.0.1:8000` to select a service. The default `--mode dual` keeps up to nine previous frames, checks completion and hands control back after a single slow turn. Other modes are `fast` and `native`. Override the step limit with `--steps`.

Each run writes a new JSONL file with one record per task. Records contain the task ID, score, stop reason, action kinds, route and timing. The final summary reports the arithmetic mean of task scores and whether the full split ran.

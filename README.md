<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/skycua_logo_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/skycua_logo_light.svg">
  <img alt="SkyCUA: Towards Real-Time Computer-Use Agents" src="assets/skycua_logo_light.svg" width="660">
</picture>

<p>
  <a href="https://arxiv.org/pdf/2612.48821"><img src="https://img.shields.io/badge/arXiv-2612.48821-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv Paper"></a>
  <a href="https://accio-org.github.io/SkyCUA"><img src="https://img.shields.io/badge/SkyCUA-Project_Page-0284C7?style=for-the-badge&logo=googlechrome&logoColor=white" alt="SkyCUA Project Page"></a>
  <a href="https://huggingface.co/collections/Accio-Lab/skycua"><img src="https://img.shields.io/badge/Hugging_Face-SkyCUA-FF9D00?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face"></a>
</p>

</div>

---

## Real-Time Demos

All clips play at **1&times; real-time speed**. Watch all **35 HD demos** on the [Project Page](https://accio-org.github.io/SkyCUA).

### Reflexes &amp; Games

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/click_grid_9b.webp" alt="SkyCUA vs. Skydive on Click Grid" width="100%"><br>
      <b>Click Grid</b> &middot; 3.65&times; the click rate of Skydive
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/marsh_shot_9b.webp" alt="SkyCUA vs. Skydive on Marsh Shot" width="100%"><br>
      <b>Marsh Shot</b> &middot; 8.7&times; faster than Skydive
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/fruit_blitz_9b.webp" alt="SkyCUA vs. the base model on Fruit Blitz" width="100%"><br>
      <b>Fruit Blitz</b> &middot; 68 vs. 0 points
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/whac_a_mole_9b.webp" alt="SkyCUA vs. the base model on Whac-A-Mole" width="100%"><br>
      <b>Whac-A-Mole</b> &middot; 99 vs. 3 points
    </td>
  </tr>
</table>

### SkyCUA on Desktop &amp; Web &amp; Mobile &amp; Games

<table>
  <tr>
    <td align="center" width="50%">
      <b>Desktop</b> &middot; Writer Spacing<br>
      <img src="assets/demos/desktop_writer.webp" alt="SkyCUA applies double spacing to two paragraphs in LibreOffice Writer" width="100%">
    </td>
    <td align="center" width="50%">
      <b>Web</b> &middot; Handshake<br>
      <img src="assets/demos/web_handshake.webp" alt="SkyCUA adds Boston and Denver to location preferences on Handshake" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <b>Mobile</b> &middot; Uber &amp; Best Buy<br>
      <img src="assets/demos/mobile_apps.webp" alt="Two SkyCUA sessions in Uber and Best Buy" width="100%">
    </td>
    <td align="center" width="50%">
      <b>Games</b> &middot; Neon Breakout<br>
      <img src="assets/demos/games_breakout.webp" alt="SkyCUA plays Neon Breakout and catches the ball with the paddle" width="100%">
    </td>
  </tr>
</table>

<details>
<summary><b>More 1&times; HD Demos: SkyCUA vs. Skydive, Mobile &amp; Games</b></summary>
<br>
<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/marsh_shot_27b.webp" alt="SkyCUA clears five waves in Marsh Shot" width="100%"><br>
      <b>Marsh Shot</b> &middot; Clear 5 waves in 1.84s
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/reef_keeper_9b.webp" alt="SkyCUA vs. Skydive on Reef Keeper" width="100%"><br>
      <b>Reef Keeper</b> &middot; 1.00 vs. 0.533
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/neon_breakout_9b.webp" alt="SkyCUA vs. the base model on Neon Breakout" width="100%"><br>
      <b>Neon Breakout</b> &middot; 95 vs. 12 points
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/mobile_bilibili_27b.webp" alt="SkyCUA completes checkout in Bilibili on ScaleWoB" width="100%"><br>
      <b>Bilibili</b> &middot; Complete checkout in 7.1s
    </td>
  </tr>
</table>
</details>

---

## News

- **[2026-12-31]** **[SkyCUA-27B](https://huggingface.co/Accio-Lab/SkyCUA)** and **[SkyCUA-Data](https://huggingface.co/datasets/Accio-Lab/SkyCUA-Data)** are now available on Hugging Face!
- **[2026-12-31]** Our **[GitHub repository](https://github.com/Accio-org/SkyCUA)** is now live with training, inference, and evaluation code!
- **[2026-12-30]** Our paper **[SkyCUA: Towards Real-Time Computer-Use Agents](https://arxiv.org/pdf/2612.48821)** is now released on arXiv (`arXiv:2612.48821`)!

---

## Key Numbers

#### SkyCUA-27B (`Qwen3.8-27B`)

| Benchmark | Native / Reference | **SkyCUA-27B** | Speedup / Model Time |
| :--- | :---: | :---: | :---: |
| **OSWorld-50** | `57.62%` | **`65.62%`** (`+8.00 pp`) | **`4.04×`** (`307.1s → 75.9s`) |
| **WebArena-282** | `54.26%` | **`62.77%`** (`+8.51 pp`) | **`4.09×`** (`134.0s → 32.8s`) |
| **ScaleWoB-162** | `77.78%` | **`84.57%`** (`+6.79 pp`) | **`4.34×`** (`35.74s → 8.23s`) |
| **WebGames-22** | `63.64%` | `54.55%` (`-9.09 pp`) | **`4.53×`** (`687.4s → 151.8s`) |
| **Click Grid (`16×16`)** | `153 CPM` *(Skydive)* | **`262 CPM`** | **`1.71×`** vs. Skydive |
| **Aim Trainer** | `504 ms` *(Skydive)* | **`315.3 ms`** | **`1.60×`** vs. Skydive |
| **Marsh Shot (`24 FPS`)** | `10.88 s` *(Skydive)* | **`1.84 s`** | **`5.91×`** vs. Skydive |


#### SkyCUA-9B (`UI-Venus-2-9B`)

| Benchmark | Native / Reference | **SkyCUA-9B** | Speedup / Model Time |
| :--- | :---: | :---: | :---: |
| **OSWorld-50** | `51.62%` | **`53.62%`** (`+2.00 pp`) | **`3.93×`** (`138.1s → 35.1s`) |
| **WebArena-282** | `55.32%` | **`58.16%`** (`+2.84 pp`) | **`1.83×`** (`38.77s → 21.2s`) |
| **ScaleWoB-162** | `74.07%` | **`77.78%`** (`+3.71 pp`) | **`6.74×`** (`18.73s → 2.78s`) |
| **WebGames-22** | `45.45%` | `40.91%` (`-4.54 pp`) | **`6.92×`** (`217.2s → 31.4s`) |
| **Click Grid (`16×16`)** | `153 CPM` *(Skydive)* | **`558 CPM`** | **`3.65×`** vs. Skydive |
| **Aim Trainer** | `504 ms` *(Skydive)* | **`208.3 ms`** | **`2.42×`** vs. Skydive |
| **Marsh Shot (`24 FPS`)** | `10.88 s` *(Skydive)* | **`1.25 s`** | **`8.70×`** vs. Skydive |

---

## Quick Start with the SkyCUA vLLM Engine

The [SkyCUA engine](src/skycua/serving/vllm_unified/qwen35_engine.py) shares one resident backbone between the [fast action path](src/skycua/serving/vllm_unified/vllm_overlay/qwen35_fast.py) and vLLM generation. It reuses visual features across turns and passes the slow path's plan back to the fast path.

Use Linux `x86-64` with a CUDA build toolchain and [`uv`](https://docs.astral.sh/uv/). Run from the repository root and point `MODEL` at the complete `SkyCUA-27B` directory. [`requirements-vllm.txt`](requirements-vllm.txt) installs SkyCUA, the pinned vLLM wheel, and Flash Linear Attention.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements-vllm.txt

export MODEL=/path/to/SkyCUA-27B
skycua-serve --model "$MODEL" --backend vllm
```

The first launch compiles kernels. In a second terminal, wait until `/readyz` reports `"ready":true` and `"backend":"vllm_unified"`, then request an action:

```bash
source .venv/bin/activate
curl -fsS --retry 90 --retry-delay 5 http://127.0.0.1:8000/readyz
python examples/predict.py screen.png "Open the formatting menu"
```

The client prints a structured action. Your application executes it and passes back the next screenshot. See the [multi-turn client example](examples/predict.py).

---

## Deployment

The service listens on `127.0.0.1:8000` by default. To accept connections on all IPv4 interfaces, add `--host 0.0.0.0` and restrict access to trusted clients. Connect using the server’s IP address or hostname.

### Split Fast / Slow Workers

For concurrent sessions, assign dedicated fast and slow workers (`/readyz` reports `vllm_split`):

```bash
skycua-serve --model "$MODEL" --backend vllm --fast 0 --slow 1
```

Verify all model shards and protocol signatures against [`configs/checkpoint.json`](configs/checkpoint.json):

```bash
python tools/verify_model.py "$MODEL"
```

### Transformers Backend

For a lightweight Transformers-only setup (fresh Python 3.12 environment):

```bash
python -m pip install -c constraints.txt -e '.[serve]'
skycua-serve --model /path/to/SkyCUA-27B --backend transformers
```

For single-image local inference without starting a server:

```bash
python examples/decide.py /path/to/SkyCUA-27B screen.png "Open the formatting menu"
```

---

## Evaluation

### Grounding Evaluation

With `skycua-serve` running, evaluate on `osworld_g`, `osworld_g_r`, `screenspot_pro`, or `screenspot_v2`:

```bash
python tools/evaluate.py osworld_g /path/to/OSWorld-G --limit 3
```

Remove `--limit` for the full split and pass `--output predictions.jsonl` to save per-sample predictions.

### Interactive Evaluation

Run **OSWorld-50**, **WebArena-Infinity-282**, **ScaleWoB-162**, or **WebGames-22** against the same SkyCUA service via [`tools/evaluate_dynamic.py`](tools/evaluate_dynamic.py). See [`docs/evaluation.md`](docs/evaluation.md) for environment setup and flags (`--mode dual|fast|native`, `--steps`, `--endpoint`):

```bash
python tools/evaluate_dynamic.py webarena "$ARENA" --output browser.jsonl
```

---

## Training

Run all training stages and export a standalone serving bundle via [`tools/recipe.py`](tools/recipe.py) and [`tools/export_model.py`](tools/export_model.py):

```bash
python -m pip install -c constraints.txt -e '.[train]'
python tools/recipe.py all --data "$DATA" --base "$BASE" --output "$OUT" --run
python tools/export_model.py --base "$BASE" --checkpoint "$OUT/collaboration/step-150" --output "$OUT/SkyCUA-27B"
```

[Full training runbook](docs/runbook.md) &middot; [Stage manifests](configs/stages.json) &middot; [Model implementation](src/skycua/unified_agent.py)

---

## Citation

```bibtex
@article{guo2026skycua,
  title   = {{SkyCUA}: Towards Real-Time Computer-Use Agents},
  author  = {Guo, Yuhan and Wang, Pengfei and Shi, Qiankun and Ji, Feng and Qi, Wang and He, Yidong and Xie, Sicong and Zhang, Guannan and Jin, Xin and Zeng, Wenjun},
  journal = {arXiv preprint arXiv:2612.48821},
  year    = {2026},
  eprint  = {2612.48821},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url     = {https://arxiv.org/abs/2612.48821}
}
```

## License

SkyCUA code is licensed under the [Apache License 2.0](LICENSE).

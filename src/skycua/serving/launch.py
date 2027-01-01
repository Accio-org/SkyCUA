"""Start a local SkyCUA inference endpoint."""
import argparse
import os
from importlib.util import find_spec
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="Complete SkyCUA model directory")
    p.add_argument("--base", type=Path, help="Backbone for a training checkpoint")
    p.add_argument("--delta", type=Path, help="Training checkpoint directory")
    p.add_argument("--backend", choices=("auto", "transformers", "vllm"), default="auto",
                   help="Auto uses vLLM when installed and Transformers otherwise")
    p.add_argument("--host", default="127.0.0.1",
                   help="Bind address (default 127.0.0.1). Use 0.0.0.0 only on a trusted network.")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--fast", help="Visible device indices, e.g. 0 or 0,1")
    p.add_argument("--slow", help="Separate native workers. Omit to share the resident model.")
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--max-queue", type=int, default=64)
    p.add_argument("--max-num-seqs", type=int, default=16, help="Concurrent sequences per separate slow worker")
    p.add_argument("--entropy-threshold", type=float, default=0.8)
    p.add_argument("--max-graphs", type=int, default=int(os.environ.get("SKYCUA_MAX_GRAPHS", "0")))
    args = p.parse_args()
    if not 1 <= args.port <= 65535:
        p.error("Port out of range")
    os.environ.update(VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    os.environ.setdefault("OMP_NUM_THREADS","1")
    os.environ.setdefault("VLLM_LOGGING_LEVEL","ERROR")
    from .server import serve, parse_gpus
    from .identity import native_format
    from ..bundle import policy_weights, resolve_model
    if args.model is not None:
        if args.base or args.delta:
            p.error("Use --model alone for a complete model")
        base, delta = resolve_model(args.model.resolve())
    else:
        if not args.base or not args.delta:
            p.error("Supply --model, or both --base and --delta for training checkpoints")
        base, delta = args.base.resolve(), args.delta.resolve()
        for f in (base/"config.json", delta/"config.json", policy_weights(delta)):
            if not f.is_file():
                p.error(f"Missing {f.name} in the supplied local directories")
    native_format(base)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible is not None else None

    def physical(selection):
        ids = parse_gpus(selection)
        if devices is None:
            return ",".join(ids)
        if not all(d.isdecimal() for d in devices) or max(map(int, ids)) >= len(devices):
            p.error("Use valid relative indices within a numeric visible-device list")
        return ",".join(devices[int(i)] for i in ids)

    fast = physical(args.fast or "0")
    slow = physical(args.slow) if args.slow else None
    backend = args.backend
    if backend == "auto":
        backend = "vllm" if find_spec("vllm") is not None else "transformers"
    if backend == "transformers":
        if slow:
            p.error("--slow requires the vLLM backend")
        options = dict(backend="hf", gpus=fast)
    elif slow:
        options = dict(backend="vllm_split", fast_gpus=fast, slow_gpus=slow,
                       max_num_seqs=args.max_num_seqs, max_graphs=args.max_graphs)
    else:
        options = dict(backend="vllm_unified", gpus=fast, max_graphs=args.max_graphs)
    print(f"Starting SkyCUA with {backend}", flush=True)
    serve(str(base), str(delta), host=args.host, port=args.port, max_queue=args.max_queue,
          entropy_threshold=args.entropy_threshold, max_model_len=args.max_model_len,
          **options)


if __name__ == "__main__":
    main()

"""In-process vLLM policy for the two dense Qwen3.5 backbones."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from ..vllm_native import native_prompt, teacher_prediction
from ..policy import LocalPolicy, Prediction
from ..prefix_cache import prefix_cache_enabled
from ..sampling import sampling_options
from ..types import TimingMs


def is_qwen35(model_path):
    """Dispatch on the local backbone. Older signed deltas omit backbone_type."""
    path = Path(model_path) / "config.json"
    return path.is_file() and json.loads(path.read_text()).get("model_type") == "qwen3_5"


class Qwen35Backend:
    """Own one TP=1 replica. LocalPolicy holds its lock across both routes."""

    max_model_len = 131072

    def __init__(self, model, delta, *, max_graphs=12, llm_options=None, max_model_len=None):
        from .engine import graph_options, require_vllm

        # apply_model must return local references. Serializing the model defeats sharing.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ.setdefault("VLLM_RT_FUSED_VIT", "1")
        LLM, self.sampling = require_vllm()
        from .vllm_overlay.qwen35_fast import Qwen35Fast

        model_cfg = json.loads((Path(model) / "config.json").read_text())
        cfg = model_cfg.get("text_config", {})
        is_quantized = "quantization_config" in model_cfg
        # Only the two replayed dense configurations used FP8 KV. Leave
        # other cache dtypes opt-in until separately checked.
        shape = (cfg.get("num_hidden_layers"), cfg.get("hidden_size"))
        verified = (shape in {(32, 4096), (64, 5120)}
                    and (llm_options or {}).get("kv_cache_dtype", "fp8") == "fp8")
        options = {
            "max_model_len": self.max_model_len if max_model_len is None else max_model_len,
            "max_num_seqs": 1,
            "max_num_batched_tokens": 4096,
            "enable_chunked_prefill": True,
            "enable_prefix_caching": prefix_cache_enabled(verified=verified),
            "limit_mm_per_prompt": {"image": 10, "video": 0},
            "kv_cache_dtype": "fp8",
            "compilation_config": dict(graph_options(), decode_cudagraph_capture_request_sizes=[1]),
        }
        options.update(llm_options or {})
        allow_quant = os.getenv("SKYCUA_ALLOW_QUANTIZED_BACKBONE", "0") == "1"
        wants_quant = is_quantized or bool(options.get("quantization") or options.get("quantization_config"))
        if (options.get("kv_cache_dtype") not in ("auto", "bfloat16", "fp8")
                or (wants_quant and not allow_quant)):
            raise ValueError(
                "Expected dense BF16 weights (or quantized backbone with SKYCUA_ALLOW_QUANTIZED_BACKBONE=1) "
                "and auto, BF16 or FP8 KV"
            )
        if options.get("tensor_parallel_size", 1) != 1 or options.get("pipeline_parallel_size", 1) != 1:
            raise ValueError("Qwen35Backend requires one local rank")
        self.max_model_len = options["max_model_len"]
        if self.max_model_len < 1:
            raise ValueError("Expected a positive context length")
        # Retain a 2x upper bound over active KV dtype for hybrid page alignment.
        layers = cfg.get("layer_types", []).count("full_attention") or cfg.get("num_hidden_layers", 64) // 4
        kv_bytes = 4 * layers * cfg.get("head_dim", 256) * cfg.get("num_key_value_heads", 4)
        kv_scale = 1 if options.get("kv_cache_dtype") == "fp8" else 2
        options.setdefault("kv_cache_memory_bytes", max(2 << 30, kv_scale * kv_bytes * self.max_model_len))
        self.options = options
        self.llm = LLM(model=str(model), dtype="bfloat16", **options)
        (live,) = self.llm.apply_model(lambda m: m)
        self.fast = Qwen35Fast(live, model, delta, max_graphs=max_graphs)

    def accelerators(self):
        from .engine import accelerator_info

        return accelerator_info(self.fast, self.options, runtime=self.llm.llm_engine.vllm_config)

    def _native_prompt(self, request, image):
        cfg = self.fast.cfg
        return native_prompt(self.fast.processor, cfg.format_version, request, image,
                             max_images=cfg.max_images, config=cfg, variant=cfg.native_system_prompt_variant)

    def predict(self, request, image, route):
        if route == "fast":
            return self.fast.step(request, image)
        start = time.perf_counter()
        prompt = self._native_prompt(request, image)
        options = sampling_options(request, prompt, self.fast.processor, self.max_model_len,
                                   format_version=self.fast.cfg.format_version)
        if options is None:
            return Prediction(finish="length")
        params = self.sampling(**options, spaces_between_special_tokens=False)
        ready = time.perf_counter()
        response = self.llm.generate([prompt], params, use_tqdm=False)[0]
        timing = TimingMs(preprocess=(ready-start)*1000, model_total=(time.perf_counter()-ready)*1000)
        return teacher_prediction(request, response, self.fast.processor, self.fast.cfg.format_version, timing)


class Qwen35VllmUnifiedEngine(LocalPolicy):
    """Inherit Policy.act, validation, gating, escalation and native parsing unchanged."""

    def __init__(self, model_path, delta_path, *, max_graphs=12, llm_options=None,
                 max_model_len=None, fp8_moe=False, **policy_options):
        if fp8_moe is not False:
            raise ValueError("FP8 MoE requires the 35B backbone")
        backend = Qwen35Backend(model_path, delta_path, max_graphs=max_graphs, llm_options=llm_options,
                                max_model_len=max_model_len)
        super().__init__(model_path, delta_path, backend=backend, **policy_options)


def build_qwen35_vllm_policy(model_path, delta_path, **kwargs):
    return Qwen35VllmUnifiedEngine(model_path, delta_path, **kwargs)

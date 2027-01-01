"""Runtime settings for the dense dual-speed engine."""
import os


def require_vllm():
    from vllm import LLM, SamplingParams
    return LLM, SamplingParams


def _is_rocm():
    try:
        import torch
        return getattr(torch.version, "hip", None) is not None
    except ImportError:
        return False


def graph_options():
    # ROCm's ViT SDPA wrapper calls cu_seqlens.tolist(), which fails during
    # CUDA/HIP graph capture. Disable mm-encoder capture by default on ROCm
    # while keeping full/piecewise decoder graphs enabled.
    override = os.getenv("SKYCUA_ENCODER_GRAPH")
    encoder_graph = (not _is_rocm()) if override is None else override == "1"
    opts = dict(
        mode=3, cudagraph_mode="FULL_AND_PIECEWISE",
        cudagraph_mm_encoder=encoder_graph,
        max_prefill_cudagraph_capture_tokens=4096,
        prefill_cudagraph_capture_token_sizes=[512, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096],
    )
    if encoder_graph:
        opts["encoder_cudagraph_token_budgets"] = [2040]
        opts["encoder_cudagraph_max_vision_items_per_batch"] = 1
    return opts


def accelerator_info(fast, options, *, moe=False, runtime=None):
    graph = options.get("compilation_config") or {}
    eager = options.get("enforce_eager", False)
    encoder_graph = not eager and bool(graph.get("cudagraph_mm_encoder"))
    sizes = [] if eager else graph.get("prefill_cudagraph_capture_token_sizes", [])
    dtype = options.get("kv_cache_dtype", "auto")
    indexer = options.get("attention_config", {}).get("indexer_kv_dtype")
    if runtime is not None:
        compiled = runtime.compilation_config
        encoder_graph = not eager and compiled.cudagraph_mm_encoder
        sizes = (compiled.prefill_cudagraph_capture_token_sizes or []
                 if not eager and compiled.cudagraph_mode.has_piecewise_cudagraphs() else [])
        dtype = runtime.cache_config.cache_dtype
        if moe:
            indexer = runtime.attention_config.indexer_kv_dtype
    return dict(
        vit_cache_entries=fast.vit.cache.capacity, gpu_resize=fast.vit.gpu_resize,
        bucket_step=fast.bucket_step, max_graphs=fast.max_graphs,
        prefix_caching=options.get("enable_prefix_caching", False),
        gdn_fused=getattr(fast, "gdn_fused", None),
        vllm_conv=not moe and fast.conv_enabled,
        fused_vit_requested=os.getenv("VLLM_RT_FUSED_VIT") == "1",
        fused_vit_verified=False,
        kv_cache_dtype=dtype, indexer_kv_dtype=indexer,
        fp8_moe=options.get("moe_backend") == "cutlass",
        ple_gate=moe, gdn_prefill_conv=moe,
        encoder_graph=encoder_graph, prefill_graph_sizes=sizes,
        mtp=bool(options.get("speculative_config")),
    )

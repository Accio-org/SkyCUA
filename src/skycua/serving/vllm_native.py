"""Raw native inference with the upstream vLLM offline and V1 async APIs. No delta or fast heads."""
from __future__ import annotations

import asyncio
import os
import uuid
import time

from .policy import LocalPolicy, Prediction, _plan, native_usage, prompt_inputs, route_profile, verify_prompt_ids
from .prefix_cache import prefix_cache_enabled
from .sampling import sampling_options
from .types import RouteInfo, TimingMs
from .wire import decode_frame, validate


def native_prompt(processor, version, request, image, *, max_images=3, variant="full", config=None):
    from ..native_protocol import (
        AGENT_VENUS, XML_FORMATS,
        prepare_native_messages, xml_tools,
    )

    xml = version in XML_FORMATS
    profile = route_profile(request, "native", max_images, config)
    events, options = prompt_inputs(request, image, "native", version, profile, config, variant=variant)
    messages, images = prepare_native_messages(
        request.domain, request.task, image, events, profile=profile, **options,
    )
    # Match _compile_messages. Leave the actual vision padding to vLLM.
    qwen4 = version == AGENT_VENUS
    rendered = processor.apply_chat_template(
        messages, tokenize=qwen4, add_generation_prompt=True,
        enable_thinking=request.mode != "native_no_think",
        **({} if qwen4 else {"add_vision_id": False}),
        **({"tools": xml_tools(request.domain)} if xml else {}),
    )
    ids = processor.tokenizer.encode(rendered, add_special_tokens=False) if isinstance(rendered, str) else list(rendered)
    return dict(prompt_token_ids=ids, multi_modal_data={"image": images},
                mm_processor_kwargs={"size": {"shortest_edge": profile.min_pixels,
                                              "longest_edge": profile.max_pixels}})


def teacher_prediction(request, response, processor, version, timing):
    from ..native_protocol import XML_FORMATS

    verify_prompt_ids(request, response.prompt_token_ids)
    if not response.outputs:
        return Prediction(finish="error", timing=timing)
    output = response.outputs[0]
    return Prediction(
        generated_ids=tuple(output.token_ids) if request.return_token_ids else None,
        raw=output.text, finish=output.finish_reason or "error", agent_venus=version in XML_FORMATS,
        usage=native_usage(processor.tokenizer, len(response.prompt_token_ids), output.token_ids, request.mode),
        timing=timing,
    )


class VllmNativeBackend:
    native_only = True
    max_model_len = 131072
    prompt_config = None

    def __init__(self, model, *, teacher_format=None, tp=1, max_model_len=131072,
                 max_num_seqs=1, gpu_memory_utilization=None, kv_cache_dtype=None,
                 prompt_config=None, async_engine=False):
        if tp not in (1, 2) or max_model_len < 1 or max_num_seqs < 1:
            raise ValueError("Expected TP 1 or 2 and positive context length and capacity")
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        self.prompt_config = prompt_config
        # Split replicas always use AsyncLLM, even with a single admission slot.
        asynchronous = max_num_seqs > 1 or async_engine
        if tp > 1 or asynchronous:
            os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"

        from vllm import LLM, SamplingParams
        from .identity import native_format
        from ..native_protocol import AGENT_VENUS
        from ..prompt_compiler import load_processor

        self.format_version = native_format(model, teacher_format=teacher_format)
        self.prefix_cache_enabled = prefix_cache_enabled(verified=asynchronous)
        self.max_num_seqs = max_num_seqs
        self.processor = load_processor(str(model))
        self.max_model_len = max_model_len
        self.sampling = SamplingParams
        engine_options = {"tokenizer_mode": "hf", "disable_custom_all_reduce": True, "kernel_config": {"enable_flashinfer_autotune": False}} if self.format_version == AGENT_VENUS else {}
        limits = {"image": 10, "video": 0}
        if gpu_memory_utilization is not None:
            engine_options["gpu_memory_utilization"] = gpu_memory_utilization
        if kv_cache_dtype is not None:
            engine_options["kv_cache_dtype"] = kv_cache_dtype
        if not asynchronous:
            self.llm = LLM(
                model=str(model), dtype="bfloat16", tensor_parallel_size=tp,
                trust_remote_code=False, max_model_len=max_model_len, max_num_seqs=1,
                limit_mm_per_prompt=limits, enable_prefix_caching=self.prefix_cache_enabled,
                **engine_options,
            )
        else:
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.sampling_params import RequestOutputKind
            from vllm.usage.usage_lib import UsageContext
            from vllm.v1.engine.async_llm import AsyncLLM

            engine_options.setdefault("gpu_memory_utilization", 0.90)
            self.output_kind = RequestOutputKind.FINAL_ONLY
            # Match the offline LLM prefill budget for long multimodal prompts.
            args = AsyncEngineArgs(
                model=str(model), dtype="bfloat16", tensor_parallel_size=tp,
                trust_remote_code=False, max_model_len=max_model_len, max_num_seqs=max_num_seqs,
                limit_mm_per_prompt=limits, enable_prefix_caching=self.prefix_cache_enabled,
                **engine_options,
            )
            self.llm = AsyncLLM.from_engine_args(args, usage_context=UsageContext.LLM_CLASS)
        self.settings = dict(max_num_seqs=max_num_seqs, kv_cache_dtype=kv_cache_dtype or "auto",
                             gpu_memory_utilization=engine_options.get("gpu_memory_utilization"))

    def prepare(self, request, image, route):
        if route != "native" or request.mode not in ("native_think", "native_no_think"):
            raise ValueError("vllm_native supports native modes only")
        cfg = self.prompt_config
        prompt = native_prompt(self.processor, self.format_version, request, image, config=cfg,
                               max_images=getattr(cfg, "max_images", 3),
                               variant=getattr(cfg, "native_system_prompt_variant", "full"))
        options = sampling_options(request, prompt, self.processor, self.max_model_len,
                                   format_version=self.format_version)
        return prompt, options

    def predict(self, request, image, route):
        start = time.perf_counter()
        prompt, options = self.prepare(request, image, route)
        if options is None:
            return Prediction(finish="length")
        params = self.sampling(**options, spaces_between_special_tokens=False)
        ready = time.perf_counter()
        response = self.llm.generate([prompt], params, use_tqdm=False)[0]
        timing = TimingMs(preprocess=(ready-start)*1000, model_total=(time.perf_counter()-ready)*1000)
        return teacher_prediction(request, response, self.processor, self.format_version, timing)


class VllmNativePolicy(LocalPolicy):
    def __init__(self, model, delta=None, *, teacher_format=None, tp=1, max_model_len=131072,
                 max_num_seqs=1, gpu_memory_utilization=None, kv_cache_dtype=None,
                 prompt_config=None, async_engine=False, **options):
        if delta:
            raise ValueError("vllm_native does not accept a delta")
        backend = VllmNativeBackend(model, teacher_format=teacher_format, tp=tp, max_model_len=max_model_len,
                                    max_num_seqs=max_num_seqs, gpu_memory_utilization=gpu_memory_utilization,
                                    kv_cache_dtype=kv_cache_dtype, prompt_config=prompt_config,
                                    async_engine=async_engine)
        super().__init__(backend=backend, **options)

    def capabilities(self):
        return dict(super().capabilities(), **self.backend.settings)

    def _prepare_native(self, request):
        validate(request)
        if request.context.get("routing_policy") == "learned_gate":
            raise ValueError(f"No learned gate loaded for {request.domain}")
        return self.backend.prepare(request, decode_frame(request.observation), "native")

    async def act_async(self, request):
        """Raw modes only. Never hold the synchronous LocalPolicy lock across generation."""
        start = time.perf_counter()
        backend = self.backend
        prompt, options = await asyncio.to_thread(self._prepare_native, request)
        if options is None:
            # No engine response exists against which to attest an expanded prompt.
            verify_prompt_ids(request, None)
            prediction = Prediction(finish="length")
        else:
            params = backend.sampling(**options, spaces_between_special_tokens=False,
                                      output_kind=backend.output_kind)
            ready = time.perf_counter()
            # Client IDs may repeat across arms, retries and rollouts.
            key = uuid.uuid4().hex
            response = None
            try:
                async for output in backend.llm.generate(prompt, params, key):
                    response = output
            except asyncio.CancelledError:
                # Also covers cancellation while V1 is still adding the request.
                await backend.llm.abort(key)
                raise
            if response is None or not response.finished:
                raise RuntimeError("AsyncLLM ended without a final output")
            timing = TimingMs(preprocess=(ready-start)*1000, model_total=(time.perf_counter()-ready)*1000)
            prediction = teacher_prediction(request, response, backend.processor, backend.format_version, timing)
        route = RouteInfo(("native",), "native", request.mode)
        plan, failure, message = _plan(prediction, request, "native")
        return self._result(request, prediction, route, plan, failure, message, {})

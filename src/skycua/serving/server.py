"""ASGI service. Queueing and admission belong to the event loop."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import multiprocessing
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from types import SimpleNamespace

from python_multipart.exceptions import MultipartParseError
from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.responses import JSONResponse
from starlette.routing import Route

from .async_worker import AsyncDeviceWorker
from .policy import SlowTurn, direct_slow
from .types import ActRequest, ObservationFrame
from .wire import MODES, decode_request

SPLIT_QUEUE = 64
MAX_BODY = 96 << 20  # Ten 1080p RGB frames also fit base64 JSON.
log = logging.getLogger(__name__)


class _Parts(MultiPartParser):
    # Ordinary desktop RGB frames exceed Starlette's 1 MiB disk spool threshold.
    spool_max_size = MAX_BODY


async def _read(request):
    async def bounded():
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_BODY:
                raise ValueError("Request exceeds 96 MiB")
            yield chunk

    mime = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if mime == "application/json":
        body = b"".join([chunk async for chunk in bounded()])
        return decode_request(json.loads(body))
    if mime != "multipart/form-data":
        raise ValueError("Expected application/json or multipart/form-data")
    form = await _Parts(request.headers, bounded(), max_files=10, max_fields=1, max_part_size=MAX_BODY).parse()
    try:
        if len(form.multi_items()) != len(form):
            raise ValueError("Duplicate multipart field")
        parts = {
            name: await value.read() if isinstance(value, UploadFile) else value
            for name, value in form.items()
        }
        return decode_request(json.loads(parts.pop("metadata")), parts)
    finally:
        await form.close()


def parse_gpus(value):
    devices = []
    for group in value.split(","):
        first, separator, last = group.partition("-")
        if not first.isdecimal() or separator and (not last.isdecimal() or int(last) < int(first)):
            raise ValueError("Invalid Device range")
        devices.extend(str(i) for i in range(int(first), int(last or first) + 1))
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("Provide unique Device IDs, e.g. 0-7 or 0,2")
    return devices


def gpu_groups(gpus, tp=1):
    devices = parse_gpus(gpus)
    if tp not in (1, 2) or len(devices) % tp:
        raise ValueError("Expected complete TP=1 or TP=2 replicas")
    return [",".join(devices[i:i+tp]) for i in range(0, len(devices), tp)]


def _boot(device, backend, model, delta, options):
    global _policy
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    if backend == "vllm_native":
        from .vllm_native import VllmNativePolicy as Policy
    elif backend == "vllm_unified":
        from .vllm_unified import VllmUnifiedPolicy as Policy
    else:
        from .policy import LocalPolicy as Policy
    _policy = Policy(model, delta, **options)
    frame = ObservationFrame(256, 256, "rgb", bytes(256 * 256 * 3))
    mode = "skycua_fast" if delta else "native_no_think"
    result = _policy.act(ActRequest("Click the target", "grounding", frame, mode, max_new_tokens=32))
    # A raw model may legitimately refuse or produce invalid text on a blank frame.
    if delta and result.status != "ok":
        raise RuntimeError(f"Warmup failed: {result.failure_kind}")
    info = _policy.capabilities()
    if backend == "vllm_unified" and hasattr(_policy.backend, "accelerators"):
        info["accelerators"] = _policy.backend.accelerators()
    return info


def _worker_act(request, probe=False):
    return _policy.probe(request) if probe else _policy.act(request)


def _shutdown_native():
    # Release V1 before multiprocessing waits for the worker's own children.
    engine = getattr(_policy.backend.llm, "llm_engine", None)
    close = getattr(getattr(engine, "engine_core", None), "shutdown", None)
    if close:
        close()


class DeviceWorker:
    """Spawn a fresh interpreter. No CUDA imports in the router."""

    def __init__(self, device, backend, model, delta, **options):
        self.args = (device, backend, model, delta, options)
        self.pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
        self.ready = False
        self.failed = False

    async def start(self):
        try:
            result = await asyncio.get_running_loop().run_in_executor(self.pool, _boot, *self.args)
            self.metadata = result
            self.ready = True
        except Exception:
            log.exception("Device %s startup failed", self.args[0])
            self.failed = True

    def capabilities(self):
        return getattr(self, "metadata", {"accelerators": getattr(self, "accelerators", {})})

    async def close(self):
        try:
            if self.ready and self.args[1] == "vllm_native":
                await asyncio.get_running_loop().run_in_executor(self.pool, _shutdown_native)
        finally:
            await asyncio.to_thread(self.pool.shutdown, cancel_futures=True)

    def probe(self, request):
        return self.act(request, probe=True)

    def act(self, request, *, probe=False):
        try:
            return self.pool.submit(_worker_act, request, probe).result()
        except BrokenProcessPool:
            self.ready, self.failed = False, True
            raise


class Router:
    def __init__(self, workers, *, affinity=True, max_queue=0, max_inflight=1, split_stage=None):
        if type(max_inflight) is not int or max_inflight < 1:
            raise ValueError("Expected positive replica capacity")
        self.workers = list(workers)
        self.split_stage = split_stage
        self.affinity = affinity
        self.max_queue = max_queue
        self.max_inflight = max_inflight
        self.inflight = [0] * len(self.workers)
        self._fast = deque()
        self._native = deque()
        self._burst = 0

    @property
    def busy(self):
        return {i for i, count in enumerate(self.inflight) if count == self.max_inflight}

    @property
    def waiters(self):
        return len(self._fast) + len(self._native)

    def _release(self, index):
        # Transfer the lease before waking a waiter. A new arrival cannot
        # overtake a reserved worker. FIFO within each class, at most three
        # fast admissions while a native request waits.
        while self.waiters:
            fast = self._fast and (not self._native or self._burst < 3)
            waiter = (self._fast if fast else self._native).popleft()
            if waiter.cancelled():
                continue
            self._burst = self._burst + 1 if fast and self._native else 0
            waiter.set_result(index)
            return
        self._burst = 0
        self.inflight[index] -= 1

    @property
    def ready(self):
        return bool(self.workers) and all(getattr(w, "ready", True) for w in self.workers)

    async def run(self, request):
        start = time.perf_counter()
        n = len(self.workers)
        first = 0
        if self.affinity and request.episode_id:
            first = int.from_bytes(hashlib.sha256(request.episode_id.encode()).digest()[:8], "big") % n
        # Break load ties in circular order, preserving the single-slot spill order.
        if self.affinity and request.episode_id and self.inflight[first] < self.max_inflight:
            index = first
        else:
            index = min(((first + i) % n for i in range(n)), key=self.inflight.__getitem__)
        if self.inflight[index] < self.max_inflight:
            self.inflight[index] += 1
        else:
            if self.waiters >= self.max_queue:
                return JSONResponse({"error": "overloaded"}, 429)
            line = self._native if request.mode.startswith("native") else self._fast
            ticket = asyncio.get_running_loop().create_future()
            line.append(ticket)
            try:
                index = await ticket
            except asyncio.CancelledError:
                if not ticket.cancelled():
                    self._release(ticket.result())
                elif ticket in line:
                    line.remove(ticket)
                raise
        queue = (time.perf_counter() - start) * 1000
        worker = self.workers[index]
        if self.split_stage == "slow" or (self.max_inflight > 1 and hasattr(worker, "act_async")):
            try:
                result = await worker.act_async(request)
            finally:
                self._release(index)
        else:
            # Thread work cannot be aborted. Hold the lease until it actually finishes.
            step = worker.probe if self.split_stage == "fast" else worker.act
            future = asyncio.create_task(asyncio.to_thread(step, request))
            future.add_done_callback(lambda done: self._release(index))
            result = await asyncio.shield(future)

        def charge_queue(output):
            timing = output.timing_ms
            total = queue + (timing.queue or 0) if self.split_stage else queue
            return replace(output, timing_ms=replace(timing, queue=total))

        if isinstance(result, SlowTurn):
            return replace(result, fast=charge_queue(result.fast)) if result.fast else result
        return charge_queue(result)


class SplitRouter:
    """Each admission covers one model call. No lease crosses a pool boundary."""

    def __init__(self, workers, slow_workers, *, max_num_seqs, max_queue=SPLIT_QUEUE, affinity=True, max_escalations=None):
        self.fast = Router(workers, affinity=affinity, max_queue=max_queue, split_stage="fast")
        self.slow = Router(slow_workers, affinity=affinity, max_queue=max_queue, max_inflight=max_num_seqs,
                           split_stage="slow")
        self.workers = self.fast.workers + self.slow.workers
        self.max_escalations = max_escalations

    @property
    def ready(self):
        return self.fast.ready and self.slow.ready

    async def run(self, request):
        turn = direct_slow(request, self.max_escalations)
        if turn is None:
            turn = await self.fast.run(request)
            if not isinstance(turn, SlowTurn):
                return turn

        # The raw worker validates native-only requests. The gate and episode
        # budget have already been checked, so forward only generation inputs.
        prepared = turn.request(request)
        context = dict(prepared.context)
        context.pop("routing_policy", None)
        native = replace(prepared, mode="native_no_think" if prepared.mode == "native_no_think" else "native_think",
                         context=context, routing=replace(prepared.routing, max_slow_steps_per_ep=0))
        slow = await self.slow.run(native)
        if isinstance(slow, JSONResponse):
            return slow
        retry = turn.retry(native, slow)
        retried = await self.slow.run(retry) if retry else None
        if isinstance(retried, JSONResponse):
            return retried
        result = turn.finish(request, slow, retry, retried)
        if request.mode == "skycua_dual" and request.domain == "desktop" and request.context.get("slow_plan_handoff"):
            meta = dict(result.metadata,
                        slow_prompt=("handoff" if context.get("slow_plan_handoff") else
                                     "verify_finish" if turn.reason == "verify_finish" else "native"),
                        takeover_step=context.get("takeover_step", 0),
                        takeover_history_count=context.get("takeover_history_count", 0))
            result = replace(result, metadata=meta)
        return result


def _replica_metadata(workers):
    reports = [w.capabilities() for w in workers if hasattr(type(w), "capabilities")]
    if not reports:
        return {}
    accelerators = [r.get("accelerators") for r in reports]
    common = [{k: v for k, v in r.items() if k != "accelerators"} for r in reports]
    if any(r != common[0] for r in common):
        raise ValueError("Replica teacher or gate capabilities differ")
    metadata = common[0]
    if any(accelerators):
        metadata["accelerators"] = (accelerators[0] if all(a == accelerators[0] for a in accelerators)
                                    else accelerators)
    return metadata


def _slow_options(info):
    # Pass only prompt settings to the base model. Never load a delta or gate there.
    cfg = SimpleNamespace(**info["visual_profile"], native_system_prompt_variant=info["native_system_prompt_variant"],
                          **{key: info[key] for key in ("fast_keep_last_think", "fast_think_max_tokens",
                                                       "slow_plan_handoff") if key in info})
    return dict(teacher_format=info["format_version"], prompt_config=cfg)


async def _run_connected(router, body, request):
    # Body is fully consumed. A client read timeout surfaces as http.disconnect.
    async def disconnected():
        while (await request.receive())["type"] != "http.disconnect":
            pass

    work = asyncio.create_task(router.run(body))
    watch = asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait((work, watch), return_when=asyncio.FIRST_COMPLETED)
        return work.result() if work in done else JSONResponse({"error": "disconnected"}, 499)
    finally:
        for task in (work, watch):
            if not task.done():
                task.cancel()
        await asyncio.gather(work, watch, return_exceptions=True)


def create_app(workers=(), *, model=None, delta=None, backend="hf", max_queue=None, affinity=True,
               tp=1, max_model_len=None, identity=None, max_num_seqs=1, slow_workers=(),
               fast_gpus=None, slow_gpus=None, fast_backend="vllm_unified", slow_tp=1, max_escalations=None):
    split = backend == "vllm_split"
    if max_queue is None:
        max_queue = SPLIT_QUEUE if split else 0
    if split:
        router = SplitRouter(workers, slow_workers, max_num_seqs=max_num_seqs, max_queue=max_queue,
                             affinity=affinity, max_escalations=max_escalations)
    else:
        router = Router(workers, affinity=affinity, max_queue=max_queue, max_inflight=max_num_seqs)
    if identity is None and model and os.path.isfile(os.path.join(model, "config.json")):
        from .identity import model_identity
        identity = model_identity(model, delta)
    model = os.path.basename(os.path.normpath(model)) if model else None
    delta = os.path.basename(os.path.normpath(delta)) if delta else None
    raw = backend == "vllm_native" or (backend == "hf" and model is not None and not delta)
    modes = ("native_think", "native_no_think") if raw else MODES
    gpu_workers = [w for w in router.workers if isinstance(w, (DeviceWorker, AsyncDeviceWorker))]

    async def startup():
        if not split:
            await asyncio.gather(*(w.start() for w in gpu_workers))
            return
        await asyncio.gather(*(w.start() for w in router.fast.workers if isinstance(w, DeviceWorker)))
        slow = [w for w in router.slow.workers if isinstance(w, AsyncDeviceWorker)]
        if not router.fast.ready or not slow:
            return
        try:
            options = _slow_options(_replica_metadata(router.fast.workers))
        except (KeyError, ValueError, TypeError):
            log.exception("Cannot establish split prompt configuration")
            for worker in slow:
                worker.failed = True
            return
        await asyncio.gather(*(w.start(**options) for w in slow))

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(startup())
        try:
            yield
        finally:
            await task
            await asyncio.gather(*(worker.close() for worker in gpu_workers))

    async def ready(request):
        failed = any(w.failed for w in gpu_workers)
        status = "ok" if router.ready else "failed" if failed else "pending"
        return JSONResponse(dict(ready=router.ready, status=status, backend=backend,
                                 supported_modes=modes, protocol_version=1, **(identity or {})),
                            200 if router.ready or request.url.path == "/healthz" else 503)

    async def act(request):
        start = time.perf_counter()
        if not router.ready:
            return JSONResponse({"error": "not ready"}, 503)
        try:
            body = await _read(request)
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            IndexError,
            OverflowError,
            RecursionError,
            MultiPartException,
            MultipartParseError,
        ):
            return JSONResponse({"error": "invalid v1 request or image parts"}, 422)
        if body.mode not in modes:
            return JSONResponse({"error": "Raw base models require a native mode"}, 400)
        try:
            if split or max_num_seqs > 1:
                result = await _run_connected(router, body, request)
            else:
                result = await router.run(body)
        except BrokenProcessPool:
            return JSONResponse({"error": "worker unavailable"}, 503)
        except ValueError as exc:
            return JSONResponse({"error": "Invalid request"}, 422)
        if isinstance(result, JSONResponse):
            return result
        # asdict preserves valid zero-valued arguments, including option index 0.
        data = asdict(result)
        if not body.return_token_ids or data.get("generated_ids") is None:
            data.pop("generated_ids", None)
        data["timing_ms"]["server_total"] = (time.perf_counter() - start) * 1000
        return JSONResponse(data)

    app = Starlette(
        lifespan=lifespan,
        routes=[
            Route("/healthz", ready),
            Route("/readyz", ready),
            Route("/v1/cua/info", ready),
            Route("/v1/cua/act", act, methods=["POST"]),
        ],
    )
    if split:
        app.router.routes.extend([Route("/capabilities", ready), Route("/act", act, methods=["POST"])])
    app.state.router = router
    app.router.redirect_slashes = False
    return app


def split_groups(delta, fast_gpus, slow_gpus, fast_backend, tp, slow_tp):
    if not delta or not fast_gpus or not slow_gpus:
        raise ValueError("vllm_split requires --delta, --fast-gpus and --slow-gpus")
    if fast_backend not in ("hf", "vllm_unified"):
        raise ValueError("Expected --fast-backend hf or vllm_unified")
    if tp != 1:
        raise ValueError("Fast replicas require --tp 1. Use --slow-tp for slow replicas")
    fast = gpu_groups(fast_gpus)
    slow = gpu_groups(slow_gpus, slow_tp)
    if set(fast).intersection(parse_gpus(slow_gpus)):
        raise ValueError("--fast-gpus and --slow-gpus must be disjoint")
    return fast, slow


def serve(
    model,
    delta=None,
    gpus="0",
    host="127.0.0.1",
    port=8000,
    backend="hf",
    uds=None,
    max_queue=None,
    affinity=True,
    entropy_threshold=0.8,
    max_escalations=None,
    tp=1,
    max_model_len=None,
    max_graphs=None,
    fp8_moe=None,
    teacher_format=None,
    think_gate=None,
    think_gate_threshold=None,
    gate_feature_schema=None,
    gate_eval_mode="calibrated_deterministic_gate",
    max_num_seqs=None,
    gpu_memory_utilization=None,
    kv_cache_dtype=None,
    fast_gpus=None,
    slow_gpus=None,
    fast_backend="vllm_unified",
    slow_tp=1,
):
    import uvicorn

    split = backend == "vllm_split"
    if split:
        fast, slow = split_groups(delta, fast_gpus, slow_gpus, fast_backend, tp, slow_tp)
    elif fast_gpus is not None or slow_gpus is not None or slow_tp != 1 or fast_backend != "vllm_unified":
        raise ValueError("Split Device options require --backend vllm_split")
    if max_num_seqs is None:
        max_num_seqs = 16 if split else 1
    primary = fast_backend if split else backend

    if type(max_num_seqs) is not int or max_num_seqs < 1:
        raise ValueError("--max-num-seqs must be a positive integer")
    if gpu_memory_utilization is not None and (
        type(gpu_memory_utilization) not in (int, float) or not 0 < gpu_memory_utilization <= 1
    ):
        raise ValueError("--device-memory-utilization must be in (0, 1]")
    if kv_cache_dtype not in (None, "auto", "fp8", "bfloat16"):
        raise ValueError("Invalid --kv-cache-dtype")
    if backend not in ("vllm_native", "vllm_split") and (
        max_num_seqs != 1 or gpu_memory_utilization is not None or kv_cache_dtype is not None
    ):
        raise ValueError("Sequence and KV cache options require vllm_native or vllm_split")
    if teacher_format is not None:
        if delta:
            raise ValueError("Unified models derive the teacher format from their signed checkpoint")
        from .identity import native_format
        native_format(model, teacher_format=teacher_format)
    if think_gate is not None and not delta:
        raise ValueError("--think-gate requires --delta")
    if think_gate_threshold is not None and (not think_gate or not 0 <= think_gate_threshold <= 1):
        raise ValueError("--think-gate-threshold requires a gate and a value in [0,1]")
    if primary != "vllm_unified" and (fp8_moe is not None or max_graphs is not None):
        raise ValueError("Fast graph and expert options require vllm_unified")

    if backend == "vllm_unified" and not delta:
        raise ValueError("vllm_unified requires --delta")
    if max_model_len is None:
        max_model_len = 131072
    if max_model_len < 1:
        raise ValueError("Expected a positive context length")
    if backend == "vllm_native" and (delta or max_model_len < 1):
        raise ValueError("vllm_native requires a raw base and a positive context length")
    if backend != "vllm_native" and tp != 1:
        raise ValueError("TP > 1 requires vllm_native")
    if backend in ("vllm_unified", "vllm_native", "vllm_split"):
        from importlib.util import find_spec

        if find_spec("vllm") is None:
            raise ImportError("Install a compatible vLLM build or select --backend hf")
    if (
        max_queue is not None and max_queue < 0
        or not 0 <= entropy_threshold <= 1
        or max_escalations is not None
        and max_escalations < 0
    ):
        raise ValueError("Invalid queue size, uncertainty threshold or escalation budget")
    from .identity import model_identity

    options = dict(max_model_len=max_model_len)
    if backend == "vllm_native":
        options.update(tp=tp, max_num_seqs=max_num_seqs, gpu_memory_utilization=gpu_memory_utilization,
                       kv_cache_dtype=kv_cache_dtype)
    if teacher_format is not None:
        options["teacher_format"] = teacher_format
    if think_gate is not None:
        options.update(think_gate=think_gate, think_gate_threshold=think_gate_threshold,
                       gate_feature_schema=gate_feature_schema, gate_eval_mode=gate_eval_mode)
    if primary == "vllm_unified":
        if max_graphs is not None:
            options["max_graphs"] = max_graphs
        if fp8_moe is not None:
            options["fp8_moe"] = fp8_moe
    options.update(entropy_threshold=entropy_threshold, max_escalations=max_escalations)
    workers = [
        AsyncDeviceWorker(device, model, **options) if backend == "vllm_native" and max_num_seqs > 1 else
        DeviceWorker(device, primary, model, delta, **options)
        for device in (fast if split else gpu_groups(gpus, tp))
    ]
    split_options = {}
    if split:
        slow_workers = [
            AsyncDeviceWorker(device, model, tp=slow_tp, max_model_len=max_model_len, max_num_seqs=max_num_seqs,
                           gpu_memory_utilization=gpu_memory_utilization, kv_cache_dtype=kv_cache_dtype,
                           async_engine=True)
            for device in slow
        ]
        split_options = dict(slow_workers=slow_workers, fast_gpus=fast, slow_gpus=parse_gpus(slow_gpus),
                             fast_backend=fast_backend, slow_tp=slow_tp, max_escalations=max_escalations)
    app = create_app(
        workers, model=os.path.basename(os.path.normpath(model)),
        delta=os.path.basename(os.path.normpath(delta)) if delta else None,
        backend=backend, affinity=affinity, max_queue=max_queue, max_num_seqs=max_num_seqs,
        tp=tp, max_model_len=options.get("max_model_len"), identity=model_identity(model, delta),
        **split_options,
    )
    uvicorn.run(app, host=host, port=port, uds=uds, timeout_keep_alive=60, access_log=False)

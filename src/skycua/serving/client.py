"""Synchronous reusable HTTP policy and client-owned evaluation timing."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass

import httpx

from .types import ActRequest, ActResult, ObservationFrame, Policy, act_result_from_dict
from .wire import decode_frame, encode_request


def pixel_sha256(frame: ObservationFrame) -> str:
    """Hash decoded RGB bytes, excluding row padding and encoder metadata."""
    return hashlib.sha256(decode_frame(frame).tobytes()).hexdigest()


def inject_delay_ms(milliseconds: float) -> float:
    if not math.isfinite(milliseconds) or milliseconds < 0:
        raise ValueError("Expected a nonnegative finite delay")
    start = time.perf_counter()
    if milliseconds:
        time.sleep(milliseconds / 1000)
    return (time.perf_counter() - start) * 1000


@dataclass(frozen=True)
class ClientTiming:
    policy_ms: float
    injected_ms: float
    observation_to_action_ms: float


def timed_act(policy: Policy, request: ActRequest, delay_ms=0, *, observed_at=None):
    """Use perf_counter for observed_at. Execute the plan after this call returns."""
    start = time.perf_counter()
    result = policy.act(request)
    elapsed = (time.perf_counter() - start) * 1000
    injected = inject_delay_ms(delay_ms)
    origin = start if observed_at is None else observed_at
    return result, ClientTiming(elapsed, injected, (time.perf_counter() - origin) * 1000)


class HttpPolicy:
    """One HTTP/1.1 connection pool per client. The multipart metadata field is 'metadata'."""

    def __init__(self, endpoint="http://127.0.0.1:8000", *, transport="multipart", uds=None, timeout=300,
                 max_keepalive_connections=64, max_connections=128):
        if transport not in ("multipart", "json"):
            raise ValueError("transport must be multipart or json")
        if not 0 <= max_keepalive_connections <= max_connections or max_connections < 1:
            raise ValueError("Invalid HTTP connection limits")
        self.transport = transport
        self._client = httpx.Client(
            base_url=endpoint.rstrip("/"),
            timeout=timeout,
            trust_env=False,
            transport=httpx.HTTPTransport(
                uds=uds, http1=True, http2=False, limits=httpx.Limits(
                    keepalive_expiry=60, max_keepalive_connections=max_keepalive_connections,
                    max_connections=max_connections)
            ),
        )

    def ready(self):
        return self._client.get("/readyz").raise_for_status().json()

    def act(self, request: ActRequest) -> ActResult:
        body, files = encode_request(request, self.transport == "multipart")
        if files:
            files["metadata"] = (
                None,
                json.dumps(body, ensure_ascii=False, allow_nan=False),
                "application/json",
            )
            response = self._client.post("/v1/cua/act", files=files)
        else:
            response = self._client.post("/v1/cua/act", json=body)
        result = act_result_from_dict(response.raise_for_status().json())
        if result.version != request.version or result.request_id != request.request_id:
            raise ValueError("Unexpected response version or request ID")
        return result

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

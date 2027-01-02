from io import BytesIO
import json
from types import SimpleNamespace
import sys

from PIL import Image
import pytest

from skycua.serving import launch, server
from skycua.serving.types import ActResult, ActionPlan, AtomicAction, RouteInfo
from examples.predict import Session
from tools import evaluate


@pytest.mark.parametrize("split,available", [(False, True), (True, True), (False, False), (True, False)])
@pytest.mark.parametrize("host", [None, "0.0.0.0"])
def test_launcher(tmp_path, monkeypatch, split, available, host):
    monkeypatch.setattr(launch, "find_spec", lambda name: object() if available else None)
    (tmp_path / "config.json").write_text('{"model_type": "qwen3_5"}')
    (tmp_path / "delta.safetensors").touch()
    options = {}
    monkeypatch.setattr(server, "serve", lambda *a, **kw: options.update(kw))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    argv = ["skycua-serve", "--base", str(tmp_path), "--delta", str(tmp_path)]
    if host is not None:
        argv.extend(["--host", host])
    monkeypatch.setattr(sys, "argv", argv + (["--fast", "1", "--slow", "0"] if split else []))
    if split and not available:
        with pytest.raises(SystemExit):
            launch.main()
        return
    launch.main()
    assert options["host"] == (host or "127.0.0.1")
    if not available:
        assert options["backend"] == "hf" and "max_graphs" not in options
    elif split:
        assert options["backend"] == "vllm_split"
        assert (options["fast_gpus"], options["slow_gpus"]) == ("5", "3")
    else:
        assert options["backend"] == "vllm_unified" and options["gpus"] == "3"


def test_worker_overlap():
    with pytest.raises(ValueError, match="disjoint"):
        server.split_groups("delta", "0-2", "2,3", "vllm_unified", 1, 1)


def test_session():
    requests = []
    png = BytesIO()
    Image.new("RGB", (20, 10)).save(png, "PNG")

    def act(req):
        requests.append(req)
        plan = ActionPlan((AtomicAction("click", point=(.1, .2)),), raw_text="Open the menu")
        return ActResult("ok", plan, RouteInfo(accepted="native" if req.step == 0 else "fast"))

    session = Session(SimpleNamespace(act=act), "Open a file")
    for i in range(11):
        session.predict(png.getvalue(), stall=i == 0)
        assert len(session.history) == i
        session.record_execution()
    assert requests[0].routing.stall_detected
    assert requests[1].history[0].native_response == "Open the menu"
    assert requests[2].history[1].native_response is None
    assert len(requests[-1].history_frames) == 9
    with pytest.raises(RuntimeError):
        session.record_execution()


def test_grounding(tmp_path, monkeypatch):
    folder = tmp_path / "screenspotv2_image"
    folder.mkdir()
    Image.new("RGB", (100, 100)).save(folder / "a.png")
    row = dict(img_filename="a.png", bbox=[40, 20, 15, 10], instruction="Open")
    for split in ("desktop", "mobile", "web"):
        (tmp_path / f"screenspot_{split}_v2.json").write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="distinct"):
        evaluate.dataset("screenspot_v2", tmp_path)
    monkeypatch.setitem(evaluate.EXPECTED, "screenspot_v2", 3)
    sample = evaluate.dataset("screenspot_v2", tmp_path)[0]
    result = ActResult("ok", ActionPlan((AtomicAction("click", point=(.5, .25)),)), RouteInfo())
    assert evaluate.predict(SimpleNamespace(act=lambda req: result), sample)["correct"]
    refusal = ActResult("ok", ActionPlan(terminal="grounding_refusal"), RouteInfo())
    assert not evaluate.predict(SimpleNamespace(act=lambda req: refusal), sample)["correct"]


def test_public_inference_modes():
    from dataclasses import replace
    from examples.decide import request
    from skycua.serving.wire import MODES, decode_request, encode_request, validate

    frame = BytesIO()
    Image.new("RGB", (32, 32)).save(frame, "PNG")
    original = request("Open a file", frame.getvalue())
    assert original.mode == "skycua_dual"
    assert set(MODES) == {"skycua_fast", "skycua_dual", "native_think", "native_no_think"}
    for mode in MODES:
        body, _ = encode_request(replace(original, mode=mode), multipart=False)
        decoded = decode_request(body)
        validate(decoded)
        assert decoded.mode == mode


def test_prefix_cache_override(monkeypatch):
    from skycua.serving.prefix_cache import prefix_cache_enabled

    monkeypatch.setenv("SKYCUA_PREFIX_CACHE", "0")
    assert not prefix_cache_enabled(verified=True)
    monkeypatch.setenv("SKYCUA_PREFIX_CACHE", "1")
    assert prefix_cache_enabled(verified=False)


def test_bind_adapters_bf16_opt_in(monkeypatch):
    import torch
    from peft import LoraConfig, get_peft_model
    from skycua.serving.vllm_unified.vllm_overlay.qwen35_projection import bind_adapters

    class TinyBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)

        def forward(self, x):
            return self.proj(x)

    # Default keeps FP32 LoRA weights intact.
    monkeypatch.delenv("SKYCUA_BF16_LORA", raising=False)
    m_fp32 = get_peft_model(TinyBlock(), LoraConfig(r=4, lora_alpha=8, target_modules=["proj"]))
    bind_adapters(m_fp32)
    layer = m_fp32.base_model.model.proj
    assert layer.lora_A["default"].weight.dtype == torch.float32
    assert not hasattr(layer, "_lora_a_bf16")

    # Opt-in SKYCUA_BF16_LORA=1 converts adapters to BF16 and avoids double-scaling on fallback.
    monkeypatch.setenv("SKYCUA_BF16_LORA", "1")
    m_bf16 = get_peft_model(TinyBlock(), LoraConfig(r=4, lora_alpha=8, target_modules=["proj"]))
    torch.nn.init.normal_(m_bf16.base_model.model.proj.lora_B["default"].weight, std=0.02)
    x = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    ref = m_bf16(x)
    bind_adapters(m_bf16)
    layer_b = m_bf16.base_model.model.proj
    assert layer_b.lora_A["default"].weight.dtype == torch.bfloat16
    assert hasattr(layer_b, "_lora_a_bf16")
    assert layer_b.scaling["default"] == 1.0
    out_fallback = m_bf16(x)  # CPU path exercises original_forward fallback
    assert torch.allclose(out_fallback, ref, atol=2e-2, rtol=2e-2)


def test_fast_ops_binding_and_gpu_parity(monkeypatch):
    import torch
    from peft import LoraConfig, get_peft_model
    from skycua.serving.vllm_unified.vllm_overlay.qwen35_fast_ops import (
        bind_fast_ops,
        fused_silu_and_mul,
    )
    from skycua.serving.vllm_unified.vllm_overlay.qwen35_projection import bind_adapters

    class Qwen3_5RMSNorm(torch.nn.Module):
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.eps = eps
            self.weight = torch.nn.Parameter(torch.randn(dim, dtype=torch.bfloat16) * 0.1)

        def forward(self, x):
            x_f = x.float()
            out = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
            return (out * (1.0 + self.weight.float())).to(x.dtype)

    class Qwen3_5RMSNormGated(torch.nn.Module):
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
            self.variance_epsilon = eps
            self.activation = "silu"

        def forward(self, hidden_states, gate):
            h = hidden_states.float()
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
            h = (h * self.weight.float()).to(hidden_states.dtype)
            return (h.float() * torch.nn.functional.silu(gate.float())).to(hidden_states.dtype)

    class TinyMLP(torch.nn.Module):
        def __init__(self, k, d, device):
            super().__init__()
            merged = torch.randn(2 * d, k, dtype=torch.bfloat16, device=device) * 0.05
            self.gate_proj = torch.nn.Linear(k, d, bias=False, dtype=torch.bfloat16, device=device)
            self.up_proj = torch.nn.Linear(k, d, bias=False, dtype=torch.bfloat16, device=device)
            self.gate_proj.weight = torch.nn.Parameter(merged[:d])
            self.up_proj.weight = torch.nn.Parameter(merged[d:])
            self.down_proj = torch.nn.Linear(d, k, bias=False, dtype=torch.bfloat16, device=device)

        def forward(self, x):
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class TinyLM(torch.nn.Module):
        def __init__(self, k=64, d=128, device="cpu"):
            super().__init__()
            layer = torch.nn.Module()
            layer.norm = Qwen3_5RMSNorm(k).to(device)
            layer.gated = Qwen3_5RMSNormGated(k).to(device)
            layer.mlp = TinyMLP(k, d, device)
            self.layers = torch.nn.ModuleList([layer])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    for bf16_lora in ("0", "1"):
        monkeypatch.setenv("SKYCUA_BF16_LORA", bf16_lora)
        monkeypatch.setenv("SKYCUA_FAST_OPS", "1")
        lm = TinyLM(device=device)
        lm = get_peft_model(
            lm, LoraConfig(r=4, lora_alpha=8, target_modules=["gate_proj", "up_proj", "down_proj"])
        ).base_model.model.eval()
        for m in lm.modules():
            if hasattr(m, "lora_B") and "default" in m.lora_B:
                torch.nn.init.normal_(m.lora_B["default"].weight, std=0.05)

        x = torch.randn(2, 17, 64, dtype=torch.bfloat16, device=device)
        g = torch.randn(2, 17, 64, dtype=torch.bfloat16, device=device)
        with torch.inference_mode():
            ref_norm = lm.layers[0].norm(x)
            ref_gated = lm.layers[0].gated(x.clone(), g)
            ref_mlp = lm.layers[0].mlp(x)

        bind_adapters(lm.layers)
        counts = bind_fast_ops(lm)
        assert counts["fused_mlp"] == 1
        if device.type == "cuda":
            assert counts["rms_norm"] == 1
            assert counts["rms_norm_gated"] == 1

        with torch.inference_mode():
            got_norm = lm.layers[0].norm(x)
            got_gated = lm.layers[0].gated(x.clone(), g)
            got_mlp = lm.layers[0].mlp(x)

        assert torch.allclose(got_norm, ref_norm, atol=5e-2, rtol=2e-2)
        assert torch.allclose(got_gated, ref_gated, atol=5e-2, rtol=2e-2)
        assert torch.allclose(got_mlp, ref_mlp, atol=2e-2, rtol=2e-2)

    if device.type == "cuda":
        full = torch.randn(37, 256, dtype=torch.bfloat16, device=device)
        ref = torch.nn.functional.silu(full[:, :128]) * full[:, 128:]
        got = fused_silu_and_mul(full)
        assert torch.allclose(got, ref, atol=2e-2, rtol=2e-2)

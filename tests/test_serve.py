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


def test_quantized_shared_projection_and_peft_lora():
    import torch
    from peft import LoraConfig, get_peft_model
    from skycua.serving.vllm_unified.vllm_overlay.qwen35_adapters import (
        _SharedProjRunner,
        _VllmQuantLinear,
    )

    class FakeQuantMethod:
        def __init__(self):
            self.calls = 0

        def apply(self, mod, x):
            self.calls += 1
            return x @ mod.w.T

    class FakeVllmLinear:
        def __init__(self, k, n):
            self.w = torch.randn(n, k, dtype=torch.bfloat16)
            self.quant_method = FakeQuantMethod()

    vllm_qkv = FakeVllmLinear(64, 96)
    runner = _SharedProjRunner(vllm_qkv, 96, 3)
    q = _VllmQuantLinear(runner, 0, 32, 64, 32, torch.device("cpu"), torch.bfloat16)
    k = _VllmQuantLinear(runner, 32, 64, 64, 32, torch.device("cpu"), torch.bfloat16)
    v = _VllmQuantLinear(runner, 64, 96, 64, 32, torch.device("cpu"), torch.bfloat16)

    x = torch.randn(1, 5, 64, dtype=torch.bfloat16)
    oq, ok, ov = q(x), k(x), v(x)
    assert vllm_qkv.quant_method.calls == 1
    assert torch.allclose(torch.cat([oq, ok, ov], dim=-1), x @ vllm_qkv.w.T)
    assert oq.is_contiguous() and ok.is_contiguous() and ov.is_contiguous()
    assert runner._out is None

    # Verify PEFT LoRA wraps _VllmQuantLinear as nn.Linear with zero-byte dummy weight.
    class TinyAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = q
            self.k_proj = k
            self.v_proj = v

    wrapped = get_peft_model(TinyAttn(), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "k_proj", "v_proj"]))
    out = wrapped.base_model.model.q_proj(x)
    assert out.shape == (1, 5, 32)


def test_quantized_backbone_checkpoint_verification(tmp_path, monkeypatch):
    from skycua import native_checkpoint as nc

    base = tmp_path / "base"
    delta = tmp_path / "delta"
    base.mkdir()
    delta.mkdir()
    layer_types = ["linear_attention", "full_attention"]
    orig_cfg = {
        "model_type": "qwen3_5",
        "text_config": {"hidden_size": 64, "num_hidden_layers": 2, "layer_types": layer_types},
    }
    (base / "config.json").write_text(json.dumps(orig_cfg))
    (base / "preprocessor_config.json").write_text("{}")
    (base / "chat_template.jinja").write_text("{{ messages }}")
    (base / "tokenizer.json").write_text("{}")
    (base / "tokenizer_config.json").write_text("{}")
    (delta / "model.safetensors").write_bytes(b"policy-weights")
    meta = {
        "version": 3,
        "model": {
            "backbone_type": "qwen3_5",
            "hidden_size": 64,
            "layer_types": layer_types,
            "format_version": "qwen38_tool_v1",
            "fast_system_prompt_variant": "compact",
            "native_system_prompt_variant": "full",
            "action_version": 4,
            "num_latent_slots": 8,
            "prefix_bidir": True,
            "slow_plan_handoff": True,
            "max_images": 10,
            "far_history_max_pixels": 131072,
            "recent_history_frames": 1,
        },
    }
    sigs = nc.signatures(base, delta, meta)
    meta["format_signature"] = {k: v.to_dict() for k, v in sigs.items()}
    (delta / "config.json").write_text(json.dumps(meta))

    # Add quantization_config to base config.json: strict default must reject.
    quant_cfg = dict(orig_cfg, quantization_config={"quant_method": "compressed-tensors"})
    (base / "config.json").write_text(json.dumps(quant_cfg))
    monkeypatch.delenv("SKYCUA_ALLOW_QUANTIZED_BACKBONE", raising=False)
    with pytest.raises(ValueError):
        nc.verify_checkpoint(base, delta, format_version="qwen38_tool_v1")

    # Explicit opt-in accepts matching architecture while still verifying policy & tokenizer.
    monkeypatch.setenv("SKYCUA_ALLOW_QUANTIZED_BACKBONE", "1")
    nc.verify_checkpoint(base, delta, format_version="qwen38_tool_v1")

    # Tampering with policy weights must still fail even with opt-in enabled.
    (delta / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        nc.verify_checkpoint(base, delta, format_version="qwen38_tool_v1")

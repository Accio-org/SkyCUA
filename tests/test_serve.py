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


def test_launcher_accepts_policy_model_safetensors_and_max_graphs(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "find_spec", lambda name: object())
    (tmp_path / "config.json").write_text('{"model_type": "qwen3_5"}')
    (tmp_path / "model.safetensors").touch()
    options = {}
    monkeypatch.setattr(server, "serve", lambda *a, **kw: options.update(kw))
    monkeypatch.setattr(sys, "argv", [
        "skycua-serve", "--base", str(tmp_path), "--delta", str(tmp_path), "--max-graphs", "12",
    ])
    launch.main()
    assert options["backend"] == "vllm_unified"
    assert options["max_graphs"] == 12


def test_graph_options_rocm_disables_encoder_graph(monkeypatch):
    from skycua.serving.vllm_unified import engine

    monkeypatch.delenv("SKYCUA_ENCODER_GRAPH", raising=False)
    monkeypatch.setattr(engine, "_is_rocm", lambda: True)
    rocm_opts = engine.graph_options()
    assert rocm_opts["cudagraph_mm_encoder"] is False
    assert "encoder_cudagraph_token_budgets" not in rocm_opts

    monkeypatch.setattr(engine, "_is_rocm", lambda: False)
    cuda_opts = engine.graph_options()
    assert cuda_opts["cudagraph_mm_encoder"] is True
    assert cuda_opts["encoder_cudagraph_token_budgets"] == [2040]

    monkeypatch.setenv("SKYCUA_ENCODER_GRAPH", "1")
    monkeypatch.setattr(engine, "_is_rocm", lambda: True)
    assert engine.graph_options()["cudagraph_mm_encoder"] is True


def test_gdn_falls_back_to_vllm_bundled_fla(monkeypatch):
    import builtins
    import types
    import torch
    from skycua.serving.vllm_unified.vllm_overlay import qwen35_gdn

    called = {}

    def fake_chunk(q, k, v, *, g, beta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True):
        called["chunk"] = True
        return v, initial_state

    def fake_recurrent(q, k, v, *, g, beta, initial_state=None, inplace_final_state=True, use_qk_l2norm_in_kernel=True):
        called["recurrent"] = inplace_final_state
        if initial_state is not None:
            initial_state.add_(1.0)
        return v, initial_state

    fake_ops = types.ModuleType("vllm.third_party.flash_linear_attention.ops")
    fake_ops.chunk_gated_delta_rule = fake_chunk
    fake_ops.fused_recurrent_gated_delta_rule = fake_recurrent
    monkeypatch.setitem(sys.modules, "vllm.third_party.flash_linear_attention.ops", fake_ops)

    real_import = builtins.__import__

    def block_fla(name, *a, **kw):
        if name == "fla" or name.startswith("fla."):
            raise ImportError("no standalone fla")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", block_fla)
    chunk_fn, rec_fn = qwen35_gdn.delta_rules(torch.device("cuda"))
    assert getattr(chunk_fn, "_skycua_fused_gdn", False)
    state = torch.zeros(1)
    _, out_state = rec_fn(None, None, None, g=None, beta=None, initial_state=state, output_final_state=True)
    assert called["recurrent"] is True
    assert state.item() == 0.0 and out_state.item() == 1.0

import importlib.util
import sys
import types

import pytest

from skycua.serving import identity, launch, server


def test_split_groups_error_messages_match_cli_options():
    with pytest.raises(ValueError, match=r"--fast and --slow must be disjoint") as exc_info:
        server.split_groups("delta", "0", "0", "vllm_unified", 1, 1)
    assert "--fast-gpus" not in str(exc_info.value)
    assert "--slow-gpus" not in str(exc_info.value)

    with pytest.raises(ValueError, match=r"--delta, --fast and --slow") as exc_info:
        server.split_groups(None, "0", "1", "vllm_unified", 1, 1)
    assert "--fast-gpus" not in str(exc_info.value)
    assert "--slow-gpus" not in str(exc_info.value)


def test_serve_missing_vllm_recommends_transformers_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "uvicorn", types.ModuleType("uvicorn"))
    monkeypatch.setattr(identity, "native_format", lambda base, **kw: "qwen38_tool_v1")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "vllm" else object())

    with pytest.raises(ImportError, match=r"--backend transformers") as exc_info:
        server.serve("model", delta="delta", backend="vllm_unified")
    assert "--backend hf" not in str(exc_info.value)


def test_skycua_serve_cli_errors_match_accepted_options(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text('{"model_type": "qwen3_5"}')
    (tmp_path / "delta.safetensors").touch()
    monkeypatch.setitem(sys.modules, "uvicorn", types.ModuleType("uvicorn"))
    monkeypatch.setattr(identity, "native_format", lambda base, **kw: "qwen38_tool_v1")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "vllm" else object())

    monkeypatch.setattr(
        sys,
        "argv",
        ["skycua-serve", "--base", str(tmp_path), "--delta", str(tmp_path), "--backend", "vllm"],
    )
    with pytest.raises(ImportError, match=r"--backend transformers") as exc_info:
        launch.main()
    assert "--backend hf" not in str(exc_info.value)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "skycua-serve",
            "--base",
            str(tmp_path),
            "--delta",
            str(tmp_path),
            "--backend",
            "vllm",
            "--fast",
            "0",
            "--slow",
            "0",
        ],
    )
    with pytest.raises(ValueError, match=r"--fast and --slow must be disjoint") as exc_info:
        launch.main()
    assert "--fast-gpus" not in str(exc_info.value)
    assert "--slow-gpus" not in str(exc_info.value)

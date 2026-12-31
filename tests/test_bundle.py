import json
import shutil
import sys

import pytest

from skycua import native_checkpoint
from skycua.bundle import INDEX, REQUIRED, backbone_files, policy_weights, resolve_model
from skycua.serving import launch, server
from tools.export_model import export


@pytest.fixture
def standalone(tmp_path, monkeypatch):
    base = tmp_path / "original"
    policy = tmp_path / "trained"
    base.mkdir()
    policy.mkdir()
    for name in REQUIRED:
        (base / name).write_text("{}")
    (base / "config.json").write_text('{"model_type":"qwen3_5"}')
    (base / "model.safetensors").write_bytes(b"backbone")
    (base / "LICENSE").write_text("license")
    (policy / "config.json").write_text("{}")
    (policy / "delta.safetensors").write_bytes(b"policy")
    (policy / "training.pt").write_bytes(b"optimizer")
    monkeypatch.setattr(native_checkpoint, "verify_checkpoint", lambda *a, **kw: None)
    path = tmp_path / "model"
    export(base, policy, path)
    with pytest.raises(FileExistsError):
        export(base, policy, path)
    shutil.rmtree(base)
    shutil.rmtree(policy)
    return path.rename(tmp_path / "moved")


def test_relocated_model(standalone):
    base, policy = resolve_model(standalone, verify=True)
    assert (base / "model.safetensors").read_bytes() == b"backbone"
    assert (base / "LICENSE").is_file()
    assert policy_weights(policy).read_bytes() == b"policy"
    assert not list(standalone.rglob("*.pt"))
    assert not any(f.is_symlink() for f in standalone.rglob("*"))


def test_incomplete_model(standalone):
    base, policy = resolve_model(standalone)
    policy_weights(policy).write_bytes(b"broken")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        resolve_model(standalone, verify=True)
    (base / "model.safetensors").unlink()
    with pytest.raises(ValueError, match="incomplete file"):
        resolve_model(standalone)


def test_invalid_shard_name(tmp_path):
    (tmp_path / INDEX).write_text(json.dumps({"weight_map": {"tensor": "../other"}}))
    with pytest.raises(ValueError, match="shard"):
        backbone_files(tmp_path)


@pytest.mark.parametrize("args,kind", [
    (["--backend", "transformers"], "hf"),
    (["--backend", "vllm"], "vllm_unified"),
    (["--backend", "vllm", "--slow", "1"], "vllm_split"),
])
def test_single_path_launcher(standalone, monkeypatch, args, kind):
    calls = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(server, "serve", lambda a, b, **kw: calls.append((a, b, kw["backend"])))
    monkeypatch.setattr(sys, "argv", ["skycua-serve", "--model", str(standalone), *args])
    launch.main()
    assert calls == [(str(standalone / "backbone"), str(standalone / "policy"), kind)]
    monkeypatch.setattr(sys, "argv", sys.argv + ["--base", "extra"])
    with pytest.raises(SystemExit):
        launch.main()

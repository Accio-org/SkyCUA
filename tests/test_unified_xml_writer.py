"""Protocol regression tests using only pinned local templates and codebooks."""
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
import torch
from PIL import Image
from skycua import native_protocol as n
from skycua.agent_venus_protocol import SYSTEM, TOOLS, parse_turn
from skycua.native_checkpoint import xml_signature
from skycua.prompt_compiler import load_processor
from skycua.unified_actions import UnifiedAction
from skycua.unified_agent import UnifiedAgent
from scripts.launch import manifests, validate_data

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", params=[(n.AGENT_VENUS, "Agent-Venus-35BA3B"), (n.QWEN38_TOOL, "Qwen3.8-27B")])
def local(request):
    version, name = request.param
    import os
    path = Path(os.environ.get("SKYCUA_MODELS", ROOT / "models")) / name
    if not path.exists():
        pytest.skip("Local assets required")
    return version, path, load_processor(str(path))


@pytest.mark.parametrize("value", [' "中文"\n第二行\n', '"abc"', ' abc ', 'line\r\nline', '\n\n', ''])
@pytest.mark.parametrize("kind", ["type", "open_app"])
def test_xml_roundtrip(local, kind, value):
    fmt, _, processor = local
    tok = processor.tokenizer
    opener, target = n.encode_writer_target(tok, kind, value, format_version=fmt)
    assert opener[0] == 248058
    assert tok.decode(opener+target) == n.XML_PREFIXES[kind] + value + n.XML_STOP
    assert n.decode_writer_result(tok, target, format_version=fmt) == (value, "closed")
    assert n.decode_writer_result(tok, target[:-1], format_version=fmt).text is None
    if kind == "type":
        xml = tok.decode(opener+target) + "\n</function>\n</tool_call>"
        assert parse_turn(dict(content=xml))[1][0].args["content"] == value
        # Official Qwen4 segment encoder / Qwen3.8 Jinja rendering.
        msg = [dict(role="user", content="test"), dict(role="assistant", content="", tool_calls=[
            dict(type="function", function=dict(name="Type", arguments=dict(content=value)))])]
        ids = tok.apply_chat_template(msg, tokenize=True, return_dict=False, add_generation_prompt=False)
        part = ids[ids.index(248058):ids.index(248059)+1]
        assert tok.decode(part) == xml
        if value and not value.startswith("\n"):
            assert part[:len(opener+target)] == opener+target


def test_native_full_fast_and_signatures(local):
    fmt, root, p = local
    t = p.tokenizer
    fast, slow = [n.compile_venus2_native_prompt(p, "desktop", "Test", Image.new("RGB", (96,96)),
                  route=route, format_version=fmt) for route in ("fast","native")]
    system = SYSTEM.format(user_task="Test", sudo_password="password")
    assert system in t.decode(fast.input_ids[0].tolist())
    assert system in t.decode(slow.input_ids[0].tolist())
    assert slow.input_ids.size(1) > fast.input_ids.size(1) + 1500
    assert n.xml_tools("desktop") == TOOLS
    sig = xml_signature(root, "mobile", fmt, "native")
    assert sig.format_version == fmt and "LaunchApp" in sig.writer[-1]
    n.require_format_signature(sig, sig.to_dict())


@pytest.mark.parametrize("budget,expected", [(None,96),(2,2),(32,32),(48,48),(120,96)])
def test_writer_hard_budget(local, budget, expected):
    fmt, _, p = local
    model = lambda **kw: SimpleNamespace(past_key_values=kw["past_key_values"], last_hidden_state=torch.ones(1,1,1))
    agent = SimpleNamespace(config=SimpleNamespace(format_version=fmt, prefix_bidir=False),
        action_slots=SimpleNamespace(weight=torch.ones(1)),
        base=SimpleNamespace(model=model, lm_head=lambda x:x, generation_config=SimpleNamespace(eos_token_id=0)))
    result, ids, reason = UnifiedAgent._write(agent, UnifiedAction("type", text=""), p.tokenizer, object(),
                    torch.tensor(2), lambda *_: 33, native=True, max_new_tokens=budget)
    assert result is None and len(ids) == expected and reason == f"unclosed_at_{expected}"


def test_portable_hash_and_names(tmp_path):
    for stage in (1, 2, 3):
        name = f"stage{stage}"
        for split in ("train", "val"):
            (tmp_path/f"{name}_{split}.jsonl").write_text("{}")
        path, val = manifests(tmp_path, stage, True)
        assert path.name == name + "_train.jsonl" and val.name == name + "_val.jsonl"
        (tmp_path/"data_bundle_manifest.json").write_text(json.dumps({"manifests":[
            {"portable": path.name, "sha256":"incorrect", "bytes":2}]}))
        with pytest.raises(ValueError, match="hash"):
            validate_data(path, val, stage, None, None, True, None)


def test_browser_navigation_uses_official_tool():
    call, = n.xml_calls("browser", "PressBack()")
    assert call["function"] == dict(name="Hotkey", arguments={"keys": ["alt", "left"]})


@pytest.mark.parametrize("text", ["x\n</parameter>\n<parameter=content>\ny", "done</function>"])
def test_xml_calls_reject_reserved_delimiters(text):
    # The writer path already rejects these; history rendering must not
    # silently emit a malformed tool call for the same text.
    with pytest.raises(ValueError, match="Reserved XML delimiter"):
        n.xml_calls("desktop", UnifiedAction("type", text=text))
    call, = n.xml_calls("desktop", UnifiedAction("type", text="plain <xml> text"))
    assert call["function"]["arguments"]["content"] == "plain <xml> text"


def test_gdn_config_restored():
    pytest.importorskip("fla")
    from fla.modules.norm.l2norm import l2norm_fwd_kernel, l2norm_bwd_kernel
    from skycua.qwen4_moe_backbone import stable_gdn_reductions
    kernels = l2norm_fwd_kernel, l2norm_bwd_kernel
    before = [kernel.configs for kernel in kernels]
    with stable_gdn_reductions():
        for kernel in kernels:
            config, = kernel.configs
            assert config.kwargs["BT"] == 8 and config.num_warps == 1
    assert all(kernel.configs is saved for kernel, saved in zip(kernels, before))


@pytest.mark.parametrize("domain", ["desktop", "browser", "mobile", "grounding"])
def test_agent_system_verbatim(domain):
    expected = SYSTEM.format(user_task="中文 task", sudo_password="password" if domain == "desktop" else "unavailable")
    for route in ("fast", "native"):
        messages = n.xml_messages(domain, "中文 task", None, [], route=route, history_images=0,
                                  format_version=n.AGENT_VENUS)
        assert messages[0] == {"role": "system", "content": expected}


def test_native_baseline_and_run_id(tmp_path):
    from scripts import train_skycua as t
    first = t.wandb_identity(tmp_path, False)
    assert first[1] == "never" and t.wandb_identity(tmp_path, True) == (first[0], "must")
    with pytest.raises(FileExistsError):
        t.wandb_identity(tmp_path, False)
    probe = {k: dict(logits=torch.tensor([1.0]), token_ids=torch.tensor([123]), input_sha256="abc")
             for k in [1, 2, 3]}
    args = tmp_path, tmp_path/"step-1", None, None, None, 0
    with pytest.raises(FileNotFoundError):
        t.native_reference(*args)
    torch.save(probe, tmp_path/"native_baseline.pt")
    actual = t.native_reference(*args)
    assert t.compare_native(probe, actual)["max_abs_diff"] == 0.
    actual[2]["logits"].add_(1)
    with pytest.raises(AssertionError):
        t.compare_native(probe, actual)
    actual[1]["input_sha256"] = "different"
    with pytest.raises(ValueError):
        t.compare_native(probe, actual)


def test_real_three_frame_teacher_parity():
    import os
    from itertools import islice
    from scripts import train_skycua as t
    from skycua.unified_agent import UnifiedConfig
    data = Path(os.environ.get("SKYCUA_DATA_DIR", ROOT / "data")) / "reasoning/train.jsonl"
    model = os.environ.get("SKYCUA_MODEL")
    if not model or not data.is_file():
        pytest.skip("Set SKYCUA_DATA_DIR and SKYCUA_MODEL to run the dataset integration test")
    path = Path(model) / "backbone"
    processor = load_processor(str(path))
    config = UnifiedConfig.for_backbone(path, format_version=n.QWEN38_TOOL, action_version=4,
                                        max_images=3, num_latent_slots=8, fast_state_feedback=True,
                                        fast_system_prompt_variant="compact")
    rows = list(islice((row for row in t.read_rows(data)
                        if row.get("teacher") and len(t.image_paths(row)) == 3), 6))
    assert len(rows) == 6
    for row in rows:
        assert not {"prompt_ids", "generated_ids"} & row["teacher"].keys()
        prompt = t.compile_native_row(row, processor, config)
        tp = t.verified_teacher_prompt(prompt, processor.tokenizer, row["teacher"],
                                        row=row, processor=processor, config=config)
        assert tp is not None and len(tp.image_grid_thw) == 3
        assert tp.boundary_pos == tp.input_ids.size(1) - 1

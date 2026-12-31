from dataclasses import replace
import io
from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from examples.decide import request
from skycua.serving import LocalPolicy, HistoryItem
from skycua.serving.policy import Prediction, SlowTurn
from skycua.unified_actions import UnifiedAction
from scripts.plan_transfer import paired_loss
from tools.recipe import build, STAGES


def test_pair():
    teacher = torch.tensor([1.,0.],requires_grad=True)
    student = torch.tensor([0.,1.],requires_grad=True)
    planned = SimpleNamespace(image_grid_thw=torch.ones(3), pixel_values=torch.zeros(2), plan_visible=True)
    bare = SimpleNamespace(**dict(vars(planned),plan_visible=False))
    def objective(target=1):
        return paired_loss(teacher,student,planned_prompt=planned,bare_prompt=bare,
                           planned_target=1,bare_target=target)
    objective().backward()
    assert teacher.grad is None and student.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="labels"):
        objective(2)
    bare.pixel_values = torch.ones(2)
    with pytest.raises(ValueError,match="pixel_values"):
        objective()


@pytest.mark.parametrize("phase",STAGES)
def test_recipe_parses(phase, tmp_path, monkeypatch):
    from scripts import train_skycua as t
    monkeypatch.setenv("WORLD_SIZE","1")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    cmd = build(phase,tmp_path,tmp_path,tmp_path)
    argv = cmd[5:]
    if argv[1] == "--reasoning-worker":
        del argv[1]
    monkeypatch.setattr(sys,"argv",argv)
    parsed = []
    monkeypatch.setattr(t,"train",lambda args,*_: parsed.append(args))
    t.main()
    a, = parsed
    assert a.data == tmp_path/STAGES[phase][0]
    assert a.steps == dict(grounding=2780,action=3000,reasoning=2300,handoff=800,collaboration=150)[phase]
    assert a.collaboration == (phase=="collaboration")
    if a.collaboration:
        assert a.init == tmp_path/"handoff"/"step-800" and a.grad_accum == 8
        assert a.fast_keep_last_think and a.slow_plan_handoff and a.max_images == 10


def png():
    f = io.BytesIO()
    Image.new("RGB",(160,128),"white").save(f,format="PNG")
    return f.getvalue()


@pytest.mark.parametrize("reason",["fast_default","stall","uncertainty","verify_finish"])
def test_routing(reason):
    class Backend:
        def predict(self, req, image, route):
            assert route == "fast"
            action = UnifiedAction("done") if reason=="verify_finish" else UnifiedAction("click",500,500)
            return Prediction(action=action,uncertainty=.9 if reason=="uncertainty" else .1)
    req = request("Apply edits",png(),stall=reason=="stall")
    policy = LocalPolicy(backend=Backend())
    turn = policy.probe(req)
    if reason == "fast_default":
        assert turn.route.accepted == "fast" and turn.route.reason == reason
    else:
        assert isinstance(turn,SlowTurn) and turn.reason == reason
        slow = turn.request(req)
        assert slow.context["slow_plan_handoff"] == (reason!="verify_finish")


@pytest.mark.parametrize("end",["<|im_end|>","<|endoftext|>",""])
def test_replay_accepted_xml_preserves_plan(end):
    from skycua.serving.actions import history_events, parse_native
    from skycua.native_protocol import _extract_xml_thought
    raw = ("Check the change after applying.</think>\n"
           "<tool_call>\n<function=Click>\n<parameter=point>[750,500]</parameter>\n"
           "</function>\n</tool_call>") + end
    plan = parse_native(raw,"desktop",agent_venus=True,thinking=True)
    original = request("Apply changes",png())
    item = HistoryItem(0,"native",plan,native_response=raw)
    replay = request("Apply changes",png(),history=[item],frames=[original.observation])
    event, = history_events(replay,tools=True)
    assert event.canonical_action.name == "Click"
    assert event.native_response_optional == plan.raw_text
    assert "Check the change" in _extract_xml_thought(event.native_response_optional)
    with pytest.raises(ValueError):
        history_events(replace(replay,history=(replace(item,native_response=raw+" extra"),)),tools=True)


def test_phase_integrity(tmp_path, monkeypatch):
    import hashlib
    from tools.verify_data import CONFIG, verify

    path = tmp_path / "input"
    path.write_bytes(b"original")
    spec = {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    monkeypatch.setitem(CONFIG, "test", {"compile": spec})
    verify(tmp_path, "test")
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify(tmp_path, "test")


@pytest.mark.parametrize("smoke", [False, True])
def test_chain(tmp_path, monkeypatch, smoke):
    from tools import recipe
    calls = []
    (tmp_path / "config.json").touch()
    monkeypatch.setattr(recipe, "verify", lambda *_: None)
    monkeypatch.setattr(recipe, "verify_media", lambda *_: None)
    def run(cmd, *, cwd, env, check):
        assert "--wandb-project" not in cmd
        assert ("--smoke" in cmd) == smoke
        assert env["SKYCUA_DATA_DIR"] == str(tmp_path)
        if calls:
            assert Path(cmd[cmd.index("--init")+1]).parent == calls[-1]
        out = Path(cmd[cmd.index("--output-dir")+1])
        checkpoint = out / ("step-2" if smoke else "step-800" if out.name == "handoff" else "best")
        checkpoint.mkdir(parents=True)
        for f in ("delta.safetensors", "config.json"):
            (checkpoint / f).touch()
        calls.append(out)
    monkeypatch.setattr(recipe.subprocess, "run", run)
    args = ["recipe", "all", "--data", str(tmp_path), "--base", str(tmp_path),
            "--output", str(tmp_path), "--run"]
    monkeypatch.setattr(sys, "argv", args + (["--smoke"] if smoke else []))
    recipe.main()
    assert [path.name for path in calls] == ["stage1", "stage2", "stage3", "handoff", "collaboration"]
    assert (calls[-1].parent.name == "smoke") == smoke


def test_media_mount(tmp_path, monkeypatch):
    import hashlib
    import zipfile
    from scripts import training_data as loader
    data = png()
    key = hashlib.sha256(data).hexdigest()
    (tmp_path / "media").mkdir()
    with zipfile.ZipFile(tmp_path / "media" / (key[:2] + ".zip"), "w") as archive:
        archive.writestr(key, data)
    monkeypatch.setattr(loader, "DATA_ROOT", tmp_path)
    assert loader.image_bytes("media://" + key) == data
    with pytest.raises(ValueError):
        loader.image_bytes("media://.." + key[2:])
    loader.media_archive.cache_clear()

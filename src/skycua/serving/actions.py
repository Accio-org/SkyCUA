"""Lossless projections from the two native dialects and the fast action vocabulary."""

from __future__ import annotations

import json
import re

from .types import ActionPlan, AtomicAction

TERMINALS = {
    "done": "finished",
    "Finished": "finished",
    "fail": "infeasible",
    "Fail": "infeasible",
    "CallUser": "needs_user",
    "Answer": "finished",
}
ALIASES = {
    "PressKey": "key",
    "PressEnter": "key",
    "MoveTo": "hover",
    "PressBack": "navigate_back",
    "GoBack": "navigate_back",
    "PressHome": "navigate_home",
    "GoHome": "navigate_home",
    "LaunchApp": "open_app",
    "Goto": "goto",
    "GetScreenshot": "screenshot",
}


def typing_events(action, *, desktop=False):
    """Yield text chunks and None for physical Enter presses."""
    text = (action.text or "").replace("\r\n", "\n").replace("\r", "\n")
    for i, chunk in enumerate(text.split("\n")):
        if i:
            yield None
        if chunk:
            yield chunk
    if action.enter and not (desktop and text.endswith("\n")):
        yield None


def fast_plan(action, domain):
    if action.kind in TERMINALS:
        terminal = (
            "grounding_refusal" if domain == "grounding" and action.kind == "done" else TERMINALS[action.kind]
        )
        return ActionPlan(terminal=terminal)
    return ActionPlan(
        (
            AtomicAction(
                action.kind,
                point=action.points[0] if action.points else None,
                end_point=action.points[1] if len(action.points) > 1 else None,
                text=action.text,
                key=action.key,
                keys=tuple(action.combo.split("+")) if action.combo else (),
                direction=action.direction,
                amount=action.amount if action.kind == "scroll" else None,
                enter=action.enter,
                clear=action.clear,
                select=action.select,
                app=action.name,
                raw_args=action.to_dict(),
            ),
        )
    )


def native_plan(turn, domain, raw_text=None, *, xml=False):
    """Accept a validated NativeAction or the ordered Call tuple from parse_turn."""
    tools = isinstance(turn, (tuple, list))
    ops = turn if tools else turn.actions or (turn,)
    actions = []
    terminal, message = None, ""
    for op in ops:
        if terminal:
            raise ValueError("Premature terminal")
        name = op.name
        args = op.args if tools else op.kwargs
        if name in TERMINALS:
            terminal, message = TERMINALS[name], args.get("content", "")
            continue
        kind = ALIASES.get(name, re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower())

        def point(value):
            if value is None:
                return None
            if tools or xml:
                return tuple(v / 999 for v in value)
            from ..native_protocol import convert_point

            return convert_point(domain, value, coordinate_space="official", to="continuous")

        direction, amount = args.get("direction"), args.get("amount")
        if name == "Swipe" and "axis" in args:
            kind = "scroll"
            positive, negative = ("up", "down") if args["axis"] == "vertical" else ("right", "left")
            direction, amount = positive if amount > 0 else negative, abs(amount)
        actions.append(
            AtomicAction(
                kind,
                point=point(args.get("box", args.get("point", args.get("start")))),
                end_point=point(args.get("end")),
                text=args.get("content"),
                key="Enter" if name == "PressEnter" else args.get("key"),
                keys=tuple(args.get("keys", ())),
                direction=direction,
                amount=amount,
                repeat=args.get("repeat", 1),
                duration_ms=round(args["duration"] * 1000) if "duration" in args else None,
                app=args.get("app"),
                url=args.get("url"),
                index=args.get("index"),
                button="left" if name in ("MouseDown", "MouseUp") else None,
                raw_args=json.loads(json.dumps(args)),
            )
        )
    if not actions and not terminal:
        raise ValueError("Empty turn")
    return ActionPlan(tuple(actions), terminal, message, raw_text)


def _tool_calls(message, domain):
    from ..agent_venus_protocol import _PARAM, _XML, Call, parse_turn, pixels

    # The signed mobile extension adds four tools to the pinned desktop schema.
    content = message.get("content") or ""
    if (
        domain != "mobile"
        or message.get("tool_calls")
        or not re.search(r"<function=(LaunchApp|LongPress|PressBack|PressHome)>", content)
    ):
        return parse_turn(message, domain)[1]
    from jsonschema import Draft202012Validator

    from ..native_protocol import xml_tools

    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in xml_tools(domain)}
    tail = content[content.index("<tool_call>") :]
    calls = []
    while tail:
        match = _XML.match(tail)
        if not match:
            raise ValueError("Invalid tool block")
        name, body = match.groups()
        tail = tail[match.end() :].strip()
        if name not in ("LaunchApp", "PressBack", "PressHome", "LongPress"):
            if tail and name in TERMINALS:
                raise ValueError("Premature terminal")
            calls.extend(parse_turn({"content": match.group()}, domain, len(calls))[1])
            continue
        args = {}
        if body.strip():
            param = _PARAM.fullmatch(body.rstrip())
            if not param:
                raise ValueError("Expected one mobile parameter")
            key, value = param.groups()
            value = value.removeprefix("\n").removesuffix("\n")
            args[key] = json.loads(value) if key == "point" else value
        if not Draft202012Validator(schemas[name]).is_valid(args):
            raise ValueError("Invalid mobile arguments")
        if "point" in args:
            pixels(args["point"])
        calls.append(Call(str(len(calls)), name, args, json.dumps(args)))
    return calls


def _message(raw):
    if isinstance(raw, dict):
        return raw
    if raw.startswith("{"):
        message = json.loads(raw)
        if not isinstance(message, dict):
            raise ValueError("Expected assistant message")
        return message
    return {"content": raw.rsplit("</think>", 1)[-1].strip()}


def response_text(raw, *, thinking):
    """Validate the generated boundary even when the prompt supplied the opener."""
    raw = raw.strip().removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
    if "</think>" not in raw:
        if thinking or "<think>" in raw:
            raise ValueError("Incomplete thought")
        return raw
    if raw.count("</think>") != 1:
        raise ValueError("Ambiguous thought boundary")
    if not raw.startswith("<think>"):
        raw = "<think>\n" + raw
    thought, answer = raw[len("<think>"):].split("</think>", 1)
    if re.search(r"<\s*(?:/\s*)?think\b", answer, re.I):
        raise ValueError("Ambiguous thought boundary")
    # Models prompted with PLAN_HANDOFF ("Inside <think>, ...") may echo literal "<think>"
    # inside their own thought prose before the single closing </think>. Neutralize quoted
    # openers strictly inside the thought body while keeping the outer boundary unambiguous.
    if re.search(r"<\s*think\b", thought, re.I):
        thought = re.sub(r"<\s*think\b[^>]*>", "think", thought, flags=re.I)
    return f"<think>{thought}</think>{answer}"


def visible_answer(raw, *, thinking):
    """Pass only the validated answer to legacy parsers that search free text."""
    return response_text(raw, thinking=thinking).rsplit("</think>", 1)[-1].strip()


def canonical_tools(calls):
    """Represent a validated XML turn in the structured event history."""
    from ..native_protocol import NativeAction

    ops = tuple(NativeAction(c.name, c.args) for c in calls)
    return ops[0] if len(ops) == 1 else NativeAction("Sequence", actions=ops)


def parse_native(raw, domain, *, agent_venus=False, thinking=False):
    if isinstance(raw, str):
        raw = response_text(raw, thinking=thinking)
    elif thinking:
        raise ValueError("Missing thought boundary")
    if agent_venus:
        from ..agent_venus_protocol import parse_grounding

        message = _message(raw)
        text = json.dumps(raw, ensure_ascii=False) if isinstance(raw, dict) else raw
        if domain != "grounding":
            return native_plan(_tool_calls(message, domain), domain, text)
        if message.get("tool_calls") or "<tool_call>" in (message.get("content") or ""):
            calls = _tool_calls(message, "desktop")
            if len(calls) == 1 and calls[0].name == "CallUser":
                return ActionPlan(
                    terminal="grounding_refusal",
                    terminal_message=calls[0].args.get("content", ""),
                    raw_text=text,
                )
        point = parse_grounding(message)
    elif domain == "grounding":
        from ..benchmarks import parse_venus2_coordinates

        text = raw
        parsed = parse_venus2_coordinates(raw)
        if not parsed.parse_ok:
            raise ValueError("Invalid grounding result")
        point = None if parsed.is_refusal else tuple(parsed.point_norm)
    else:
        from ..native_protocol import NativeAction, _response, parse_native_action

        turn = (
            NativeAction("Fail")
            if "Fail()" in raw and _response(raw)[1] == "Fail()"
            else parse_native_action(domain, raw)
        )
        return native_plan(turn, domain, raw)
    if point is None:
        return ActionPlan(terminal="grounding_refusal", raw_text=text)
    if any(not 0 <= v <= 1 for v in point):
        raise ValueError("Grounding coordinates outside frame")
    return ActionPlan((AtomicAction("click", point),), raw_text=text)


def history_events(request, *, tools=False, image_limit=None):
    """Reconstruct the exact accepted response or project a fast action into native history."""
    if request.domain == "grounding":
        return []
    from ..native_protocol import EpisodeEvent, parse_native_action
    from ..unified_actions import UnifiedAction
    from .wire import decode_frame

    frames = request.history_frames
    events = []
    for i, item in enumerate(request.history):
        raw = item.native_response or item.plan.raw_text
        if raw and item.accepted_route == "native":
            if tools:
                # Local token decodes may retain the EOS or omit a prompt-supplied opener.
                # Apply the same boundary normalization used when accepting the turn.
                raw = response_text(raw, thinking=False)
                calls = _tool_calls(_message(raw), request.domain)
                action = canonical_tools(calls)
            else:
                action = parse_native_action(request.domain, raw)
        elif len(item.plan.actions) == 1:
            a = item.plan.actions[0]
            points = [v * 999 for pt in (a.point, a.end_point) if pt for v in pt]
            action = UnifiedAction(
                a.kind,
                *points,
                text=a.text,
                key=a.key,
                combo="+".join(a.keys) or None,
                name=a.app,
                clear=a.clear,
                enter=a.enter,
                select=a.select,
                direction=a.direction,
                amount=a.amount if a.amount is not None else 3,
            )
        else:
            raise ValueError("Missing native response for multi-action history")
        index = i + len(frames) - len(request.history)
        if item.frame_ref and item.frame_ref.startswith("history_"):
            index = int(item.frame_ref.removeprefix("history_"))
            if not 0 <= index < len(frames):
                raise ValueError("Unresolved history frame")
        visible = image_limit is None or i >= len(request.history) - image_limit
        events.append(
            EpisodeEvent(
                decode_frame(frames[index], _history=True) if visible and index >= 0 else None,
                item.accepted_route,
                raw,
                action,
                execution_feedback=item.feedback,
            )
        )
    return events

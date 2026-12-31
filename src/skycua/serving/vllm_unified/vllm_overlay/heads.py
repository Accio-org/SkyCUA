"""Tensor-only greedy UnifiedHeads path. No Python branch on a CUDA value during capture."""

import torch

from skycua.model import SkyCUAHeads
from skycua.native_protocol import fixed_argument
from skycua.unified_actions import DIRECTIONS, FLAGS, HOTKEYS, KEYS, SPATIAL_OPS, UnifiedAction


def unified_forward(heads, h, visual, grid, maps, pre, allowed):
    h_action = h
    h = h.float()
    logits = heads.op_head(h).masked_fill(~allowed, -torch.inf)
    op = logits.argmax().view(1)
    query = h + heads.point_embedding.weight.index_select(0, op)[0]
    start = SkyCUAHeads.forward(heads, query, visual, grid, pre_merger=pre, attention_logits=maps)
    # Compute both endpoints unconditionally so replay can change op without recapture.
    query = h + heads.point_embedding.weight[-1]
    conditioned = heads.start_projection is not None
    if conditioned:
        patch = visual.index_select(0, start["patch_idx"].view(1))[0]
        query = query + heads.start_projection(patch.float())
    end = SkyCUAHeads.forward(
        heads,
        query,
        visual,
        grid,
        pre_merger=pre,
        attention_logits=None if conditioned else maps,
        pointer_only=conditioned,
    )
    arguments = {name.removesuffix("_head"): head(h).argmax() for name, head in heads.arguments.items()}
    indices = torch.stack(
        [
            op[0],
            start["patch_idx"],
            start["offset_idx"],
            end["patch_idx"],
            end["offset_idx"],
            *arguments.values(),
        ]
    )
    return dict(
        h_action=h_action, indices=indices, op_logits=logits, coordinate=start["patch_logits"], drag_end=end["patch_logits"]
    )


def decode_unified(heads, out, grid, domain):
    op, j, u, j2, u2, *values = out["indices"].tolist()
    args = dict(zip((k.removesuffix("_head") for k in heads.arguments), values, strict=True))
    kind = heads.op_names[op]

    def pick(name, choices):
        forced = fixed_argument(domain, name, variable_browser_scroll=heads.variable_browser_scroll)
        return choices[args[name]] if forced is None else forced

    kwargs = {}
    if kind == "type":
        kwargs.update(text="", **{flag: pick(flag, (False, True)) for flag in FLAGS})
    elif kind == "open_app":
        kwargs["name"] = ""
    elif kind == "key":
        kwargs["key"] = pick("key", KEYS)
    elif kind == "hotkey":
        kwargs["combo"] = pick("combo", HOTKEYS)
    elif kind == "scroll":
        kwargs.update(direction=pick("direction", DIRECTIONS), amount=pick("amount", range(1, 9)))
    cells = []
    if (
        kind in SPATIAL_OPS
        and not (domain == "mobile" and kind == "scroll")
        or kind == "type"
        and pick("grounded", (False, True))
    ):
        cells.append((j, u))
        if kind == "drag":
            cells.append((j2, u2))
    return UnifiedAction.from_cells(kind, cells, grid, **kwargs)

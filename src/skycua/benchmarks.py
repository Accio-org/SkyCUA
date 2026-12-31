"""Grounding benchmark loaders, coordinate parsers and scoring utilities."""

from __future__ import annotations

import json
import math
import os
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

SCREENSPOT_PRO_ROOT = "datasets/ScreenSpot-Pro"
OSWORLD_G_ROOT = "datasets/OSWorld-G"

SCREENSPOT_PRO_GROUPS: Tuple[str, ...] = (
    "Dev",
    "CAD",
    "Creative",
    "Scientific",
    "Office",
    "OS",
)
SCREENSPOT_PRO_UI_TYPES: Tuple[str, ...] = ("text", "icon")

OSWORLD_G_BUCKETS: Tuple[str, ...] = (
    "text_matching",
    "element_recognition",
    "layout_understanding",
    "fine_grained_manipulation",
    "refusal",
)

SUPPORTED_BENCHMARKS: Tuple[str, ...] = (
    "screenspot_pro",
    "osworld_g",
    "osworld_g_r",
)

# Exact official UI-Venus-2 grounding prompt (`inclusionAI/UI-Venus`, branch `UI-Venus-2`,
# `models/grounding/ui_venus2_gd.py:127-133`).
DEFAULT_VENUS2_USER_PROMPT = (
    "Output the center point of the position corresponding to the following instruction: \n"
    "{instruction}. \n\n"
    "The output should just be the coordinates of a point, in the format [x,y]. "
    "Additionally, if the task is infeasible (e.g., the task is not related to the image), "
    "the output should be [-1,-1]."
)

_NUM_RE = r"[-+]?\d+(?:\.\d+)?"
_BBOX4_RE = re.compile(
    rf"\[\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*\]"
)
_TWO_POINTS_RE = re.compile(
    rf"\[\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*\]\s*,?\s*\[\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*\]"
)
_POINT2_RE = re.compile(rf"\[\s*({_NUM_RE})\s*,\s*({_NUM_RE})\s*\]")


def normalize_benchmark_name(name: str) -> str:
    """Normalize benchmark aliases to canonical identifiers."""
    key = name.strip().lower().replace("-", "_")
    aliases = {
        "screenspot_pro": "screenspot_pro",
        "screenspotpro": "screenspot_pro",
        "ss_pro": "screenspot_pro",
        "osworld_g": "osworld_g",
        "osworldg": "osworld_g",
        "osworld_g_r": "osworld_g_r",
        "osworld_g_refined": "osworld_g_r",
        "osworld_g_refine": "osworld_g_r",
        "osworldgr": "osworld_g_r",
    }
    if key not in aliases:
        raise ValueError(
            f"Unsupported benchmark {name!r}. Choose from {SUPPORTED_BENCHMARKS}."
        )
    return aliases[key]


@dataclass
class BenchmarkSample:
    """Unified ground-truth sample record for ScreenSpot-Pro & OSWorld-G / OSWorld-G-R."""

    sample_id: str
    benchmark: str
    image_path: str
    image_size: Tuple[int, int]  # (width, height) in absolute pixels
    instruction: str
    box_type: str  # "bbox" | "polygon" | "refusal"
    box_coordinates: List[float]
    # ScreenSpot-Pro metadata
    ui_type: Optional[str] = None
    group: Optional[str] = None
    application: Optional[str] = None
    platform: Optional[str] = None
    source_file: Optional[str] = None
    # OSWorld-G / OSWorld-G-R metadata
    gui_types: List[str] = field(default_factory=list)
    buckets: List[str] = field(default_factory=list)

    @property
    def bbox_xyxy(self) -> Optional[Tuple[float, float, float, float]]:
        """Return pixel-space [x1, y1, x2, y2] for bbox targets, or None for polygon/refusal."""
        if self.box_type != "bbox" or len(self.box_coordinates) != 4:
            return None
        if self.benchmark == "screenspot_pro":
            x1, y1, x2, y2 = self.box_coordinates
            return (float(x1), float(y1), float(x2), float(y2))
        # OSWorld-G / OSWorld-G-R bbox format is [x, y, w, h]
        x, y, w, h = self.box_coordinates
        return (float(x), float(y), float(x) + float(w), float(y) + float(h))


@dataclass
class ParsedCoordinate:
    """Result of parsing a UI-Venus-2 generative coordinate output."""

    point_norm: Optional[List[float]]
    is_refusal: bool
    parse_ok: bool
    raw_coords: Optional[List[float]]
    match_format: str  # "point" | "bbox4" | "two_points" | "refusal" | "parse_fail"


@dataclass
class PredictionRecord:
    """Standardized JSONL prediction schema shared by baseline & SkyCUA evaluators."""

    sample_id: str
    benchmark: str
    method: str
    pred_point_norm: Optional[List[float]]
    is_refusal: bool = False
    parse_ok: bool = True
    raw_output: str = ""
    # Optional single-pass pointer diagnostics (populated by tools/evaluate.py)
    pred_patch: Optional[int] = None
    pred_offset: Optional[int] = None
    refusal_prob: Optional[float] = None
    # Visual & token geometry
    image_size: Optional[List[int]] = None
    image_grid_thw: Optional[List[int]] = None
    num_visual_tokens: Optional[int] = None
    prompt_tokens: Optional[int] = None
    # CUDA-synchronized latency telemetry (milliseconds)
    total_ms: Optional[float] = None
    vision_prefill_ms: Optional[float] = None
    decode_ms: Optional[float] = None
    preprocess_ms: Optional[float] = None
    decode_tokens: int = 0
    is_warmup: bool = False
    # Authoritatively recomputed by scorer; stored for quick JSONL inspection
    correct: Optional[bool] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PredictionRecord":
        known_fields = {f for f in cls.__dataclass_fields__}
        kwargs: Dict[str, Any] = {}
        extra = dict(data.get("extra") or {})
        for k, v in data.items():
            if k in known_fields:
                kwargs[k] = v
            else:
                extra[k] = v
        kwargs["extra"] = extra
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# UI-Venus-2 official grounding prompt & coordinate extraction
# ---------------------------------------------------------------------------


def normalize_venus2_instruction(instruction: str) -> str:
    """Strip surrounding whitespace and a single trailing period if present."""
    text = instruction.strip()
    if text.endswith("."):
        text = text[:-1]
    return text


def build_venus2_user_prompt(instruction: str) -> str:
    """Build exact official UI-Venus-2 grounding user prompt."""
    return DEFAULT_VENUS2_USER_PROMPT.format(
        instruction=normalize_venus2_instruction(instruction)
    )


def build_venus2_messages(instruction: str) -> List[Dict[str, Any]]:
    """Build exact UI-Venus-2 single-turn user-only message (NO system prompt, image first)."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": build_venus2_user_prompt(instruction)},
            ],
        }
    ]


def parse_venus2_coordinates(
    raw_text: Optional[str],
    norm_scale: float = 1000.0,
) -> ParsedCoordinate:
    """Parse UI-Venus-2 coordinate outputs (`[x,y]`, `[x1,y1,x2,y2]`, `[x1,y1],[x2,y2]`, `[-1,-1]`).

    Supports `<think>...</think>\\n[x,y]` outputs from thinking mode. Unclosed `<think>`
    blocks without `</think>` return `parse_ok=False` so unfinished reasoning cannot emit
    spurious coordinates. Normalized output coordinates are in `[0, 1]` (divided by
    `norm_scale=1000.0`), with `[-1.0, -1.0]` sentinel and `is_refusal=True` for refusal.
    """
    if not raw_text or not isinstance(raw_text, str):
        return ParsedCoordinate(None, False, False, None, "parse_fail")

    text = raw_text
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    elif "<think>" in text:
        return ParsedCoordinate(None, False, False, None, "parse_fail")
    text = text.strip()
    if not text:
        return ParsedCoordinate(None, False, False, None, "parse_fail")

    # 1) 4-element bbox: [x1, y1, x2, y2] -> center
    bbox4_matches = _BBOX4_RE.findall(text)
    if bbox4_matches:
        x1, y1, x2, y2 = (float(v) for v in bbox4_matches[-1])
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        if cx < 0.0 and cy < 0.0:
            return ParsedCoordinate([-1.0, -1.0], True, True, [x1, y1, x2, y2], "refusal")
        return ParsedCoordinate(
            [cx / norm_scale, cy / norm_scale],
            False,
            True,
            [x1, y1, x2, y2],
            "bbox4",
        )

    # 2) Two-point pair: [x1, y1], [x2, y2] (or [x1, y1] [x2, y2]) -> center
    two_pt_matches = _TWO_POINTS_RE.findall(text)
    if two_pt_matches:
        x1, y1, x2, y2 = (float(v) for v in two_pt_matches[-1])
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        if cx < 0.0 and cy < 0.0:
            return ParsedCoordinate([-1.0, -1.0], True, True, [x1, y1, x2, y2], "refusal")
        return ParsedCoordinate(
            [cx / norm_scale, cy / norm_scale],
            False,
            True,
            [x1, y1, x2, y2],
            "two_points",
        )

    # 3) Single point: [x, y] or [-1, -1]
    point_matches = _POINT2_RE.findall(text)
    if point_matches:
        x, y = (float(v) for v in point_matches[-1])
        if x < 0.0 and y < 0.0:
            return ParsedCoordinate([-1.0, -1.0], True, True, [x, y], "refusal")
        return ParsedCoordinate(
            [x / norm_scale, y / norm_scale],
            False,
            True,
            [x, y],
            "point",
        )

    return ParsedCoordinate(None, False, False, None, "parse_fail")


# ---------------------------------------------------------------------------
# Benchmark loaders
# ---------------------------------------------------------------------------


def load_screenspot_pro(
    root_dir: Union[str, Path] = SCREENSPOT_PRO_ROOT,
) -> List[BenchmarkSample]:
    """Load all 26 ScreenSpot-Pro annotation JSONs (1,581 samples)."""
    root = Path(root_dir)
    ann_dir = root / "annotations"
    img_dir = root / "images"
    if not ann_dir.is_dir():
        raise FileNotFoundError(f"ScreenSpot-Pro annotations dir not found: {ann_dir}")

    json_files = sorted(p for p in ann_dir.iterdir() if p.suffix == ".json" and p.is_file())
    if not json_files:
        raise FileNotFoundError(f"No annotation JSON files found in: {ann_dir}")

    samples: List[BenchmarkSample] = []
    seen_ids: set[str] = set()
    for jf in json_files:
        with jf.open("r", encoding="utf-8") as f:
            rows = json.load(f)
        for row in rows:
            sid = str(row["id"])
            if sid in seen_ids:
                raise ValueError(f"Duplicate ScreenSpot-Pro sample id: {sid}")
            seen_ids.add(sid)
            w, h = int(row["img_size"][0]), int(row["img_size"][1])
            bbox = [float(v) for v in row["bbox"]]
            if len(bbox) != 4:
                raise ValueError(f"Invalid bbox length for {sid}: {bbox}")
            samples.append(
                BenchmarkSample(
                    sample_id=sid,
                    benchmark="screenspot_pro",
                    image_path=str(img_dir / row["img_filename"]),
                    image_size=(w, h),
                    instruction=str(row["instruction"]),
                    box_type="bbox",
                    box_coordinates=bbox,
                    ui_type=str(row["ui_type"]),
                    group=str(row["group"]),
                    application=str(row.get("application", "")),
                    platform=str(row.get("platform", "")),
                    source_file=jf.name,
                )
            )
    return samples


def _load_osworld_g_bucket_membership(
    bench_dir: Path,
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Load `buckets.json` and `classification_result.json` for official 5-bucket breakdown."""
    buckets_path = bench_dir / "buckets.json"
    classification_path = bench_dir / "classification_result.json"

    bucket_defs: Dict[str, List[str]] = {}
    if buckets_path.is_file():
        with buckets_path.open("r", encoding="utf-8") as f:
            bucket_defs = json.load(f)

    id_to_buckets: Dict[str, List[str]] = defaultdict(list)
    if classification_path.is_file():
        with classification_path.open("r", encoding="utf-8") as f:
            cr = json.load(f)
        classified = cr.get("classified", {})
        ordered_keys = list(OSWORLD_G_BUCKETS) + [
            k for k in classified.keys() if k not in OSWORLD_G_BUCKETS
        ]
        for bname in ordered_keys:
            for item in classified.get(bname, []):
                sid = str(item["id"])
                if bname not in id_to_buckets[sid]:
                    id_to_buckets[sid].append(bname)

    return dict(id_to_buckets), bucket_defs


def load_osworld_g(
    root_dir: Union[str, Path] = OSWORLD_G_ROOT,
    refined: bool = False,
) -> List[BenchmarkSample]:
    """Load OSWorld-G (564 samples) or OSWorld-G-R / refined (564 samples)."""
    root = Path(root_dir)
    bench_dir = root / "benchmark" if (root / "benchmark").is_dir() else root
    ann_name = "OSWorld-G_refined.json" if refined else "OSWorld-G.json"
    ann_path = bench_dir / ann_name
    img_dir = bench_dir / "images"
    if not ann_path.is_file():
        raise FileNotFoundError(f"OSWorld-G annotation file not found: {ann_path}")

    id_to_buckets, bucket_defs = _load_osworld_g_bucket_membership(bench_dir)
    benchmark_name = "osworld_g_r" if refined else "osworld_g"

    with ann_path.open("r", encoding="utf-8") as f:
        rows = json.load(f)

    samples: List[BenchmarkSample] = []
    seen_ids: set[str] = set()
    for row in rows:
        sid = str(row["id"])
        if sid in seen_ids:
            raise ValueError(f"Duplicate {benchmark_name} sample id: {sid}")
        seen_ids.add(sid)

        box_type = str(row["box_type"])
        if box_type not in ("bbox", "polygon", "refusal"):
            raise ValueError(f"Unknown OSWorld-G box_type {box_type!r} for {sid}")
        coords = [float(v) for v in row["box_coordinates"]]
        w, h = int(row["image_size"][0]), int(row["image_size"][1])
        gui_types = [str(g) for g in row.get("GUI_types", [])]

        # Official bucket assignment from classification_result.json, with buckets.json fallback
        buckets = list(id_to_buckets.get(sid, []))
        if not buckets:
            for bname in OSWORLD_G_BUCKETS:
                if bname == "refusal":
                    if box_type == "refusal":
                        buckets.append("refusal")
                else:
                    allowed_types = bucket_defs.get(bname, [])
                    if any(gt in allowed_types for gt in gui_types):
                        buckets.append(bname)

        samples.append(
            BenchmarkSample(
                sample_id=sid,
                benchmark=benchmark_name,
                image_path=str(img_dir / row["image_path"]),
                image_size=(w, h),
                instruction=str(row["instruction"]),
                box_type=box_type,
                box_coordinates=coords,
                source_file=ann_name,
                gui_types=gui_types,
                buckets=buckets,
            )
        )
    return samples


def load_osworld_g_refined(
    root_dir: Union[str, Path] = OSWORLD_G_ROOT,
) -> List[BenchmarkSample]:
    """Convenience loader for OSWorld-G-R (`OSWorld-G_refined.json`, 564 samples)."""
    return load_osworld_g(root_dir=root_dir, refined=True)


def load_benchmark(
    name: str,
    root_dir: Optional[Union[str, Path]] = None,
) -> List[BenchmarkSample]:
    """Load a benchmark by canonical name (`screenspot_pro`, `osworld_g`, `osworld_g_r`)."""
    canon = normalize_benchmark_name(name)
    if canon == "screenspot_pro":
        return load_screenspot_pro(root_dir or SCREENSPOT_PRO_ROOT)
    if canon == "osworld_g":
        return load_osworld_g(root_dir or OSWORLD_G_ROOT, refined=False)
    if canon == "osworld_g_r":
        return load_osworld_g(root_dir or OSWORLD_G_ROOT, refined=True)
    raise AssertionError(f"Unhandled benchmark: {canon}")


def select_samples(
    samples: Sequence[BenchmarkSample],
    limit: Optional[int] = None,
    stratified: bool = False,
    seed: int = 42,
) -> List[BenchmarkSample]:
    """Select either all samples, first `limit` samples, or a deterministic stratified subset."""
    if limit is None or limit <= 0 or limit >= len(samples):
        return list(samples)
    if not stratified:
        return list(samples[:limit])

    strata: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
    for idx, s in enumerate(samples):
        if s.benchmark == "screenspot_pro":
            key = (s.group or "", s.ui_type or "")
        else:
            key = (s.box_type,)
        strata[key].append(idx)

    rng = random.Random(seed)
    keys = sorted(strata.keys())
    total = len(samples)

    # Largest-remainder apportionment with minimum 1 per stratum when possible
    exact = {k: (len(strata[k]) * limit) / total for k in keys}
    alloc = {k: int(math.floor(exact[k])) for k in keys}
    if limit >= len(keys):
        for k in keys:
            if alloc[k] == 0:
                alloc[k] = 1
    current = sum(alloc.values())
    if current < limit:
        remainders = sorted(
            keys,
            key=lambda k: (exact[k] - alloc[k], len(strata[k]), k),
            reverse=True,
        )
        for k in remainders:
            if current >= limit:
                break
            if alloc[k] < len(strata[k]):
                alloc[k] += 1
                current += 1
    elif current > limit:
        excess_order = sorted(
            keys,
            key=lambda k: (alloc[k] - exact[k], alloc[k], k),
            reverse=True,
        )
        for k in excess_order:
            if current <= limit:
                break
            if alloc[k] > 1:
                alloc[k] -= 1
                current -= 1

    chosen_indices: List[int] = []
    for k in keys:
        pool = list(strata[k])
        rng.shuffle(pool)
        chosen_indices.extend(pool[: alloc[k]])

    chosen_indices.sort()
    return [samples[i] for i in chosen_indices]


# ---------------------------------------------------------------------------
# Exact official geometric predicates & per-sample scoring
# ---------------------------------------------------------------------------


def is_point_in_rectangle(
    point: Tuple[float, float],
    rect_xyxy: Sequence[float],
) -> bool:
    """Closed rectangle membership check: x1 <= x <= x2 and y1 <= y <= y2."""
    x, y = point
    return rect_xyxy[0] <= x <= rect_xyxy[2] and rect_xyxy[1] <= y <= rect_xyxy[3]


def is_point_in_polygon(
    point: Tuple[float, float],
    polygon: Sequence[float],
) -> bool:
    """Exact ray-casting check matching `OSWorld-G/evaluation/eval.py:_is_point_in_polygon`."""
    x, y = point
    n = len(polygon) // 2
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i * 2], polygon[i * 2 + 1]
        xj, yj = polygon[j * 2], polygon[j * 2 + 1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _is_valid_finite_point(point: Optional[Sequence[float]]) -> bool:
    if point is None or len(point) < 2:
        return False
    try:
        px, py = float(point[0]), float(point[1])
    except (TypeError, ValueError):
        return False
    return math.isfinite(px) and math.isfinite(py)


def score_sample(
    sample: BenchmarkSample,
    pred_point_norm: Optional[Sequence[float]],
    is_refusal: bool = False,
) -> bool:
    """Score a single normalized prediction against a ground-truth `BenchmarkSample`.

    - ScreenSpot-Pro: normalized `(px, py) in [0, 1]` hits iff
      `x1/W <= px <= x2/W` and `y1/H <= py <= y2/H` (and not refusal).
    - OSWorld-G / OSWorld-G-R:
      - `refusal`: hit iff `is_refusal=True` OR `(px < 0 and py < 0)`.
      - `bbox`: `box_coordinates = [x, y, w, h]` pixels -> `[x, y, x+w, y+h]`;
        point expanded to pixel coords `(px*W, py*H)` checked in rectangle.
      - `polygon`: exact ray-casting `_is_point_in_polygon` in pixel coords `(px*W, py*H)`.
    """
    has_point = _is_valid_finite_point(pred_point_norm)
    px = float(pred_point_norm[0]) if has_point else None  # type: ignore[index]
    py = float(pred_point_norm[1]) if has_point else None  # type: ignore[index]
    predicted_refusal = bool(is_refusal) or (
        px is not None and py is not None and px < 0.0 and py < 0.0
    )

    if sample.benchmark in ("screenspot_pro", "screenspot_v2"):
        if predicted_refusal or px is None or py is None:
            return False
        if px < 0.0 or py < 0.0 or px > 1.0 or py > 1.0:
            return False
        w, h = sample.image_size
        x1, y1, x2, y2 = sample.box_coordinates
        return (x1 / w) <= px <= (x2 / w) and (y1 / h) <= py <= (y2 / h)

    if sample.benchmark in ("osworld_g", "osworld_g_r"):
        if sample.box_type == "refusal":
            return predicted_refusal
        if predicted_refusal or px is None or py is None:
            return False
        w, h = sample.image_size
        abs_x = px * w
        abs_y = py * h
        if sample.box_type == "bbox":
            bx, by, bw, bh = sample.box_coordinates
            return is_point_in_rectangle((abs_x, abs_y), (bx, by, bx + bw, by + bh))
        if sample.box_type == "polygon":
            return is_point_in_polygon((abs_x, abs_y), sample.box_coordinates)
        raise ValueError(f"Unsupported OSWorld-G box_type: {sample.box_type!r}")

    raise ValueError(f"Unsupported benchmark in sample: {sample.benchmark!r}")


# ---------------------------------------------------------------------------
# Latency & accuracy aggregation
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: Sequence[float], pct: float) -> Optional[float]:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = rank - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def _mean(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _ratio_stat(correct: int, total: int) -> Dict[str, Any]:
    return {
        "correct": int(correct),
        "total": int(total),
        "accuracy": float(correct / total) if total > 0 else 0.0,
    }


def aggregate_latency(
    records: Sequence[PredictionRecord],
    exclude_warmup: bool = True,
) -> Dict[str, Any]:
    """Aggregate CUDA-synchronized latency and token statistics across prediction records."""
    warmup_excluded = 0
    kept: List[PredictionRecord] = []
    for rec in records:
        if exclude_warmup and rec.is_warmup:
            warmup_excluded += 1
            continue
        if rec.total_ms is not None and math.isfinite(rec.total_ms):
            kept.append(rec)

    totals = sorted(float(r.total_ms) for r in kept if r.total_ms is not None)
    prefills = sorted(
        float(r.vision_prefill_ms)
        for r in kept
        if r.vision_prefill_ms is not None and math.isfinite(r.vision_prefill_ms)
    )
    decodes = sorted(
        float(r.decode_ms)
        for r in kept
        if r.decode_ms is not None and math.isfinite(r.decode_ms)
    )
    preprocs = [
        float(r.preprocess_ms)
        for r in kept
        if r.preprocess_ms is not None and math.isfinite(r.preprocess_ms)
    ]
    decode_toks = sorted(float(r.decode_tokens) for r in kept)
    vis_toks = [
        float(r.num_visual_tokens)
        for r in kept
        if r.num_visual_tokens is not None
    ]

    mean_ms = _mean(totals)
    return {
        "count": len(totals),
        "warmup_excluded": warmup_excluded,
        "mean_ms": mean_ms,
        "p50_ms": _percentile(totals, 50.0),
        "p95_ms": _percentile(totals, 95.0),
        "p99_ms": _percentile(totals, 99.0),
        "min_ms": float(totals[0]) if totals else None,
        "max_ms": float(totals[-1]) if totals else None,
        "vision_prefill_ms": _mean(prefills),
        "vision_prefill_p50_ms": _percentile(prefills, 50.0),
        "vision_prefill_p95_ms": _percentile(prefills, 95.0),
        "decode_ms": _mean(decodes),
        "decode_p50_ms": _percentile(decodes, 50.0),
        "decode_p95_ms": _percentile(decodes, 95.0),
        "preprocess_ms": _mean(preprocs),
        "decode_tokens_mean": _mean(decode_toks),
        "decode_tokens_p50": _percentile(decode_toks, 50.0),
        "decode_tokens_p95": _percentile(decode_toks, 95.0),
        "decode_tokens_max": int(max(decode_toks)) if decode_toks else None,
        "num_visual_tokens_mean": _mean(vis_toks),
        "throughput_samples_per_sec": (1000.0 / mean_ms)
        if (mean_ms is not None and mean_ms > 0.0)
        else None,
    }


def evaluate_predictions(
    samples: Sequence[BenchmarkSample],
    predictions: Sequence[PredictionRecord],
    *,
    strict_coverage: bool = False,
    exclude_warmup_latency: bool = True,
) -> Dict[str, Any]:
    """Score predictions against benchmark ground truth and aggregate latency stats."""
    if not samples:
        raise ValueError("Cannot evaluate against an empty sample list.")

    benchmark = samples[0].benchmark
    pred_by_id: Dict[str, PredictionRecord] = {}
    duplicate_ids: List[str] = []
    for pred in predictions:
        if pred.sample_id in pred_by_id:
            duplicate_ids.append(pred.sample_id)
        pred_by_id[pred.sample_id] = pred
    if duplicate_ids:
        raise ValueError(
            f"Duplicate sample_ids in predictions ({len(duplicate_ids)}): {duplicate_ids[:5]}"
        )

    matched: List[Tuple[BenchmarkSample, PredictionRecord, bool]] = []
    missing_ids: List[str] = []
    for sample in samples:
        pred = pred_by_id.get(sample.sample_id)
        if pred is None:
            missing_ids.append(sample.sample_id)
            continue
        is_hit = score_sample(
            sample,
            pred.pred_point_norm,
            is_refusal=pred.is_refusal,
        )
        matched.append((sample, pred, is_hit))

    if strict_coverage and missing_ids:
        raise ValueError(
            f"Missing {len(missing_ids)}/{len(samples)} predictions (first 5: {missing_ids[:5]})"
        )

    matched_preds = [pred for _, pred, _ in matched]
    num_scored = len(matched)
    parse_fail_count = sum(1 for p in matched_preds if not p.parse_ok)
    refusal_pred_count = sum(
        1
        for p in matched_preds
        if p.is_refusal
        or (
            _is_valid_finite_point(p.pred_point_norm)
            and float(p.pred_point_norm[0]) < 0.0  # type: ignore[index]
            and float(p.pred_point_norm[1]) < 0.0  # type: ignore[index]
        )
    )

    if benchmark == "screenspot_pro":
        metrics = _aggregate_screenspot_pro_metrics(matched)
    elif benchmark in ("osworld_g", "osworld_g_r"):
        metrics = _aggregate_osworld_g_metrics(matched)
    else:
        raise ValueError(f"Unsupported benchmark: {benchmark!r}")

    methods = sorted({p.method for p in matched_preds})
    return {
        "benchmark": benchmark,
        "methods": methods,
        "num_benchmark_samples": len(samples),
        "num_predictions": len(predictions),
        "num_scored": num_scored,
        "num_missing": len(missing_ids),
        "is_full_benchmark": (len(missing_ids) == 0),
        "parse_fail_count": parse_fail_count,
        "parse_fail_rate": float(parse_fail_count / num_scored) if num_scored > 0 else 0.0,
        "refusal_pred_count": refusal_pred_count,
        "metrics": metrics,
        "latency": aggregate_latency(matched_preds, exclude_warmup=exclude_warmup_latency),
    }


def _aggregate_screenspot_pro_metrics(
    matched: Sequence[Tuple[BenchmarkSample, PredictionRecord, bool]],
) -> Dict[str, Any]:
    overall_c = overall_t = 0
    ui_counts: Dict[str, List[int]] = {u: [0, 0] for u in SCREENSPOT_PRO_UI_TYPES}
    group_counts: Dict[str, Dict[str, List[int]]] = {}
    platform_counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    app_counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0])

    for sample, _, is_hit in matched:
        hit = 1 if is_hit else 0
        overall_c += hit
        overall_t += 1

        ui = sample.ui_type or "unknown"
        if ui not in ui_counts:
            ui_counts[ui] = [0, 0]
        ui_counts[ui][0] += hit
        ui_counts[ui][1] += 1

        grp = sample.group or "unknown"
        if grp not in group_counts:
            group_counts[grp] = {
                "overall": [0, 0],
                "text": [0, 0],
                "icon": [0, 0],
            }
        group_counts[grp]["overall"][0] += hit
        group_counts[grp]["overall"][1] += 1
        if ui in ("text", "icon"):
            group_counts[grp][ui][0] += hit
            group_counts[grp][ui][1] += 1

        if sample.platform:
            platform_counts[sample.platform][0] += hit
            platform_counts[sample.platform][1] += 1
        if sample.application:
            app_counts[sample.application][0] += hit
            app_counts[sample.application][1] += 1

    ordered_groups = [g for g in SCREENSPOT_PRO_GROUPS if g in group_counts] + [
        g for g in sorted(group_counts.keys()) if g not in SCREENSPOT_PRO_GROUPS
    ]
    by_group: Dict[str, Dict[str, Any]] = {}
    group_accs: List[float] = []
    group_text_accs: List[float] = []
    group_icon_accs: List[float] = []
    for grp in ordered_groups:
        ov = _ratio_stat(*group_counts[grp]["overall"])
        tx = _ratio_stat(*group_counts[grp]["text"])
        ic = _ratio_stat(*group_counts[grp]["icon"])
        by_group[grp] = {"overall": ov, "text": tx, "icon": ic}
        if ov["total"] > 0:
            group_accs.append(ov["accuracy"])
        if tx["total"] > 0:
            group_text_accs.append(tx["accuracy"])
        if ic["total"] > 0:
            group_icon_accs.append(ic["accuracy"])

    return {
        "overall": _ratio_stat(overall_c, overall_t),
        "text": _ratio_stat(*ui_counts["text"]),
        "icon": _ratio_stat(*ui_counts["icon"]),
        "group_macro_avg": float(sum(group_accs) / len(group_accs)) if group_accs else 0.0,
        "group_macro_avg_text": (
            float(sum(group_text_accs) / len(group_text_accs)) if group_text_accs else 0.0
        ),
        "group_macro_avg_icon": (
            float(sum(group_icon_accs) / len(group_icon_accs)) if group_icon_accs else 0.0
        ),
        "by_group": by_group,
        "by_platform": {
            k: _ratio_stat(*v) for k, v in sorted(platform_counts.items())
        },
        "by_application": {
            k: _ratio_stat(*v) for k, v in sorted(app_counts.items())
        },
    }


def _aggregate_osworld_g_metrics(
    matched: Sequence[Tuple[BenchmarkSample, PredictionRecord, bool]],
) -> Dict[str, Any]:
    overall_c = overall_t = 0
    feasible_c = feasible_t = 0
    by_box: Dict[str, List[int]] = {
        "bbox": [0, 0],
        "polygon": [0, 0],
        "refusal": [0, 0],
    }
    by_bucket: Dict[str, List[int]] = {b: [0, 0] for b in OSWORLD_G_BUCKETS}

    for sample, _, is_hit in matched:
        hit = 1 if is_hit else 0
        overall_c += hit
        overall_t += 1

        by_box[sample.box_type][0] += hit
        by_box[sample.box_type][1] += 1
        if sample.box_type in ("bbox", "polygon"):
            feasible_c += hit
            feasible_t += 1

        buckets = sample.buckets
        if not buckets:
            buckets = ["unclassified"]
        for bname in buckets:
            if bname not in by_bucket:
                by_bucket[bname] = [0, 0]
            by_bucket[bname][0] += hit
            by_bucket[bname][1] += 1

    ordered_buckets = list(OSWORLD_G_BUCKETS) + [
        b for b in sorted(by_bucket.keys()) if b not in OSWORLD_G_BUCKETS
    ]
    return {
        "overall_564": _ratio_stat(overall_c, overall_t),
        "feasible_510": _ratio_stat(feasible_c, feasible_t),
        "bbox_470": _ratio_stat(*by_box["bbox"]),
        "polygon_40": _ratio_stat(*by_box["polygon"]),
        "refusal_54": _ratio_stat(*by_box["refusal"]),
        "buckets": {b: _ratio_stat(*by_bucket[b]) for b in ordered_buckets},
    }


# ---------------------------------------------------------------------------
# Standardized JSONL I/O & offline re-scoring
# ---------------------------------------------------------------------------


def write_predictions_jsonl(
    path: Union[str, Path],
    records: Iterable[PredictionRecord],
) -> None:
    """Write all `PredictionRecord` items to a JSONL file atomically (via temp file)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
    os.replace(tmp_path, out_path)


def append_prediction_jsonl(
    path: Union[str, Path],
    record: PredictionRecord,
) -> None:
    """Append a single `PredictionRecord` line and flush immediately (resume-safe)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        f.flush()


def read_predictions_jsonl(path: Union[str, Path]) -> List[PredictionRecord]:
    """Read `PredictionRecord` entries from a JSONL file (skipping blank lines)."""
    in_path = Path(path)
    records: List[PredictionRecord] = []
    if not in_path.is_file():
        return records
    with in_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON in {in_path} at line {line_no}: {exc}"
                ) from exc
            records.append(PredictionRecord.from_dict(payload))
    return records


def score_predictions_file(
    jsonl_path: Union[str, Path],
    benchmark: str,
    root_dir: Optional[Union[str, Path]] = None,
    *,
    strict_coverage: bool = False,
    exclude_warmup_latency: bool = True,
) -> Dict[str, Any]:
    """Load ground truth + prediction JSONL from disk and compute full official metrics."""
    samples = load_benchmark(benchmark, root_dir=root_dir)
    records = read_predictions_jsonl(jsonl_path)
    return evaluate_predictions(
        samples,
        records,
        strict_coverage=strict_coverage,
        exclude_warmup_latency=exclude_warmup_latency,
    )


def format_summary_report(summary: Dict[str, Any]) -> str:
    """Format an evaluation summary dict into a concise human-readable report."""
    lines: List[str] = []
    bench = summary["benchmark"]
    methods = ", ".join(summary.get("methods") or []) or "unknown"
    lines.append(
        f"=== Evaluation Summary: {bench} ({methods}) | "
        f"scored={summary['num_scored']}/{summary['num_benchmark_samples']} "
        f"| parse_fail={summary['parse_fail_count']} ({summary['parse_fail_rate']*100:.2f}%) ==="
    )
    m = summary["metrics"]
    if bench == "screenspot_pro":
        ov = m["overall"]
        tx = m["text"]
        ic = m["icon"]
        lines.append(
            f"  Overall: {ov['accuracy']*100:.2f}% ({ov['correct']}/{ov['total']}) | "
            f"Text: {tx['accuracy']*100:.2f}% ({tx['correct']}/{tx['total']}) | "
            f"Icon: {ic['accuracy']*100:.2f}% ({ic['correct']}/{ic['total']}) | "
            f"Group Macro-Avg: {m['group_macro_avg']*100:.2f}%"
        )
        for grp, stats in m["by_group"].items():
            gov = stats["overall"]
            gtx = stats["text"]
            gic = stats["icon"]
            lines.append(
                f"    {grp:10s}: {gov['accuracy']*100:6.2f}% ({gov['correct']:3d}/{gov['total']:3d}) | "
                f"text={gtx['accuracy']*100:6.2f}% | icon={gic['accuracy']*100:6.2f}%"
            )
    else:
        for key in ("overall_564", "feasible_510", "bbox_470", "polygon_40", "refusal_54"):
            st = m[key]
            lines.append(
                f"  {key:14s}: {st['accuracy']*100:6.2f}% ({st['correct']:3d}/{st['total']:3d})"
            )
        lines.append("  Official 5 Buckets:")
        for bname, st in m["buckets"].items():
            lines.append(
                f"    {bname:26s}: {st['accuracy']*100:6.2f}% ({st['correct']:3d}/{st['total']:3d})"
            )

    lat = summary["latency"]
    if lat["count"] > 0:
        lines.append(
            f"  Latency (n={lat['count']}, warmup_excl={lat['warmup_excluded']}): "
            f"mean={lat['mean_ms']:.1f}ms | p50={lat['p50_ms']:.1f}ms | p95={lat['p95_ms']:.1f}ms | "
            f"prefill={lat['vision_prefill_ms']:.1f}ms | decode={lat['decode_ms']:.1f}ms | "
            f"decode_tokens_mean={lat['decode_tokens_mean']:.2f}"
        )
    else:
        lines.append(
            f"  Latency: n=0 non-warmup samples (warmup_excl={lat['warmup_excluded']})"
        )
    return "\n".join(lines)

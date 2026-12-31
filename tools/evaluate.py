"""Evaluate a local SkyCUA service on a grounding benchmark."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from uuid import uuid4

from PIL import Image

from skycua.benchmarks import BenchmarkSample, load_benchmark, score_sample
from skycua.serving import ActRequest, HttpPolicy, ObservationFrame


EXPECTED = {"screenspot_v2": 1272, "screenspot_pro": 1581, "osworld_g": 564, "osworld_g_r": 564}


def screenspot_v2(root):
    for split in ("desktop", "mobile", "web"):
        path = root / f"screenspot_{split}_v2.json"
        for i, row in enumerate(json.loads(path.read_text(encoding="utf-8"))):
            image = root / "screenspotv2_image" / row["img_filename"]
            with Image.open(image) as source:
                size = source.size
            x, y, a, b = map(float, row["bbox"])
            fmt = row.get("bbox_format", "xywh")
            if fmt == "xywh":
                a, b = x + a, y + b
            elif fmt != "xyxy":
                raise ValueError(f"Unknown box format {fmt}")
            yield BenchmarkSample(str(row.get("id", f"{path.stem}:{i}")), "screenspot_v2",
                                  str(image), size, row["instruction"], "bbox", [x, y, a, b])


def dataset(name, root):
    rows = list(screenspot_v2(root)) if name == "screenspot_v2" else load_benchmark(name, root)
    ids = {s.sample_id for s in rows}
    if len(ids) != len(rows) or len(rows) != EXPECTED[name]:
        raise ValueError(f"Expected {EXPECTED[name]} distinct samples, got {len(ids)} IDs in {len(rows)} rows")
    for s in rows:
        if not Path(s.image_path).is_file():
            raise FileNotFoundError(s.image_path)
    return rows


def predict(client, sample):
    data = BytesIO()
    with Image.open(sample.image_path) as source:
        image = source.convert("RGB")
        if image.width * image.height > 16_777_216:
            image.thumbnail((4096, 4096))
        image.save(data, format="PNG")
    frame = ObservationFrame(*image.size, data=data.getvalue())
    result = client.act(ActRequest(sample.instruction, "grounding", frame, mode="skycua_fast",
                                   request_id=uuid4().hex))
    if result.status != "ok":
        raise RuntimeError(f"{sample.sample_id} failed: {result.failure_kind}")
    refused = result.plan.terminal == "grounding_refusal"
    point = result.plan.actions[0].point if result.plan.actions else None
    return dict(id=sample.sample_id, point=point, refusal=refused,
                correct=score_sample(sample, point, is_refusal=refused))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=EXPECTED)
    parser.add_argument("root", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, help="Write individual predictions to a new JSONL file")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    rows = dataset(args.benchmark, args.root)
    with HttpPolicy(args.endpoint) as client:
        predictions = [predict(client, s) for s in rows[:args.limit]]
    if args.output:
        with args.output.open("x", encoding="utf-8") as output:
            for pred in predictions:
                print(json.dumps(pred), file=output)
    correct = sum(p["correct"] for p in predictions)
    n = len(predictions)
    print(json.dumps(dict(benchmark=args.benchmark, count=n, total=len(rows), partial=n < len(rows),
                          correct=correct, accuracy=correct / n)))


if __name__ == "__main__":
    main()

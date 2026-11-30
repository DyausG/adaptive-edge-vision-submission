"""Score visible JAAD pedestrian boxes on sparse, freshly inferred video frames."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile


def _annotations(archive, clip):
    member = next((name for name in archive.namelist()
                   if name.endswith(f"/annotations/{clip}.xml")), None)
    if member is None:
        raise ValueError(f"No JAAD box annotations for {clip}.")
    tree = ElementTree.fromstring(archive.read(member))
    size = tree.find(".//original_size")
    if size is None:
        raise ValueError("JAAD XML is missing original frame dimensions.")
    width, height = int(size.findtext("width")), int(size.findtext("height"))
    boxes = defaultdict(list)
    for track in tree.findall("track"):
        if track.get("label") not in ("ped", "pedestrian"):
            continue
        for frame in track.findall("box"):
            if frame.get("outside") == "1":
                continue
            normalized = tuple(float(frame.attrib[key]) / extent for key, extent in (
                ("xtl", width), ("ytl", height), ("xbr", width), ("ybr", height),
            ))
            boxes[int(frame.attrib["frame"])].append(normalized)
    return boxes


def _iou(a, b):
    left, top, right, bottom = a
    x1, y1, x2, y2 = b
    overlap = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
    union = (right - left) * (bottom - top) + (x2 - x1) * (y2 - y1) - overlap
    return overlap / union if union > 0 else 0


def _match(predicted, truth, threshold):
    candidate = sorted(
        ((value, pi, ti) for pi, box in enumerate(predicted) for ti, reference in enumerate(truth)
         if (value := _iou(box, reference)) >= threshold),
        reverse=True,
    )
    seen_prediction, seen_truth = set(), set()
    for _, pi, ti in candidate:
        if pi not in seen_prediction and ti not in seen_truth:
            seen_prediction.add(pi)
            seen_truth.add(ti)
    return len(seen_prediction), len(predicted) - len(seen_prediction), len(truth) - len(seen_truth)


def _measure(run, archive, stride):
    result = json.loads(run.read_text(encoding="utf-8"))
    clip = Path(result["source"]).stem
    annotations = _annotations(archive, clip)
    values = []
    for frame_index in range(0, len(result["frames"]), stride):
        frame = result["frames"][frame_index]
        nominal = frame_index / result["source_fps"]
        if abs(nominal - frame["t"]) > 0.75 / result["source_fps"]:
            raise ValueError(f"{clip} has timestamps inconsistent with its JAAD frame indices.")
        overlay = result["overlays"].get(str(frame_index))
        if not frame["fresh"] or overlay is None:
            continue
        predicted = [item["box"] for item in overlay["detections"] if item["label"] == "person"]
        values.append(_match(predicted, annotations[frame_index], 0.50))
    if not values:
        raise ValueError(f"No fresh frames were available for {clip}. Use analyze --preview.")
    return {"clip": clip, "frames": len(values), **dict(zip(("tp", "fp", "fn"), map(sum, zip(*values))))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--annotations", type=Path, default=Path("assets/jaad-annotations.zip"))
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--output", type=Path, default=Path("evidence/jaad-detection.json"))
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    with ZipFile(args.annotations) as archive:
        clips = [_measure(path, archive, args.stride) for path in args.runs]
    totals = {key: sum(clip[key] for clip in clips) for key in ("frames", "tp", "fp", "fn")}
    tp, fp, fn = (totals[key] for key in ("tp", "fp", "fn"))
    report = {"iou": 0.50, "frame_stride": args.stride, "clips": clips, **totals,
              "precision": round(tp / (tp + fp), 3) if tp + fp else None,
              "recall": round(tp / (tp + fn), 3) if tp + fn else None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

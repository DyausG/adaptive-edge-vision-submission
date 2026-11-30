import csv
import json
import platform
from statistics import median

from .config import ROOT
from .media import video_frames
from .perception import Models
from .pipeline import MODES, _write_json, analyze, collect_events, write_results


def _overlap(first, second):
    return max(0.0, min(first[1], second[1]) - max(first[0], second[0]))


def _union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1] + 1e-9:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _validate(label):
    regions = sorted((start, end) for field in ("positive", "clear") for start, end in label[field])
    if label.get("timing_only") and not regions:
        return
    if not regions or any(not 0 <= start < end <= label["duration"] for start, end in regions):
        raise ValueError(f"Invalid intervals for {label['video']}.")
    if any(first[1] > second[0] for first, second in zip(regions, regions[1:])):
        raise ValueError(f"Overlapping reference intervals for {label['video']}.")


def score_events(result, label, field):
    frames = result["frames"]
    duration = min(result["duration"], label["duration"])
    truth = [(start, min(end, duration)) for start, end in label["positive"] if start < duration]
    clear = [(start, min(end, duration)) for start, end in label["clear"] if start < duration]
    scored = []
    for event in collect_events(frames, field=field, end_time=duration):
        for low, high in _union(truth + clear):
            start, end = max(event["start"], low), min(event["end"], high)
            if start < end:
                scored.append((start, end, event["start"]))
    candidates = [
        (overlap, expected_index, prediction_index)
        for expected_index, expected in enumerate(truth)
        for prediction_index, predicted in enumerate(scored)
        if (overlap := _overlap(expected, predicted)) > 0
    ]
    matches = {}
    used = set()
    for _, expected_index, prediction_index in sorted(candidates, key=lambda item: (-item[0], *item[1:])):
        if expected_index not in matches and prediction_index not in used:
            delay = scored[prediction_index][2] - truth[expected_index][0]
            matches[expected_index] = round(delay * 1000, 1)
            used.add(prediction_index)
    coverage = sum(end - start for start, end in _union(truth + clear))
    unknown = 0.0
    clear_transitions = 0
    for index, row in enumerate(frames):
        start = row["t"]
        end = frames[index + 1]["t"] if index + 1 < len(frames) else duration
        if row[field] == "UNKNOWN":
            unknown += sum(_overlap((start, end), region) for region in truth + clear)
        if index and row[field] != frames[index - 1][field]:
            previous = frames[index - 1]["t"]
            clear_transitions += any(lo <= previous < start < hi for lo, hi in clear)
    return {
        "tp": len(matches),
        "fp": len(scored) - len(matches),
        "fn": len(truth) - len(matches),
        "matches_ms": matches,
        "unknown_seconds": round(unknown, 4),
        "scored_seconds": round(coverage, 4),
        "clear_seconds": round(sum(end - start for start, end in clear), 4),
        "clear_state_changes": clear_transitions,
    }


def _aggregate_quality(clips):
    def total(name):
        return sum(clip[name] for clip in clips)

    tp, fp, fn = (total(field) for field in ("tp", "fp", "fn"))
    scored, clear = (total(field) for field in ("scored_seconds", "clear_seconds"))
    onset = [delay for clip in clips for delay in clip["matches_ms"].values()]
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "false_alerts_per_min": round(fp / scored * 60, 2) if scored else None,
        "median_onset_ms": median(onset) if onset else None,
        "unknown_pct": round(total("unknown_seconds") / scored * 100, 2) if scored else None,
        "clear_state_changes_per_min": round(total("clear_state_changes") / clear * 60, 2) if clear else None,
        "scored_seconds": round(scored, 4),
    }


def _timing_summary(trials):
    summary = {}
    for mode in ("yolop_only", *MODES):
        selected = [trial for trial in trials if trial["mode"] == mode]
        if not selected:
            continue
        metrics = [trial["metrics"] for trial in selected]
        keys = ("pipeline_fps", "peak_rss_mib", "cpu_core_equivalents")
        summary[mode] = {
            **{key: round(median(item[key] for item in metrics), 3) for key in keys},
            "calls": sum(item["calls"] for item in metrics),
            "model_calls_per_source_second": round(
                sum(item["calls"] for item in metrics) / sum(item["duration"] for item in selected), 3
            ),
            "model_p50_ms": round(median(item["model_ms"]["p50"] for item in metrics), 3),
            "model_p95_ms": round(median(item["model_ms"]["p95"] for item in metrics), 3),
            "decision_p50_ms": round(median(item["decode_to_decision_ms"]["p50"] for item in metrics), 3),
            "decision_p95_ms": round(median(item["decode_to_decision_ms"]["p95"] for item in metrics), 3),
            "clip_runs": len(metrics),
        }
    return summary


def evaluate(args, settings, models, model_paths):
    label_document = json.loads(args.labels.read_text(encoding="utf-8"))
    labels = label_document["clips"]
    if not labels:
        raise ValueError("No clips were declared in the pilot labels.")
    for label in labels:
        _validate(label)
    assets = ROOT / "assets"
    videos = [assets / label["video"] for label in labels]
    for video in videos:
        if not video.is_file():
            raise FileNotFoundError(f"Missing evaluation clip {video.name}.")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "pilot-labels.json").open("w", encoding="utf-8") as stream:
        json.dump(label_document, stream, indent=2)
    frames = video_frames(videos[0], labels[0]["duration"])
    try:
        for _, (_, image, _, _) in zip(range(args.warmup), frames):
            models.infer(image)
    finally:
        frames.close()

    quality = {name: {} for name in ("box", "instant", *MODES)}
    trials = []
    for repeat in range(args.repeats):
        modes = MODES[repeat % len(MODES):] + MODES[:repeat % len(MODES)]
        for video, label in zip(videos, labels):
            for mode in modes:
                print(f"Trial {repeat + 1}/{args.repeats} {video.name} {mode}", flush=True)
                ablation = mode == "full" and repeat == 0
                result = analyze(video, models, settings, mode, label["duration"], ablation=ablation)
                directory = args.output / f"trial-{repeat + 1}" / video.stem / mode
                write_results(result, directory, model_paths, args.backend, args.size, args.threads)
                trials.append({"clip": video.name, "mode": mode, "repeat": repeat + 1,
                               "duration": result["duration"], "metrics": result["metrics"]})
                if repeat == 0 and not label.get("timing_only"):
                    quality[mode][video.name] = score_events(result, label, "advisory")
                if ablation and not label.get("timing_only"):
                    quality["box"][video.name] = score_events(result, label, "box_advisory")
                    quality["instant"][video.name] = score_events(result, label, "fused_advisory")

    if not args.vehicle_only:
        baseline = Models(assets, backend=args.backend, size=args.size, threads=args.threads, auxiliary=False,
                          confidence=settings.detection_confidence, nms_iou=settings.nms_iou)
        for video, label in zip(videos, labels):
            print(f"Upstream perception {video.name}", flush=True)
            result = analyze(video, baseline, settings, "full", label["duration"])
            directory = args.output / "upstream" / video.stem
            write_results(result, directory, model_paths[:1], args.backend, args.size, args.threads)
            trials.append({"clip": video.name, "mode": "yolop_only", "repeat": 1,
                           "duration": result["duration"], "metrics": result["metrics"]})
        if args.backend == "cuda":
            baseline.finish_profiles()

    timing = _timing_summary(trials)
    aggregate = {name: _aggregate_quality(mode.values()) for name, mode in quality.items()}
    retained = True
    onset_deltas = []
    for clip, reference in quality["full"].items():
        adaptive = quality["adaptive"][clip]["matches_ms"]
        for event, reference_ms in reference["matches_ms"].items():
            if event not in adaptive:
                retained = False
            else:
                onset_deltas.append(adaptive[event] - reference_ms)
    savings = 1 - timing["adaptive"]["calls"] / timing["full"]["calls"]
    median_delta = median(onset_deltas) if onset_deltas else None
    default = ("adaptive" if savings >= 0.25 and retained and median_delta is not None and median_delta <= 250
               else "full")
    report = {
        "backend": args.backend, "model_size": args.size, "threads": args.threads,
        "platform": platform.platform(), "repeats": args.repeats, "warmup": args.warmup,
        "clips": labels, "timing": timing, "quality": aggregate, "per_clip": quality,
        "adaptive_gate": {"call_reduction_pct": round(savings * 100, 2),
                          "retained_full_rate_events": retained,
                          "paired_events": len(onset_deltas), "median_added_onset_ms": median_delta,
                          "recommended_mode": default},
    }
    if args.backend == "cuda":
        report["profiles"] = models.finish_profiles()
    _write_json(args.output / "summary.json", report)
    _write_json(args.output / "trials.json", trials)
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        keys = list(next(iter(timing.values())))
        writer = csv.DictWriter(stream, fieldnames=["mode", *keys])
        writer.writeheader()
        writer.writerows({"mode": name, **item} for name, item in timing.items())
    print(json.dumps(report["adaptive_gate"], indent=2))

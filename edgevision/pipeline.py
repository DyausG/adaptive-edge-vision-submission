import csv
import hashlib
import json
from dataclasses import asdict
from time import perf_counter

import cv2
import numpy as np
import psutil

from .fusion import DecisionEngine, Signal, assess, build_corridor, fixed_corridor, instant
from .media import PreviewWriter, video_frames


MODES = ("full", "fixed", "adaptive")
ALERTS = {"CAUTION", "STOP"}


class Cadence:
    def __init__(self, mode, settings):
        if mode not in MODES:
            raise ValueError(f"Unknown inference mode {mode}.")
        self.mode, self.settings = mode, settings
        self.last_timestamp = None
        self.last_thumbnail = None
        self.previous_thumbnail = None

    def schedule(self, image, timestamp, engine):
        small = cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA)
        thumbnail = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        cut = (self.previous_thumbnail is not None and
               cv2.absdiff(thumbnail, self.previous_thumbnail).mean() >= self.settings.cut_difference)
        self.previous_thumbnail = thumbnail
        reason = self._reason(thumbnail, timestamp, engine, cut)
        if reason != "held":
            self.last_thumbnail, self.last_timestamp = thumbnail, timestamp
        return reason, cut

    def _reason(self, thumbnail, timestamp, engine, cut):
        if self.last_timestamp is None:
            return "first frame"
        if cut:
            return "scene cut"
        if self.mode == "full":
            return "full rate"
        age = timestamp - self.last_timestamp + 1e-9
        if self.mode == "fixed":
            return "fixed interval" if age >= self.settings.fixed_interval else "held"
        if age > self.settings.evidence_ttl:
            return "expired evidence"
        if cv2.absdiff(thumbnail, self.last_thumbnail).mean() >= self.settings.motion_difference:
            return "scene motion"
        if engine.state in ("UNKNOWN", "STOP") or (
            engine.signal is not None and engine.signal.score >= self.settings.caution_score
        ):
            return "refresh hazard or uncertainty"
        interval = self.settings.clear_interval if engine.state == "PROCEED" else self.settings.fixed_interval
        return "adaptive interval" if age >= interval else "held"


def _contours(mask, minimum_area):
    size = (320, 180)
    reduced = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= 0.16
    contours, _ = cv2.findContours(reduced.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return [
        (cv2.approxPolyDP(contour, 0.9, True).reshape(-1, 2) / np.array(size)).round(4).tolist()
        for contour in contours if cv2.contourArea(contour) >= minimum_area
    ]


def collect_events(frames, field="advisory", states=ALERTS, end_time=None):
    events, event = [], None
    if end_time is None:
        end_time = frames[-1]["t"] if frames else 0
    for row in frames:
        state = row[field]
        if state in states:
            if event is None:
                event = {"start": row["t"], "end": row["t"], "state": state,
                         "reason": row.get("reason", ""), "peak_score": row.get("score", 0)}
            if state == "STOP" and event["state"] != "STOP":
                event["state"], event["reason"] = state, row.get("reason", "")
            event["peak_score"] = max(event["peak_score"], row.get("score", 0))
        elif event is not None:
            event["end"] = row["t"]
            events.append(event)
            event = None
    if event is not None:
        event["end"] = end_time
        events.append(event)
    return events


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _percentiles(values):
    return {f"p{value}": round(float(np.percentile(values, value)), 3) if values else None
            for value in (50, 95)}


def analyze(video, models, settings, mode, limit, *, preview=None, progress=None,
            ablation=False, display=False):
    if ablation and mode != "full":
        raise ValueError("The frame-level ablations require full-rate inference.")
    cadence = Cadence(mode, settings)
    engine = DecisionEngine(settings)
    reference = fixed_corridor() if ablation else None
    rows, layers = [], {}
    model_times, decision_times, decode_times, perception_times = [], [], [], []
    process = psutil.Process()
    initial_cpu = process.cpu_times()
    peak_rss = process.memory_info().rss
    total_work = 0.0
    times = []
    width = height = 0
    wall_start = perf_counter()
    writer = PreviewWriter(preview)
    with writer:
        for index, (timestamp, image, decode_ms, fps) in enumerate(video_frames(video, limit)):
            if index == 0:
                height, width = image.shape[:2]
            processing_start = perf_counter()
            reason, cut = cadence.schedule(image, timestamp, engine)
            if cut:
                engine.reset()
            fresh = reason != "held"
            timings = {}
            if fresh:
                perception = models.infer(image, timings)
                corridor = build_corridor(perception, settings)
                signal = assess(perception.detections, corridor, settings)
                engine.observe(signal, timestamp)
                model_times.append(timings["model_ms"])
                perception_times.append(timings["perception_ms"])
            else:
                engine.hold(timestamp)
            decision_ms = decode_ms + (perf_counter() - processing_start) * 1000
            decode_times.append(decode_ms)
            decision_times.append(decision_ms)
            total_work += decision_ms
            times.append(timestamp)
            signal = engine.signal or Signal("unavailable")
            row = {
                "t": round(timestamp, 6),
                "source_t": round(engine.last_fresh, 6) if engine.last_fresh is not None else None,
                "age_ms": round((timestamp - engine.last_fresh) * 1000, 2)
                if engine.last_fresh is not None else None,
                "fresh": fresh,
                "schedule": reason,
                "advisory": engine.state,
                "reason": engine.reason,
                "corridor": signal.corridor,
                "lane_approach": engine.lane_approach,
                "lane_offset": round(signal.lane_offset, 3) if signal.lane_offset is not None else None,
                "label": signal.label,
                "score": round(signal.score, 3),
                "overlap": round(signal.overlap, 3),
                "near": round(signal.near, 3),
                "confidence": round(signal.confidence, 3),
                "hazard_box": signal.box,
                "model_ms": round(timings["model_ms"], 3) if fresh else None,
                "decision_ms": round(decision_ms, 3),
            }
            if ablation:
                row["box_advisory"] = instant(assess(perception.detections, reference, settings), settings)
                row["fused_advisory"] = instant(signal, settings)
            if display and fresh:
                layers[str(index)] = {
                    "road": _contours(perception.road, 12),
                    "lanes": _contours(perception.lanes, 2),
                    "corridor": corridor.outline,
                    "detections": [asdict(item) for item in perception.detections],
                }
            row["overlay"] = len(rows) if fresh else (rows[-1]["overlay"] if rows else None)
            if engine.last_fresh is None:
                row["overlay"] = None
            rows.append(row)
            if preview is not None:
                writer.write(image, timestamp, fps)
            if index % 10 == 0:
                peak_rss = max(peak_rss, process.memory_info().rss)
                if progress is not None:
                    progress(index + 1, timestamp)
    wall_seconds = perf_counter() - wall_start
    if not rows:
        raise ValueError("The selected video contains no decodable frames.")
    peak_rss = max(peak_rss, process.memory_info().rss)
    period = float(np.median(np.diff(times))) if len(times) > 1 else 1 / fps
    duration = round(min(limit, times[-1] + period), 6)
    final_cpu = process.cpu_times()
    cpu_seconds = final_cpu.user + final_cpu.system - initial_cpu.user - initial_cpu.system
    metrics = {
        "frames": len(rows),
        "calls": len(model_times),
        "model_calls_per_source_second": round(len(model_times) / duration, 3),
        "pipeline_fps": round(len(rows) / (total_work / 1000), 3),
        "decode_ms": _percentiles(decode_times),
        "model_ms": _percentiles(model_times),
        "perception_ms": _percentiles(perception_times),
        "decode_to_decision_ms": _percentiles(decision_times),
        "peak_rss_mib": round(peak_rss / 2**20, 2),
        "cpu_core_equivalents": round(cpu_seconds / wall_seconds, 3),
        "wall_seconds": round(wall_seconds, 3),
    }
    return {
        "source": video.name,
        "source_sha256": _file_hash(video),
        "mode": mode,
        "duration": duration,
        "source_fps": round(1 / period, 3),
        "dimensions": [width, height],
        "settings": asdict(settings),
        "metrics": metrics,
        "events": collect_events(rows, end_time=duration),
        "frames": rows,
        "overlays": layers,
    }


def write_results(result, directory, model_paths, backend, size, threads):
    directory.mkdir(parents=True, exist_ok=True)
    result["backend"], result["model_size"], result["threads"] = backend, size, threads
    result["model_sha256"] = {path.name: _file_hash(path) for path in model_paths}
    _write_json(directory / "result.json", result)
    fields = [name for name in result["frames"][0] if name != "hazard_box"]
    with (directory / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        table.writeheader()
        table.writerows(result["frames"])
    with (directory / "events.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=["start", "end", "state", "reason", "peak_score"])
        table.writeheader()
        table.writerows(result["events"])


def _write_json(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)

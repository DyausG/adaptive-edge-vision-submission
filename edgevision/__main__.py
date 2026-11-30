import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from .config import ROOT, Settings
from .media import video_frames
from .perception import Models
from .pipeline import MODES, analyze, write_results


def build_models(args, settings):
    return Models(ROOT / "assets", backend=args.backend, size=args.size, threads=args.threads,
                  auxiliary=not args.vehicle_only, confidence=settings.detection_confidence,
                  nms_iou=settings.nms_iou)


def model_paths(args):
    paths = [ROOT / "assets" / f"yolop-{args.size}-{args.size}.onnx"]
    if not args.vehicle_only:
        paths.append(ROOT / "assets" / "yolox_nano.onnx")
    return paths


def smoke(args):
    from collections import Counter

    models = build_models(args, Settings.load(args.config))
    labels = Counter()
    samples = []
    for index, (timestamp, image, _, _) in enumerate(video_frames(args.video, args.seconds)):
        timings = {}
        result = models.infer(image, timings)
        labels.update(item.label for item in result.detections)
        samples.append({
            "seconds": round(timestamp, 4),
            "objects": len(result.detections),
            "road_pixels": int(result.road.sum()),
            "lane_pixels": int(result.lanes.sum()),
            **timings,
        })
        if not index:
            overlay = image.copy()
            overlay[result.road != 0] = (134, 172, 24)
            overlay[result.lanes != 0] = (40, 200, 255)
            overlay = cv2.addWeighted(image, 0.65, overlay, 0.35, 0)
            height, width = image.shape[:2]
            for item in result.detections:
                x1, y1, x2, y2 = item.box
                cv2.rectangle(overlay, (int(width * x1), int(height * y1)),
                              (int(width * x2), int(height * y2)), (255, 170, 50), 2)
            args.output.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.output / "first-frame.jpg"), overlay)
        if len(samples) >= args.frames:
            break
    if not samples or not any(row["road_pixels"] for row in samples) or not any(
        row["lane_pixels"] for row in samples
    ):
        raise RuntimeError("The smoke clip did not produce frame, lane and road evidence.")
    report = {"backend": args.backend, "source": args.video.name, "labels": dict(labels), "frames": samples}
    if args.backend == "cuda":
        report["profiles"] = models.finish_profiles()
    (args.output / "smoke.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**report, "frames": len(samples)}, indent=2))
    if args.require_person and labels["person"] == 0:
        raise RuntimeError("The smoke clip did not yield a pedestrian detection.")


def run_video(args):
    settings = Settings.load(args.config)
    models = build_models(args, settings)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temporary:
        staging = Path(temporary)
        preview = staging / "preview.mp4" if args.preview else None
        result = analyze(args.video, models, settings, args.mode, args.seconds, preview=preview,
                         display=args.preview, ablation=args.ablation)
        if args.backend == "cuda":
            result["profiles"] = models.finish_profiles()
        write_results(result, staging, model_paths(args), args.backend, args.size, args.threads)
        if preview is not None:
            preview.replace(args.output / preview.name)
        else:
            (args.output / "preview.mp4").unlink(missing_ok=True)
        for name in ("frames.csv", "events.csv", "result.json"):
            (staging / name).replace(args.output / name)
    print(json.dumps({"output": str(args.output), "events": len(result["events"]),
                      **result["metrics"]}, indent=2))


def benchmark(args):
    from .evaluation import evaluate

    settings = Settings.load(args.config)
    evaluate(args, settings, build_models(args, settings), model_paths(args))


def serve(args):
    from .webapp import create_app

    app = create_app()
    app.run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)


def inference_options(parser):
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--size", type=int, choices=(320, 640), default=640)
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--vehicle-only", action="store_true")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")


def main():
    parser = argparse.ArgumentParser(description="Offline driving-footage perception")
    commands = parser.add_subparsers(dest="command", required=True)
    baseline = commands.add_parser("smoke", help="Run the real perception models on a short clip")
    baseline.add_argument("video", type=Path)
    baseline.add_argument("--seconds", type=float, default=5)
    baseline.add_argument("--frames", type=int, default=24)
    baseline.add_argument("--output", type=Path, default=ROOT / "runs" / "smoke")
    inference_options(baseline)
    baseline.add_argument("--require-person", action="store_true")
    baseline.set_defaults(run=smoke)
    video = commands.add_parser("analyze", help="Compute timestamped perception and advisories")
    video.add_argument("video", type=Path)
    video.add_argument("--seconds", type=float, default=30)
    video.add_argument("--mode", choices=MODES, default="full")
    video.add_argument("--output", type=Path, default=ROOT / "runs" / "analysis")
    video.add_argument("--preview", action="store_true")
    video.add_argument("--ablation", action="store_true")
    inference_options(video)
    video.set_defaults(run=run_video)
    evaluation = commands.add_parser("evaluate", help="Run controlled timing and hazard comparisons")
    evaluation.add_argument("--labels", type=Path, default=ROOT / "pilot.json")
    evaluation.add_argument("--output", type=Path, default=ROOT / "runs" / "evaluation")
    evaluation.add_argument("--repeats", type=int, choices=range(1, 11), default=3)
    evaluation.add_argument("--warmup", type=int, choices=range(1, 101), default=20)
    inference_options(evaluation)
    evaluation.set_defaults(run=benchmark)
    web = commands.add_parser("serve", help="Launch the local browser demo")
    web.add_argument("--port", type=int, default=5050)
    web.set_defaults(run=serve)
    args = parser.parse_args()
    if hasattr(args, "seconds") and not 0 < args.seconds <= 300:
        parser.error("--seconds must be greater than zero and at most 300")
    cv2.setNumThreads(1)
    args.run(args)


if __name__ == "__main__":
    main()


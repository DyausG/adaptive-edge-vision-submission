import json
import re
import threading
from pathlib import Path
from uuid import uuid4

from flask import Flask, abort, jsonify, render_template, request, send_from_directory, url_for
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from .config import ROOT, Settings
from .perception import Models
from .pipeline import MODES, _write_json, analyze, write_results


UPLOAD_BYTES = 100 * 1024 * 1024
ANALYSIS_LIMIT = 30.0
EXPORTS = {"preview.mp4", "result.json", "frames.csv", "events.csv"}


def create_app(root=ROOT):
    root = Path(root)
    assets, runs = root / "assets", root / "runs"
    app = Flask(__name__, template_folder=str(ROOT / "ui"), static_folder=str(ROOT / "ui" / "static"))
    app.config.update(MAX_CONTENT_LENGTH=UPLOAD_BYTES + 1024 * 1024,
                      TRUSTED_HOSTS=["127.0.0.1", "localhost"])
    settings = Settings.load(root / "config.json")
    examples = json.loads((root / "examples.json").read_text(encoding="utf-8"))
    guard = threading.Lock()
    active_job = None
    jobs = {}
    models = None

    def run_links(folder_type, key):
        return {filename: url_for("artifact", folder_type=folder_type, key=key, filename=filename)
                for filename in EXPORTS}

    def benchmark_dir():
        for candidate in (runs / "evaluation", root / "evidence" / "evaluation"):
            if (candidate / "summary.json").is_file():
                return candidate
        return None

    def gallery_dir(key):
        for candidate in (runs / "gallery" / key, root / "evidence" / "gallery" / key):
            if all((candidate / name).is_file() for name in EXPORTS):
                return candidate
        return None

    def monitor(job_id, path, directory, label, mode, uploaded):
        nonlocal active_job, models

        def progress(index, time):
            with guard:
                jobs[job_id].update(frames=index, video_time=round(time, 2), stage="Analyzing video")

        try:
            if models is None:
                models = Models(assets, threads=4, confidence=settings.detection_confidence,
                                nms_iou=settings.nms_iou)
            result = analyze(path, models, settings, mode, ANALYSIS_LIMIT,
                             preview=directory / "preview.mp4", display=True, progress=progress)
            result["display_name"] = label
            write_results(result, directory, [assets / "yolop-640-640.onnx", assets / "yolox_nano.onnx"],
                          "cpu", 640, 4)
            _write_json(directory / "job.json", {"status": "complete", "display_name": label})
            with guard:
                jobs[job_id].update(status="complete", display_name=label)
        except Exception as exc:
            message = str(exc)
            with guard:
                jobs[job_id].update(status="failed", error=message)
            app.logger.exception("Analysis %s failed", job_id)
        finally:
            try:
                if uploaded:
                    path.unlink(missing_ok=True)
            finally:
                with guard:
                    active_job = None

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/examples")
    def catalog():
        records = []
        for key, item in examples.items():
            if (assets / item["file"]).is_file():
                links = run_links("gallery", key) if gallery_dir(key) is not None else None
                records.append({"id": key, "title": item["title"], "detail": item["detail"], "saved": links})
        default = "full"
        directory = benchmark_dir()
        if directory is not None:
            report = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            default = report["adaptive_gate"]["recommended_mode"]
        return jsonify(examples=records, default_mode=default, max_seconds=ANALYSIS_LIMIT)

    @app.post("/api/jobs")
    def submit():
        nonlocal active_job
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            abort(403)
        mode = request.form.get("mode", "full")
        if mode not in MODES:
            return jsonify(error="Choose Full rate, Fixed interval, or Adaptive."), 400
        example = request.form.get("example")
        upload = request.files.get("video")
        if bool(example) == bool(upload):
            return jsonify(error="Choose one example or upload one video."), 400
        if example and example not in examples:
            return jsonify(error="The selected example is unavailable."), 404

        with guard:
            if active_job is not None:
                return jsonify(error="Another analysis is running. Try again when it finishes."), 409
            job_id = uuid4().hex
            active_job = job_id
            jobs[job_id] = {"status": "running", "stage": "Loading video and models", "frames": 0, "video_time": 0}
        directory = runs / "jobs" / job_id
        try:
            directory.mkdir(parents=True)
            if upload:
                filename = secure_filename(upload.filename or "") or "uploaded-video"
                video_path, label = directory / ("input-" + filename), filename
                upload.save(video_path)
                if not 0 < video_path.stat().st_size <= UPLOAD_BYTES:
                    video_path.unlink(missing_ok=True)
                    raise ValueError("Choose a non-empty video no larger than 100 MB.")
            else:
                item = examples[example]
                video_path, label = assets / item["file"], item["title"]
                if not video_path.is_file():
                    raise FileNotFoundError("The example file is missing.")
            worker = threading.Thread(target=monitor, name=f"analysis-{job_id[:8]}", daemon=True,
                                      args=(job_id, video_path, directory, label, mode, bool(upload)))
            worker.start()
        except (OSError, ValueError) as exc:
            with guard:
                active_job = None
                jobs[job_id].update(status="failed", error=str(exc))
            return jsonify(error=str(exc)), 400
        return jsonify(id=job_id, status_url=url_for("job_status", job_id=job_id)), 202

    @app.get("/api/jobs/<job_id>")
    def job_status(job_id):
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            abort(404)
        with guard:
            entry = dict(jobs.get(job_id, {}))
        if not entry:
            path = runs / "jobs" / job_id / "job.json"
            if not path.is_file():
                abort(404)
            entry = json.loads(path.read_text(encoding="utf-8"))
        if entry["status"] == "complete":
            entry["files"] = run_links("jobs", job_id)
        return jsonify(entry)

    @app.get("/files/<folder_type>/<key>/<filename>")
    def artifact(folder_type, key, filename):
        if filename not in EXPORTS:
            abort(404)
        if folder_type == "jobs":
            if not re.fullmatch(r"[0-9a-f]{32}", key) or not (runs / "jobs" / key / "job.json").is_file():
                abort(404)
            directory = runs / "jobs" / key
        elif folder_type != "gallery" or key not in examples:
            abort(404)
        else:
            directory = gallery_dir(key)
            if directory is None:
                abort(404)
        return send_from_directory(directory, filename, conditional=True,
                                   as_attachment=filename.endswith(".csv"))

    @app.get("/api/evaluation/<name>")
    def evaluation(name):
        if name not in ("summary.json", "summary.csv", "trials.json"):
            abort(404)
        directory = benchmark_dir()
        if directory is None:
            return jsonify(error="No completed benchmark is available."), 404
        return send_from_directory(directory, name, as_attachment=name.endswith(".csv"))

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify(error="The video exceeds the 100 MB upload limit."), 413

    return app

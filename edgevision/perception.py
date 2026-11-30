import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np
import onnxruntime as ort


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]
    source: str


@dataclass
class Perception:
    detections: list[Detection]
    road: np.ndarray
    lanes: np.ndarray


def _session(path, backend, threads):
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint {path.name}. Run the asset setup first.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.enable_profiling = backend == "cuda"
    if backend == "cuda":
        profiles = path.parent.parent / "runs" / "profiles"
        profiles.mkdir(parents=True, exist_ok=True)
        options.profile_file_prefix = str(profiles / f"{path.stem}-{uuid4().hex[:8]}")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("This ONNX Runtime installation has no CUDA provider.")
        providers = [("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    if backend == "cuda" and session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("The CUDA provider did not initialize.")
    return session


def _letterbox(image, target_size, fill, centered):
    height, width = image.shape[:2]
    scale = min(target_size / width, target_size / height)
    if centered:
        scaled_width, scaled_height = max(1, round(width * scale)), max(1, round(height * scale))
    else:
        scaled_width, scaled_height = max(1, int(width * scale)), max(1, int(height * scale))
    left = (target_size - scaled_width) // 2 if centered else 0
    top = (target_size - scaled_height) // 2 if centered else 0
    canvas = np.full((target_size, target_size, 3), fill, dtype=np.uint8)
    canvas[top:top + scaled_height, left:left + scaled_width] = cv2.resize(
        image, (scaled_width, scaled_height), interpolation=cv2.INTER_AREA if centered else cv2.INTER_LINEAR
    )
    return canvas, left, top, scaled_width, scaled_height


def _detections(boxes, scores, label, source, geometry, confidence, nms_iou):
    left, top, content_width, content_height = geometry
    # YOLO center/size coordinates become corner coordinates before NMS and unpadding.
    keep = np.isfinite(boxes).all(axis=1) & np.isfinite(scores) & (scores >= confidence)
    boxes, scores = boxes[keep], scores[keep]
    if not len(boxes):
        return []
    corners = boxes.copy()
    corners[:, :2] -= boxes[:, 2:] / 2
    corners[:, 2:] += corners[:, :2]
    corners[:, (0, 2)] = (corners[:, (0, 2)] - left) / content_width
    corners[:, (1, 3)] = (corners[:, (1, 3)] - top) / content_height
    np.clip(corners, 0, 1, out=corners)
    positive = (corners[:, 2:] > corners[:, :2]).all(axis=1)
    corners, scores = corners[positive], scores[positive]
    if not len(corners):
        return []
    nms_boxes = corners.copy()
    nms_boxes[:, 2:] -= corners[:, :2]
    indices = cv2.dnn.NMSBoxes(nms_boxes.tolist(), scores.tolist(), confidence, nms_iou)
    return [
        Detection(label, float(scores[index]), tuple(map(float, corners[index])), source)
        for index in np.asarray(indices, dtype=int).reshape(-1)
    ]


class Models:
    """Decode the official HUST YOLOP and Megvii YOLOX-Nano exports."""

    outputs = ["det_out", "drive_area_seg", "lane_line_seg"]
    road_users = {0: "person", 1: "bicycle", 3: "motorcycle"}

    def __init__(self, assets: Path, backend="cpu", size=640, threads=4, auxiliary=True,
                 confidence=0.30, nms_iou=0.45):
        self.size = size
        self.confidence = confidence
        self.nms_iou = nms_iou
        self.yolop = _session(assets / f"yolop-{size}-{size}.onnx", backend, threads)
        self.yolox = _session(assets / "yolox_nano.onnx", backend, threads) if auxiliary else None
        self.yolop_input = self.yolop.get_inputs()[0]
        if self.yolop_input.shape != [1, 3, size, size]:
            raise ValueError(f"Unexpected YOLOP input shape {self.yolop_input.shape}.")
        if not set(self.outputs).issubset(output.name for output in self.yolop.get_outputs()):
            raise ValueError("YOLOP checkpoint is missing one of its expected outputs.")
        if self.yolox is not None:
            self.yolox_input = self.yolox.get_inputs()[0]
            if self.yolox_input.shape != [1, 3, 416, 416]:
                raise ValueError(f"Unexpected YOLOX input shape {self.yolox_input.shape}.")
        grids, strides = [], []
        for stride in (8, 16, 32):
            side = 416 // stride
            x, y = np.meshgrid(np.arange(side), np.arange(side))
            grids.append(np.stack((x, y), axis=-1).reshape(-1, 2))
            strides.append(np.full((side * side, 1), stride))
        self.grid = np.concatenate(grids).astype(np.float32)
        self.strides = np.concatenate(strides).astype(np.float32)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def infer(self, image, timings=None):
        start = perf_counter()
        height, width = image.shape[:2]
        canvas, *geometry = _letterbox(image[:, :, ::-1], self.size, 114, centered=True)
        tensor = (canvas.astype(np.float32) / 255.0 - self.mean) / self.std
        tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])
        start_model = perf_counter()
        prediction, road, lanes = self.yolop.run(self.outputs, {self.yolop_input.name: tensor})
        model_seconds = perf_counter() - start_model
        if prediction.ndim != 3 or prediction.shape[-1] != 6:
            raise ValueError(f"Unexpected YOLOP detection shape {prediction.shape}.")
        prediction = prediction[0]
        detections = _detections(
            prediction[:, :4], prediction[:, 4] * prediction[:, 5], "vehicle", "YOLOP",
            geometry, self.confidence, self.nms_iou,
        )
        left, top, scaled_width, scaled_height = geometry

        def restore_mask(output):
            if output.shape != (1, 2, self.size, self.size) or not np.isfinite(output).all():
                raise ValueError(f"Invalid YOLOP segmentation output {output.shape}.")
            crop = output[0, :, top:top + scaled_height, left:left + scaled_width]
            return cv2.resize(crop.argmax(axis=0).astype(np.uint8), (width, height),
                              interpolation=cv2.INTER_NEAREST)

        road, lanes = restore_mask(road), restore_mask(lanes)
        if self.yolox is not None:
            canvas, *geometry = _letterbox(image, 416, 114, centered=False)
            tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
            start_model = perf_counter()
            prediction = self.yolox.run(None, {self.yolox_input.name: tensor})[0]
            model_seconds += perf_counter() - start_model
            if prediction.shape != (1, len(self.grid), 85):
                raise ValueError(f"Unexpected YOLOX detection shape {prediction.shape}.")
            prediction = prediction[0]
            boxes = prediction[:, :4].copy()
            boxes[:, :2] = (boxes[:, :2] + self.grid) * self.strides
            boxes[:, 2:] = np.exp(np.clip(boxes[:, 2:], -20, 20)) * self.strides
            class_ids = prediction[:, 5:].argmax(axis=1)
            for class_id, label in self.road_users.items():
                selected = class_ids == class_id
                rows = prediction[selected]
                detections.extend(_detections(
                    boxes[selected], rows[:, 4] * rows[:, 5 + class_id], label, "YOLOX",
                    geometry, self.confidence, self.nms_iou,
                ))
        if timings is not None:
            timings["model_ms"] = model_seconds * 1000
            timings["perception_ms"] = (perf_counter() - start) * 1000
        return Perception(detections, road, lanes)

    def finish_profiles(self):
        profiles = []
        for session in (self.yolop, self.yolox):
            if session is None:
                continue
            path = Path(session.end_profiling())
            events = json.loads(path.read_text(encoding="utf-8"))
            assignments = [entry.get("args", {}).get("provider") for entry in events
                           if entry.get("cat") == "Node"]
            cuda_nodes = assignments.count("CUDAExecutionProvider")
            if not cuda_nodes:
                raise RuntimeError(f"No CUDA node execution was found in {path.name}.")
            profiles.append({"file": str(path), "cuda_node_events": cuda_nodes,
                             "cpu_node_events": assignments.count("CPUExecutionProvider")})
        return profiles


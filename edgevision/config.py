import json
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    schema_version: int
    detection_confidence: float
    nms_iou: float
    anchor_x: float
    lane_approach: float
    lane_approach_seconds: float
    minimum_overlap: float
    caution_score: float
    stop_score: float
    stop_overlap: float
    stop_near: float
    stop_enter_seconds: float
    stop_exit_score: float
    clear_score: float
    clear_seconds: float
    fixed_interval: float
    clear_interval: float
    evidence_ttl: float
    motion_difference: float
    cut_difference: float

    @classmethod
    def load(cls, path=ROOT / "config.json"):
        return cls(**json.loads(path.read_text(encoding="utf-8")))


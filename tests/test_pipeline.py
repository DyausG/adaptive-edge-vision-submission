import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from edgevision.config import Settings
from edgevision.evaluation import score_events
from edgevision.fusion import DecisionEngine, Signal, assess, build_corridor, instant
from edgevision.media import PreviewWriter, video_frames
from edgevision.perception import Detection, Perception
from edgevision.pipeline import Cadence, collect_events
from edgevision.webapp import create_app


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings.load()
        self.road = np.zeros((180, 320), np.uint8)
        cv2.fillPoly(self.road, [np.array([(70, 88), (250, 88), (318, 179), (2, 179)])], 1)
        self.lanes = np.zeros_like(self.road)
        cv2.line(self.lanes, (139, 92), (58, 179), 1, 3)
        cv2.line(self.lanes, (181, 92), (261, 179), 1, 3)
        self.close = Detection("person", 0.9, (0.46, 0.55, 0.54, 0.93), "test")
        self.adjacent = Detection("person", 0.9, (0.01, 0.55, 0.09, 0.93), "test")

    def test_explainable_overlap(self):
        corridor = build_corridor(Perception([], self.road, self.lanes), self.settings)
        self.assertEqual(corridor.kind, "lanes")
        self.assertIsNotNone(corridor.lane_offset)
        strong = assess([self.adjacent, self.close], corridor, self.settings)
        self.assertEqual(strong.box, self.close.box)
        self.assertEqual(instant(strong, self.settings), "STOP")
        self.assertEqual(assess([self.adjacent], corridor, self.settings).score, 0)
        self.assertEqual(assess([], corridor, self.settings).score, 0)

    def test_disagreement_and_missing_lanes(self):
        corridor = build_corridor(Perception([], np.zeros_like(self.road), self.lanes), self.settings)
        self.assertEqual(corridor.kind, "unavailable")
        self.assertEqual(instant(assess([self.close], corridor, self.settings), self.settings), "UNKNOWN")
        corridor = build_corridor(Perception([], self.road, np.zeros_like(self.lanes)), self.settings)
        self.assertEqual(corridor.kind, "road")
        self.assertEqual(instant(assess([self.close], corridor, self.settings), self.settings), "CAUTION")

    def test_object_confidence_contributes_to_score(self):
        corridor = build_corridor(Perception([], self.road, self.lanes), self.settings)
        lower = Detection("person", 0.4, self.close.box, "test")
        difference = (assess([self.close], corridor, self.settings).score
                      - assess([lower], corridor, self.settings).score)
        self.assertAlmostEqual(difference, 0.125)

    def test_corridor_starts_below_a_projected_vanishing_point(self):
        markings = np.zeros_like(self.road)
        cv2.line(markings, (144, 117), (66, 179), 1, 4)
        cv2.line(markings, (171, 117), (250, 179), 1, 4)
        corridor = build_corridor(Perception([], self.road, markings), self.settings)
        self.assertEqual(corridor.kind, "lanes")
        self.assertGreater(corridor.outline[0][1], 0.55)


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings.load()
        self.engine = DecisionEngine(self.settings)
        self.hazard = Signal("lanes", 0.9, 0.95, 0.9, 0.9, "person")
        self.clear = Signal("lanes")

    def test_hysteresis_needs_fresh_observations(self):
        self.assertEqual(self.engine.observe(self.hazard, 0), "CAUTION")
        self.assertEqual(self.engine.hold(0.15), "CAUTION")
        self.assertEqual(self.engine.observe(self.hazard, 0.16), "STOP")
        self.assertEqual(self.engine.observe(self.clear, 0.20), "STOP")
        self.assertEqual(self.engine.observe(self.clear, 0.35), "STOP")
        self.assertEqual(self.engine.observe(self.clear, 0.50), "PROCEED")

    def test_single_false_positive_does_not_become_stop(self):
        self.assertEqual(self.engine.observe(self.hazard, 0), "CAUTION")
        self.assertEqual(self.engine.observe(self.clear, 0.16), "UNKNOWN")
        self.assertEqual(self.engine.observe(self.clear, 0.31), "UNKNOWN")
        self.assertEqual(self.engine.observe(self.clear, 0.46), "PROCEED")

    def test_expired_and_degraded_signal_reset_stop(self):
        self.engine.observe(self.hazard, 0)
        self.assertEqual(self.engine.observe(self.hazard, 0.15), "STOP")
        self.assertEqual(self.engine.hold(0.451), "UNKNOWN")
        self.assertIsNone(self.engine.signal)
        self.assertEqual(self.engine.observe(self.hazard, 0.46), "CAUTION")
        self.assertEqual(self.engine.observe(Signal("road"), 0.48), "UNKNOWN")

    def test_lane_approach_persistence(self):
        offset = Signal("lanes", lane_offset=-0.75)
        self.engine.observe(offset, 0)
        self.assertFalse(self.engine.lane_approach)
        self.engine.observe(offset, 0.15)
        self.assertEqual(self.engine.observe(offset, 0.30), "CAUTION")
        self.assertTrue(self.engine.lane_approach)
        self.assertIn("boundary", self.engine.reason)

    def test_adaptive_holds_clear_frames_and_refreshes_on_motion(self):
        for time in (0, 0.15, 0.30):
            self.engine.observe(self.clear, time)
        self.assertEqual(self.engine.state, "PROCEED")
        cadence = Cadence("adaptive", self.settings)
        image = np.zeros((120, 240, 3), dtype=np.uint8)
        self.assertEqual(cadence.schedule(image, 0.30, self.engine), ("first frame", False))
        self.assertEqual(cadence.schedule(image, 0.40, self.engine), ("held", False))
        self.assertEqual(cadence.schedule(image, 0.50, self.engine), ("adaptive interval", False))
        self.assertEqual(cadence.schedule(image + 14, 0.51, self.engine), ("scene motion", False))
        self.assertEqual(cadence.schedule(image + 100, 0.52, self.engine), ("scene cut", True))


class InputAndEvaluationTests(unittest.TestCase):
    def test_preview_keeps_nonuniform_presentation_times(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "preview.mp4"
            image = np.zeros((120, 242, 3), dtype=np.uint8)
            timestamps = (0.0, 0.041, 0.119, 0.174)
            with PreviewWriter(path) as writer:
                for time in timestamps:
                    writer.write(image, time, 25)
            actual = [time for time, *_ in video_frames(path)]
        self.assertEqual(len(actual), len(timestamps))
        for observed, expected in zip(actual, timestamps):
            self.assertAlmostEqual(observed, expected, places=3)

    def test_invalid_media(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.mp4"
            path.write_bytes(b"invalid")
            with self.assertRaises((ValueError, OSError)):
                list(video_frames(path))

    def test_event_match_and_unknown_time(self):
        states = ["UNKNOWN", "CAUTION", "STOP", "PROCEED", "CAUTION", "PROCEED"]
        rows = [{"t": float(time), "advisory": state} for time, state in enumerate(states)]
        events = collect_events(rows, end_time=6)
        self.assertEqual([(event["start"], event["end"], event["state"]) for event in events],
                         [(1.0, 3.0, "STOP"), (4.0, 5.0, "CAUTION")])
        label = {"duration": 6, "positive": [[1.2, 2.9]], "clear": [[0, 1.2], [2.9, 6]]}
        score = score_events({"frames": rows, "duration": 6}, label, "advisory")
        self.assertEqual((score["tp"], score["fp"], score["fn"]), (1, 1, 0))
        self.assertEqual(score["unknown_seconds"], 1)
        self.assertEqual(score["matches_ms"], {0: -200})

    def test_routes_and_upload_validation(self):
        with create_app().test_client() as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/api/examples").status_code, 200)
            self.assertEqual(client.post("/api/jobs", data={"mode": "invalid"}).status_code, 400)
            self.assertEqual(client.post("/api/jobs", data={"example": "unknown"}).status_code, 404)
            self.assertEqual(client.get("/api/jobs/not-an-id").status_code, 404)
            self.assertEqual(client.get("/files/gallery/road/manifest.json").status_code, 404)


if __name__ == "__main__":
    unittest.main()

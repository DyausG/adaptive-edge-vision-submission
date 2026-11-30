from dataclasses import dataclass

import cv2
import numpy as np


GEOMETRY_WIDTH = 320
GEOMETRY_HEIGHT = 180
GEOMETRY_SIZE = (GEOMETRY_WIDTH, GEOMETRY_HEIGHT)
LANE_ROWS = np.linspace(0.55, 0.90, 6)


@dataclass
class Corridor:
    kind: str
    mask: np.ndarray
    outline: list[list[float]]
    lane_offset: float | None = None


@dataclass(frozen=True)
class Signal:
    corridor: str
    score: float = 0
    overlap: float = 0
    near: float = 0
    confidence: float = 0
    label: str | None = None
    box: tuple | None = None
    lane_offset: float | None = None

    def strong(self, settings):
        return (
            self.corridor == "lanes" and self.score >= settings.stop_score
            and self.overlap >= settings.stop_overlap and self.near >= settings.stop_near
        )


def _road_component(road, anchor):
    width, height = GEOMETRY_SIZE
    road = cv2.resize(road, GEOMETRY_SIZE, interpolation=cv2.INTER_NEAREST)
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, np.ones((5, 7), dtype=np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(road, connectivity=8)
    if count < 2:
        return np.zeros_like(road)
    lower = labels[round(0.66 * height):, round((anchor - 0.16) * width):round((anchor + 0.16) * width)]
    counts = np.bincount(lower.ravel(), minlength=count)
    counts[0] = 0
    chosen = int(counts.argmax())
    if counts[chosen] < lower.size * 0.08 or stats[chosen, cv2.CC_STAT_AREA] < width * height * 0.025:
        return np.zeros_like(road)
    return (labels == chosen).astype(np.uint8)


def _fit_lane(lanes, anchor, side):
    width, height = GEOMETRY_SIZE
    candidates = []
    for row in LANE_ROWS:
        low = round((row - 0.03) * height)
        high = round((row + 0.03) * height)
        y, x = np.nonzero(lanes[low:high])
        x = x / (width - 1)
        y = (y + low) / (height - 1)
        distance = side * (x - anchor)
        selected = (distance > 0.017) & (distance < 0.48)
        if np.count_nonzero(selected) < 3:
            continue
        x, y, distance = x[selected], y[selected], distance[selected]
        center = np.quantile(distance, 0.2)
        near = np.abs(distance - center) <= 0.022
        if not near.any():
            near[np.argmin(np.abs(distance - center))] = True
        candidates.append((float(np.median(y[near])), float(np.median(x[near]))))
    if len(candidates) < 4:
        return None
    y, x = np.array(candidates).T
    # Choose the line supported by the most bands before refitting its inliers.
    pairs = [(lo, hi) for lo in range(len(y) - 1) for hi in range(lo + 1, len(y))
             if y[hi] - y[lo] > 0.15]
    best = np.zeros(len(y), dtype=bool)
    best_error = float("inf")
    for lo, hi in pairs:
        slope = (x[hi] - x[lo]) / (y[hi] - y[lo])
        error = np.abs(x - (x[lo] + (y - y[lo]) * slope))
        inliers = error <= 0.055
        total_error = float(error[inliers].sum())
        if inliers.sum() > best.sum() or (inliers.sum() == best.sum() and total_error < best_error):
            best, best_error = inliers, total_error
    if best.sum() < 4 or np.ptp(y[best]) < 0.16:
        return None
    return np.polyfit(y[best], x[best], 1)


def _fill_polygon(outline):
    mask = np.zeros((GEOMETRY_HEIGHT, GEOMETRY_WIDTH), dtype=np.uint8)
    shape = np.array([GEOMETRY_WIDTH - 1, GEOMETRY_HEIGHT - 1])
    points = np.rint(np.asarray(outline) * shape).astype(np.int32)
    cv2.fillPoly(mask, [points], 1)
    return mask


def build_corridor(perception, settings):
    anchor = settings.anchor_x
    road = _road_component(perception.road, anchor)
    lanes = cv2.resize(perception.lanes, GEOMETRY_SIZE, interpolation=cv2.INTER_AREA)
    # Downsampling a binary lane mask must preserve thin markings.
    if perception.lanes.shape[1] > GEOMETRY_WIDTH:
        lanes = cv2.resize(perception.lanes.astype(np.float32), GEOMETRY_SIZE,
                           interpolation=cv2.INTER_AREA) >= 0.16
    left, right = (_fit_lane(lanes, anchor, side) for side in (-1, 1))
    if left is not None and right is not None and road.any():
        # The projected lines can cross above the visible lane near its vanishing point.
        widths = np.polyval(right - left, LANE_ROWS)
        usable_rows = LANE_ROWS[widths >= 0.04]
        top = float(usable_rows[0]) if usable_rows.size else 0.83
        bottom, gauge = 0.96, 0.88
        l_top, l_bottom, l_gauge = np.polyval(left, (top, bottom, gauge))
        r_top, r_bottom, r_gauge = np.polyval(right, (top, bottom, gauge))
        top_width, bottom_width = r_top - l_top, r_bottom - l_bottom
        if (top <= 0.76 and 0.035 <= top_width <= 0.65 and 0.14 <= bottom_width <= 1.0
                and bottom_width >= top_width * 0.85 and -0.22 <= l_bottom < r_bottom <= 1.22):
            outline = [[float(np.clip(x, 0, 1)), y] for x, y in
                       ((l_top, top), (r_top, top), (r_bottom, bottom), (l_bottom, bottom))]
            lane_region = _fill_polygon(outline)
            supported = road & lane_region
            if supported.sum() >= lane_region.sum() * 0.50:
                offset = (anchor - (l_gauge + r_gauge) / 2) / ((r_gauge - l_gauge) / 2)
                return Corridor("lanes", supported, outline, float(offset))
    outline = [[anchor - 0.075, 0.58], [anchor + 0.075, 0.58],
               [anchor + 0.25, 0.96], [anchor - 0.25, 0.96]]
    fallback_region = _fill_polygon(outline)
    fallback_mask = road & fallback_region
    if fallback_mask.sum() >= fallback_region.sum() * 0.20:
        return Corridor("road", fallback_mask, outline)
    return Corridor("unavailable", np.zeros_like(road), [])


def fixed_corridor():
    outline = [[0.40, 0.55], [0.60, 0.55], [0.78, 0.96], [0.22, 0.96]]
    return Corridor("lanes", _fill_polygon(outline), outline)


def assess(detections, corridor, settings):
    best = Signal(corridor.kind, lane_offset=corridor.lane_offset)
    for item in detections:
        x1, y1, x2, y2 = item.box
        feet = y2 * (GEOMETRY_HEIGHT - 1)
        half_band = max(2, 0.08 * (y2 - y1) * GEOMETRY_HEIGHT)
        row_lo = max(0, int(feet - half_band))
        row_hi = min(GEOMETRY_HEIGHT, int(feet + half_band) + 1)
        col_lo = int((x1 + (x2 - x1) * 0.15) * (GEOMETRY_WIDTH - 1))
        col_hi = int((x2 - (x2 - x1) * 0.15) * (GEOMETRY_WIDTH - 1)) + 1
        foot_band = corridor.mask[row_lo:row_hi, col_lo:col_hi]
        overlap = float(foot_band.mean()) if foot_band.size else 0.0
        if overlap < settings.minimum_overlap:
            continue
        near = float(np.clip((y2 - 0.55) / 0.40, 0, 1))
        score = 0.45 * overlap + 0.25 * item.score + 0.30 * near
        candidate = Signal(corridor.kind, score, overlap, near, item.score, item.label,
                           item.box, corridor.lane_offset)
        # A nearby qualifying stop candidate takes priority over a larger distant score.
        if (candidate.strong(settings), score) > (best.strong(settings), best.score):
            best = candidate
    return best


def _lane_approach(signal, settings):
    return signal.lane_offset is not None and abs(signal.lane_offset) >= settings.lane_approach


def instant(signal, settings, lane_approach=None):
    if signal.corridor == "unavailable":
        return "UNKNOWN"
    if lane_approach is None:
        lane_approach = _lane_approach(signal, settings)
    if signal.strong(settings):
        return "STOP"
    if signal.score >= settings.caution_score or lane_approach:
        return "CAUTION"
    return "PROCEED" if signal.corridor == "lanes" else "UNKNOWN"


class EvidenceRun:
    def __init__(self):
        self.start = None
        self.count = 0

    def observe(self, condition, timestamp, minimum, span):
        if not condition:
            self.start, self.count = None, 0
            return False
        if self.start is None:
            self.start = timestamp
        self.count += 1
        return self.count >= minimum and timestamp - self.start + 1e-9 >= span


class DecisionEngine:
    def __init__(self, settings):
        self.settings = settings
        self.reset()

    def reset(self):
        self.state = "UNKNOWN"
        self.signal = None
        self.last_fresh = None
        self.lane_approach = False
        self.stop_run = EvidenceRun()
        self.stop_exit = EvidenceRun()
        self.clear = EvidenceRun()
        self.lane_run = EvidenceRun()
        self.reason = "Awaiting fresh perception."

    def hold(self, timestamp):
        if self.last_fresh is None or timestamp - self.last_fresh > self.settings.evidence_ttl + 1e-9:
            self.reset()
            self.reason = "Perception evidence expired."
        return self.state

    def observe(self, signal, timestamp):
        settings = self.settings
        if self.last_fresh is not None and timestamp - self.last_fresh > settings.evidence_ttl + 1e-9:
            self.reset()
        self.signal, self.last_fresh = signal, timestamp
        self.lane_approach = self.lane_run.observe(
            _lane_approach(signal, settings), timestamp, 2, settings.lane_approach_seconds
        )
        raw = instant(signal, settings, self.lane_approach)
        valid = signal.corridor == "lanes"
        stop = self.stop_run.observe(signal.strong(settings), timestamp, 2, settings.stop_enter_seconds)
        release_stop = self.stop_exit.observe(
            valid and signal.score < settings.stop_exit_score, timestamp, 3, settings.clear_seconds
        )
        clear = self.clear.observe(
            valid and signal.score < settings.clear_score and not self.lane_approach,
            timestamp, 3, settings.clear_seconds
        )
        if raw == "UNKNOWN":
            self.state = "UNKNOWN"
            self.reason = "No reliable lane-and-road corridor."
        elif valid and (stop or (self.state == "STOP" and not release_stop)):
            self.state = "STOP"
            self.reason = (f"Sustained {signal.label} evidence in the corridor." if stop else
                           "Holding the previous alert while fresh evidence clears.")
        elif raw in ("STOP", "CAUTION"):
            self.state = "CAUTION"
            if self.lane_approach and raw != "STOP" and signal.score < settings.caution_score:
                self.reason = "The camera anchor is approaching an inferred lane boundary."
            elif raw == "STOP":
                self.reason = f"Checking whether {signal.label} evidence persists."
            else:
                self.reason = f"{signal.label.capitalize()} overlaps the inferred corridor."
        elif clear:
            self.state = "PROCEED"
            self.reason = "The inferred corridor has stayed clear."
        elif self.state == "PROCEED":
            self.reason = "No new corridor evidence crossed the caution threshold."
        elif self.state == "CAUTION" and signal.score >= settings.clear_score:
            self.reason = "Holding caution near the alert threshold."
        else:
            self.state = "UNKNOWN"
            self.reason = "Waiting for a sustained clear corridor."
        return self.state

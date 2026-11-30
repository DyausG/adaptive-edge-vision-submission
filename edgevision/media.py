from fractions import Fraction
from time import perf_counter

import av
import cv2
import numpy as np


def video_frames(path, limit=30):
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("The selected file has no video stream.")
        stream = container.streams.video[0]
        fps = float(stream.average_rate or 25)
        decoded = iter(container.decode(stream))
        first_time = None
        previous = -1.0
        for index in range(100_000):
            start = perf_counter()
            try:
                frame = next(decoded)
            except StopIteration:
                break
            timestamp = float(frame.time) if frame.time is not None else None
            if timestamp is not None:
                if first_time is None:
                    first_time = timestamp - index / fps
                timestamp -= first_time
            else:
                timestamp = previous + 1 / fps if index else 0.0
            if timestamp <= previous:
                timestamp = previous + 1 / fps
            if timestamp >= limit:
                break
            previous = timestamp
            image = frame.to_ndarray(format="bgr24")
            yield timestamp, image, (perf_counter() - start) * 1000, fps


class PreviewWriter:
    def __init__(self, path):
        self.path = path
        self.container = None
        self.stream = None
        self.time_base = Fraction(1, 1000)
        self.last_pts = -1

    def __enter__(self):
        return self

    def write(self, image, timestamp, fps):
        if self.container is None:
            height, width = image.shape[:2]
            scale = min(1.0, 1280 / width, 720 / height)
            self.container = av.open(str(self.path), "w", options={"movflags": "+faststart"})
            self.stream = self.container.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
            self.stream.width = max(2, int(width * scale) // 2 * 2)
            self.stream.height = max(2, int(height * scale) // 2 * 2)
            self.stream.pix_fmt = "yuv420p"
            self.stream.codec_context.time_base = self.time_base
            self.stream.options = {"preset": "ultrafast", "tune": "zerolatency", "crf": "22"}
        if image.shape[:2] != (self.stream.height, self.stream.width):
            image = cv2.resize(image, (self.stream.width, self.stream.height), interpolation=cv2.INTER_AREA)
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="bgr24")
        self.last_pts = max(self.last_pts + 1, round(timestamp * 1000))
        frame.pts, frame.time_base = self.last_pts, self.time_base
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def __exit__(self, exc_type, exc, traceback):
        if self.container is not None:
            try:
                if exc_type is None:
                    for packet in self.stream.encode():
                        self.container.mux(packet)
            finally:
                self.container.close()


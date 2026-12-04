from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


class InspectionDetector:
    """Run at most one USB frame at a time; skip frames while inference is busy."""

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inspection")
        self.model = None
        self.pending = None
        self.last_input = None
        self.error = ""
        self.generation = 0
        self.submitted_generation = 0

    def clear(self):
        self.generation += 1
        self.last_input = None
        self.error = ""

    def detect(self, frame):
        if self.model is None:
            from ultralytics import YOLO
            self.model = YOLO(str(Path(__file__).with_name("model") / "best.pt"))
        pixels, (width, height) = frame
        rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
        result = self.model.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), verbose=False)[0]
        annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
        return annotated.tobytes(), (width, height)

    def tick(self, frame):
        output = None
        if self.pending is not None:
            if not self.pending.done():
                return None
            if self.submitted_generation == self.generation:
                try:
                    output = self.pending.result()
                except Exception as exc:
                    self.error = str(exc)
            self.pending = None
        if frame is not None and frame is not self.last_input and not self.error:
            self.last_input = frame
            self.submitted_generation = self.generation
            self.pending = self.executor.submit(self.detect, frame)
        return output

    def stop(self):
        self.executor.shutdown(wait=False, cancel_futures=True)

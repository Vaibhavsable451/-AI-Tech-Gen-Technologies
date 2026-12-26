from typing import Any
from pathlib import Path

import cv2
from ultralytics import YOLO


DEFAULT_MODEL = str(Path(__file__).resolve().parent / "yolo11n.pt")


class ObjectDetector:
    def __init__(
        self,
        confidence: float = 0.35,
        model_name: str = DEFAULT_MODEL,
        model: Any | None = None,
    ) -> None:
        self.model = model if model is not None else YOLO(model_name)
        self.confidence = confidence
        if hasattr(self.model, "predictor"):
            self.model.predictor = None

    def process_frame(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.confidence,
            verbose=False,
        )
        if not results:
            raise RuntimeError("The detector returned no frame results.")

        result = results[0]
        boxes = result.boxes
        track_ids = boxes.id
        ids = track_ids.int().cpu().tolist() if track_ids is not None else []
        return result.plot(), len(boxes), ids


def resize_frame(frame, max_width: int = 960):
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame

    scale = max_width / width
    return cv2.resize(frame, (max_width, int(height * scale)), interpolation=cv2.INTER_AREA)

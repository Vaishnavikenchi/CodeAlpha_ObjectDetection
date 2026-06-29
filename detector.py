"""YOLOv8 object detection utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ultralytics import YOLO


DEFAULT_MODEL = "yolov8n.pt"


@dataclass
class DetectionConfig:
    """Runtime options for object detection."""

    confidence: float = 0.35
    image_size: int = 640
    model_path: str | Path = DEFAULT_MODEL


class YOLODetector:
    """Small wrapper around Ultralytics YOLOv8.

    The wrapper keeps model loading in one place and gives the Streamlit app a
    simple interface for both detection-only and tracking modes.
    """

    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.config = config or DetectionConfig()
        self.model = YOLO(str(self.config.model_path))
        self.class_names = self.model.names

    def detect(self, frame: Any):
        """Run object detection on one frame."""
        return self.model.predict(
            source=frame,
            conf=self.config.confidence,
            imgsz=self.config.image_size,
            verbose=False,
        )[0]

    def track(self, frame: Any, persist: bool = True):
        """Run object detection plus ByteTrack object tracking on one frame."""
        return self.model.track(
            source=frame,
            conf=self.config.confidence,
            imgsz=self.config.image_size,
            persist=persist,
            tracker="bytetrack.yaml",
            verbose=False,
        )[0]

    def update_confidence(self, confidence: float) -> None:
        """Update confidence threshold without reloading the model."""
        self.config.confidence = confidence


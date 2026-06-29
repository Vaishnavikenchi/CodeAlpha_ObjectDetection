"""Video processing and visualization helpers for object tracking."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from detector import YOLODetector


COLORS = [
    (255, 99, 71),
    (60, 179, 113),
    (65, 105, 225),
    (255, 193, 7),
    (186, 85, 211),
    (0, 206, 209),
    (255, 140, 0),
    (46, 204, 113),
]


@dataclass
class FrameStats:
    """Statistics collected from a processed frame."""

    fps: float = 0.0
    object_count: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)


class ObjectTracker:
    """Process frames, draw detections, and save annotated videos."""

    def __init__(self, detector: YOLODetector) -> None:
        self.detector = detector
        self.previous_time = time.time()

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, FrameStats]:
        """Track objects in a frame and return an annotated frame plus stats."""
        current_time = time.time()
        elapsed = current_time - self.previous_time
        fps = 1.0 / elapsed if elapsed > 0 else 0.0
        self.previous_time = current_time

        result = self.detector.track(frame)
        annotated_frame, class_counts = self._draw_results(frame.copy(), result)
        object_count = sum(class_counts.values())
        self._draw_overlay(annotated_frame, fps, object_count)

        return annotated_frame, FrameStats(
            fps=fps,
            object_count=object_count,
            class_counts=dict(class_counts),
        )

    def _draw_results(self, frame: np.ndarray, result: Any) -> tuple[np.ndarray, Counter]:
        """Draw colorful boxes, labels, confidence scores, and tracking IDs."""
        class_counts: Counter = Counter()
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            return frame, class_counts

        for index, box in enumerate(boxes):
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = xyxy.tolist()
            confidence = float(box.conf[0].cpu().numpy()) if box.conf is not None else 0.0
            class_id = int(box.cls[0].cpu().numpy()) if box.cls is not None else -1
            class_name = self.detector.class_names.get(class_id, "object")

            track_id = "N/A"
            if box.id is not None:
                track_id = str(int(box.id[0].cpu().numpy()))

            class_counts[class_name] += 1
            color = COLORS[class_id % len(COLORS)] if class_id >= 0 else COLORS[index % len(COLORS)]
            label = f"ID {track_id} | {class_name} {confidence:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            self._draw_label(frame, label, x1, y1, color)

        return frame, class_counts

    @staticmethod
    def _draw_label(frame: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
        """Draw readable text with a filled background."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        thickness = 2
        text_size, baseline = cv2.getTextSize(text, font, scale, thickness)
        text_width, text_height = text_size
        top = max(y - text_height - baseline - 8, 0)
        bottom = max(y, text_height + baseline + 8)

        cv2.rectangle(frame, (x, top), (x + text_width + 8, bottom), color, -1)
        cv2.putText(
            frame,
            text,
            (x + 4, bottom - baseline - 4),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_overlay(frame: np.ndarray, fps: float, object_count: int) -> None:
        """Display FPS and object count on the frame."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (12, 12), (255, 82), (20, 24, 31), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (24, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Objects: {object_count}",
            (24, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def create_video_writer(output_path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    """Create an MP4 video writer with a safe FPS fallback."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    safe_fps = fps if fps and fps > 1 else 25.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output_path), fourcc, safe_fps, (width, height))


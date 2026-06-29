"""Streamlit app for YOLOv8 object detection and tracking."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from detector import DetectionConfig, YOLODetector
from tracker import ObjectTracker, create_video_writer


ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "input_videos"
OUTPUT_DIR = ROOT / "output_videos"
MODELS_DIR = ROOT / "models"


st.set_page_config(
    page_title="CodeAlpha Object Detection",
    page_icon="vision",
    layout="wide",
)


CUSTOM_CSS = """
<style>
    .main .block-container {
        max-width: 1200px;
        padding-top: 1.7rem;
    }
    .hero {
        padding: 1.4rem 1.6rem;
        border: 1px solid #d9e2ec;
        border-radius: 8px;
        background: linear-gradient(135deg, #f8fbff 0%, #f6faf7 100%);
        margin-bottom: 1rem;
    }
    .hero h1 {
        margin: 0 0 .35rem;
        color: #172033;
        font-size: 2rem;
    }
    .hero p {
        margin: 0;
        color: #526173;
    }
    .status-pill {
        display: inline-block;
        padding: .2rem .55rem;
        border-radius: 999px;
        background: #e8f3ee;
        color: #176b4d;
        font-size: .85rem;
        font-weight: 650;
    }
</style>
"""


def ensure_directories() -> None:
    """Create project folders needed at runtime."""
    for directory in (INPUT_DIR, OUTPUT_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


@st.cache_resource
def load_detector(confidence: float) -> YOLODetector:
    """Load YOLOv8 once and reuse it across Streamlit reruns."""
    detector = YOLODetector(DetectionConfig(confidence=confidence))
    return detector


def save_uploaded_video(uploaded_file) -> Path:
    """Save an uploaded video inside input_videos."""
    target = INPUT_DIR / uploaded_file.name
    target.write_bytes(uploaded_file.getbuffer())
    return target


def process_video(video_path: Path, confidence: float) -> tuple[Path, dict[str, int], float]:
    """Process an uploaded video and save the annotated output automatically."""
    detector = load_detector(confidence)
    detector.update_confidence(confidence)
    tracker = ObjectTracker(detector)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path = OUTPUT_DIR / f"processed_{video_path.stem}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
    writer = create_video_writer(output_path, fps, width, height)

    progress = st.progress(0)
    frame_slot = st.empty()
    stats_slot = st.empty()
    class_totals: dict[str, int] = {}
    processed = 0
    fps_values: list[float] = []

    while True:
        success, frame = capture.read()
        if not success:
            break

        annotated_frame, stats = tracker.process_frame(frame)
        writer.write(annotated_frame)
        processed += 1
        fps_values.append(stats.fps)

        for class_name, count in stats.class_counts.items():
            class_totals[class_name] = class_totals.get(class_name, 0) + count

        if processed % 3 == 0:
            rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            frame_slot.image(rgb_frame, channels="RGB", use_container_width=True)
            stats_slot.metric("Objects in current frame", stats.object_count)

        if total_frames > 0:
            progress.progress(min(processed / total_frames, 1.0))

    capture.release()
    writer.release()
    progress.progress(1.0)
    average_fps = sum(fps_values) / len(fps_values) if fps_values else 0.0
    return output_path, class_totals, average_fps


def run_webcam(confidence: float) -> None:
    """Run webcam detection until the user presses Stop Detection."""
    detector = load_detector(confidence)
    detector.update_confidence(confidence)
    tracker = ObjectTracker(detector)
    capture = cv2.VideoCapture(0)

    if not capture.isOpened():
        st.error("Could not open webcam. Check camera permissions or try an uploaded video.")
        return

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    output_path = OUTPUT_DIR / f"webcam_detection_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
    writer = create_video_writer(output_path, 25.0, width, height)

    frame_slot = st.empty()
    stats_cols = st.columns(3)
    st.session_state.webcam_running = True
    class_totals: dict[str, int] = {}

    while st.session_state.webcam_running:
        success, frame = capture.read()
        if not success:
            st.warning("Webcam frame could not be read.")
            break

        annotated_frame, stats = tracker.process_frame(frame)
        writer.write(annotated_frame)
        rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        frame_slot.image(rgb_frame, channels="RGB", use_container_width=True)

        for class_name, count in stats.class_counts.items():
            class_totals[class_name] = class_totals.get(class_name, 0) + count

        stats_cols[0].metric("FPS", f"{stats.fps:.1f}")
        stats_cols[1].metric("Objects", stats.object_count)
        stats_cols[2].metric("Classes", len(stats.class_counts))

        if not st.session_state.get("webcam_running", True):
            st.session_state.webcam_running = False
            break

    capture.release()
    writer.release()
    st.success(f"Webcam output saved to {output_path.name}")
    show_download(output_path)
    show_statistics(class_totals)


def show_statistics(class_totals: dict[str, int]) -> None:
    """Display detection statistics in a table and chart."""
    st.subheader("Detection Statistics")
    if not class_totals:
        st.info("No objects were detected with the selected confidence threshold.")
        return

    stats_df = pd.DataFrame(
        sorted(class_totals.items(), key=lambda item: item[1], reverse=True),
        columns=["Class", "Detections"],
    )
    st.dataframe(stats_df, use_container_width=True, hide_index=True)
    st.bar_chart(stats_df.set_index("Class"))


def show_download(output_path: Path) -> None:
    """Render a processed video download button."""
    if output_path.exists():
        st.download_button(
            "Download processed video",
            data=output_path.read_bytes(),
            file_name=output_path.name,
            mime="video/mp4",
            use_container_width=True,
        )


def main() -> None:
    """Render the Streamlit UI."""
    ensure_directories()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero">
            <h1>CodeAlpha Object Detection and Tracking</h1>
            <p>YOLOv8 detection with ByteTrack IDs, OpenCV video processing, FPS display, and downloadable outputs.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Controls")
        confidence = st.slider("Confidence threshold", 0.10, 0.90, 0.35, 0.05)
        st.markdown("<span class='status-pill'>YOLOv8 + ByteTrack</span>", unsafe_allow_html=True)
        st.caption("Use a higher threshold for fewer, more confident detections.")

    upload_col, webcam_col = st.columns([1, 1])

    with upload_col:
        st.subheader("Uploaded Video")
        uploaded_file = st.file_uploader(
            "Upload Video",
            type=["mp4", "avi", "mov", "mkv"],
        )
        if uploaded_file:
            input_path = save_uploaded_video(uploaded_file)
            st.video(str(input_path))
            if st.button("Process Uploaded Video", type="primary", use_container_width=True):
                try:
                    output_path, class_totals, average_fps = process_video(input_path, confidence)
                    st.success(f"Processed video saved to {output_path.name}")
                    st.metric("Average processing FPS", f"{average_fps:.1f}")
                    st.video(str(output_path))
                    show_download(output_path)
                    show_statistics(class_totals)
                except Exception as exc:
                    st.error(f"Video processing failed: {exc}")

    with webcam_col:
        st.subheader("Webcam")
        st.write("Start live detection from your default camera.")
        if st.button("Start Webcam", type="primary", use_container_width=True):
            run_webcam(confidence)
        if st.button("Stop Detection", use_container_width=True):
            st.session_state.webcam_running = False

    st.divider()
    st.subheader("Project Status")
    st.write(
        "Processed videos are saved automatically in `output_videos/`. "
        "YOLOv8 model weights are downloaded automatically by Ultralytics on first use."
    )


if __name__ == "__main__":
    main()

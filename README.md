# CodeAlpha Object Detection and Tracking

This is a complete Python project for CodeAlpha AI Internship Task 4. It uses YOLOv8 from Ultralytics for object detection, OpenCV for webcam and video processing, and ByteTrack for assigning unique tracking IDs to moving objects.

## Features

- Detects multiple object classes with YOLOv8
- Tracks moving objects with unique ByteTrack IDs
- Supports uploaded videos and webcam input
- Draws colorful bounding boxes
- Shows class labels, confidence scores, and tracking IDs
- Displays object count and FPS in real time
- Saves processed videos automatically
- Provides detection statistics and object counts
- Includes a modern Streamlit interface
- Generates downloadable processed video output

## Project Structure

```text
CodeAlpha_ObjectDetection/
|-- models/
|-- input_videos/
|-- output_videos/
|-- screenshots/
|-- app.py
|-- detector.py
|-- tracker.py
|-- requirements.txt
|-- README.md
```

## Technologies Used

- Python
- YOLOv8
- Ultralytics
- OpenCV
- ByteTrack
- NumPy
- Pandas
- Streamlit

## Installation

1. Open a terminal in the project folder:

```bash
cd CodeAlpha_ObjectDetection
```

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate the virtual environment.

Windows:

```bash
.venv\Scripts\activate
```

macOS or Linux:

```bash
source .venv/bin/activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Streamlit App

```bash
streamlit run app.py
```

The app opens in your browser and provides:

- Project title
- Upload Video button
- Start Webcam button
- Stop Detection button
- Confidence threshold slider
- Live FPS display
- Object count
- Detection statistics
- Download processed video button

## How It Works

### 1. Detection

`detector.py` loads YOLOv8 using the Ultralytics library. The default model is `yolov8n.pt`, which is fast and suitable for laptops. Ultralytics downloads the weights automatically on first use if they are not already available.

### 2. Tracking

`tracker.py` uses YOLOv8 tracking mode with ByteTrack. Each detected moving object receives a unique ID, so the same object can be followed across frames.

### 3. Video Processing

OpenCV reads each frame from an uploaded video or webcam stream. The frame is passed through YOLOv8 and ByteTrack, then bounding boxes, labels, confidence scores, FPS, object count, and tracking IDs are drawn on top.

### 4. Output Saving

Processed videos are saved automatically in:

```text
output_videos/
```

Uploaded videos are stored in:

```text
input_videos/
```

## Main Files

- `app.py` - Streamlit user interface
- `detector.py` - YOLOv8 detection wrapper
- `tracker.py` - ByteTrack processing, drawing, FPS, and video writer helpers
- `requirements.txt` - Python dependencies
- `README.md` - Setup and project explanation

## Usage Tips

- Lower the confidence threshold to detect more objects.
- Raise the confidence threshold to reduce false detections.
- Use `yolov8s.pt` or `yolov8m.pt` for better accuracy if your system is powerful enough.
- Use `yolov8n.pt` for faster webcam performance.
- Good lighting improves webcam detection quality.

## CodeAlpha Task Coverage

This project satisfies the required Task 4 points:

- Python project
- YOLOv8 object detection
- OpenCV webcam and video processing
- ByteTrack object tracking
- Bounding boxes, class labels, confidence scores, and unique IDs
- Webcam and uploaded video support
- Processed output video saving
- Real-time FPS display
- Object count and detection statistics
- Professional Streamlit UI
- GitHub-ready source code and documentation

## Future Improvements

- Add DeepSORT as an optional tracker
- Add class filtering
- Add screenshot capture
- Add model selector in the UI
- Add object counting by region or line crossing
- Export detection statistics as CSV
- Add Docker support


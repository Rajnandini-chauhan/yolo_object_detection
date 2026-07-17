# 🎯 Real-Time Object Detection with YOLOv8

A complete, working object detection web app built with **YOLOv8 (Ultralytics)**, **OpenCV**, and **Flask**. No authentication, no Docker — just Python.

## Features

- 🖼️ **Image detection** — upload an image, get bounding boxes, confidence scores, and a downloadable annotated image
- 🎬 **Video detection** — upload a video, get a fully annotated output video (demo-capped at 600 frames for speed)
- 📷 **Live webcam detection** — near real-time detection straight from your browser's webcam (no server-side camera access needed)
- 🔢 **Object counting** — per-class object counts shown for every mode
- Pretrained on the **COCO dataset** (80 object classes: person, car, dog, laptop, etc.) — no training required to get started

## Project Structure

```
yolo_object_detection/
├── app.py                  # Flask backend + YOLO inference logic
├── requirements.txt
├── yolov8n.pt               # Pretrained YOLOv8-nano weights (bundled)
├── templates/
│   └── index.html          # Frontend UI (tabs: image / video / webcam)
├── static/
│   ├── style.css
│   └── script.js            # Upload handling + webcam capture loop
├── uploads/                 # Temporary storage for uploaded files
└── outputs/                 # Annotated images/videos served for download
```

## Setup

```bash
cd yolo_object_detection
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

Then open **http://localhost:5000** in your browser.

> First run: if `yolov8n.pt` isn't present, Ultralytics will auto-download it (~6 MB) the first time the app starts. It's already bundled in this project so it should just work offline.

## How each mode works

### Image
Upload any `.jpg` / `.png`. The backend runs `model.predict()`, draws bounding boxes with `Results.plot()`, and returns the annotated image as base64 plus a JSON list of detections (`label`, `confidence`, `box coordinates`) and a per-class count dictionary.

### Video
Upload a video file. The backend reads it frame-by-frame with OpenCV, runs YOLO on each frame, writes annotated frames to a new `.mp4`, and returns a download link plus aggregate object counts. Capped at 600 frames in the demo (~20–25s of footage) — bump `MAX_FRAMES` in `app.py` to process longer videos (slower on CPU).

### Live Webcam
The browser (not the server) accesses your webcam via `getUserMedia`. A JS loop grabs a frame every animation tick, draws it to a hidden `<canvas>`, base64-encodes it, and POSTs it to `/detect/frame`. The server runs YOLO on that single frame and returns the annotated image, which is displayed. This avoids needing OpenCV to access a camera device on the server (which usually doesn't exist in cloud/deployed environments).

## Using your own trained model

Swap in a custom-trained model (e.g. fine-tuned on your own dataset via Ultralytics' `model.train()`):

```python
model = YOLO("path/to/your/best.pt")
```

Just replace `MODEL_PATH` in `app.py`, and the whole app — image, video, and webcam — automatically uses your custom classes.

## Notes on going "production"

This build intentionally skips auth and Docker per your request. If/when you want to harden it:
- Swap Flask's dev server for **Gunicorn/Uvicorn** behind Nginx
- Add rate limiting on `/detect/frame` (webcam mode calls it continuously)
- Move `uploads/`/`outputs/` to object storage (S3) instead of local disk for a multi-instance deployment
- Consider `yolov8s.pt` or `yolov8m.pt` for higher accuracy if you have GPU inference available (nano is optimized for speed/CPU)

## Tech Stack

`YOLOv8` · `OpenCV` · `Flask` · `Pillow` · `NumPy` · Vanilla JS/HTML/CSS (no framework needed for this one)

"""
YOLOv8 Real-Time Object Detection Web App
-------------------------------------------------
Flask backend that supports:
  1. Image upload detection
  2. Video upload detection (frame-by-frame, annotated output video)
  3. Live webcam detection (browser captures frames, POSTs to /detect/frame)
  4. Object counting per class

No authentication, no Docker — just run `python app.py` and open the browser.
"""

import base64
import io
import os
import time
import uuid
from collections import Counter

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image
from ultralytics import YOLO

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")  # nano model: fast, good for CPU/demo
CONF_THRESHOLD = 0.35

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB max upload

print("Loading YOLOv8 model... (first run downloads weights if not bundled)")
model = YOLO(MODEL_PATH if os.path.exists(MODEL_PATH) else "yolov8n.pt")
print("Model loaded:", MODEL_PATH)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def run_detection_on_frame(frame_bgr, conf=CONF_THRESHOLD):
    """Run YOLO on a single BGR frame (numpy array). Returns annotated frame + detections list."""
    results = model.predict(frame_bgr, conf=conf, verbose=False)
    r = results[0]
    annotated = r.plot()  # numpy array, BGR, with boxes drawn

    detections = []
    for box in r.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        confidence = float(box.conf[0])
        xyxy = box.xyxy[0].tolist()
        detections.append(
            {
                "label": label,
                "confidence": round(confidence, 3),
                "box": [round(v, 1) for v in xyxy],
            }
        )

    counts = dict(Counter(d["label"] for d in detections))
    return annotated, detections, counts


def frame_to_base64_jpg(frame_bgr):
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return None
    return base64.b64encode(buf).decode("utf-8")


# --------------------------------------------------------------------------
# Routes - pages
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


# --------------------------------------------------------------------------
# Routes - Image detection
# --------------------------------------------------------------------------
@app.route("/detect/image", methods=["POST"])
def detect_image():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Field name must be 'file'."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    try:
        img = Image.open(file.stream).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Could not read image: {e}"}), 400

    frame_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    t0 = time.time()
    annotated, detections, counts = run_detection_on_frame(frame_bgr)
    elapsed_ms = round((time.time() - t0) * 1000, 1)

    # Save annotated output for download
    out_name = f"{uuid.uuid4().hex}.jpg"
    out_path = os.path.join(OUTPUT_DIR, out_name)
    cv2.imwrite(out_path, annotated)

    return jsonify(
        {
            "image_base64": frame_to_base64_jpg(annotated),
            "detections": detections,
            "counts": counts,
            "total_objects": len(detections),
            "inference_ms": elapsed_ms,
            "download_url": f"/outputs/{out_name}",
        }
    )


# --------------------------------------------------------------------------
# Routes - Live webcam frame detection (browser sends one frame at a time)
# --------------------------------------------------------------------------
@app.route("/detect/frame", methods=["POST"])
def detect_frame():
    """
    Expects JSON: { "image": "data:image/jpeg;base64,...." }
    Used for live webcam mode: the browser grabs a frame from <video>,
    draws it to a <canvas>, base64-encodes it, and POSTs it here.
    """
    data = request.get_json(silent=True)
    if not data or "image" not in data:
        return jsonify({"error": "Missing 'image' field (base64 data URL)."}), 400

    b64_str = data["image"]
    if "," in b64_str:  # strip "data:image/jpeg;base64," prefix if present
        b64_str = b64_str.split(",", 1)[1]

    try:
        img_bytes = base64.b64decode(b64_str)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Could not decode frame: {e}"}), 400

    frame_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    t0 = time.time()
    annotated, detections, counts = run_detection_on_frame(frame_bgr)
    elapsed_ms = round((time.time() - t0) * 1000, 1)

    return jsonify(
        {
            "image_base64": frame_to_base64_jpg(annotated),
            "detections": detections,
            "counts": counts,
            "total_objects": len(detections),
            "inference_ms": elapsed_ms,
        }
    )


# --------------------------------------------------------------------------
# Routes - Video upload detection (processed fully, annotated video returned)
# --------------------------------------------------------------------------
@app.route("/detect/video", methods=["POST"])
def detect_video():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Field name must be 'file'."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    in_name = f"{uuid.uuid4().hex}_{file.filename}"
    in_path = os.path.join(UPLOAD_DIR, in_name)
    file.save(in_path)

    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        return jsonify({"error": "Could not open video file."}), 400

    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_name = f"{uuid.uuid4().hex}_annotated.mp4"
    out_path = os.path.join(OUTPUT_DIR, out_name)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    # Cap processing to a reasonable number of frames for a demo app
    MAX_FRAMES = 600  # ~ 20-25s of video at 24-30fps
    frame_idx = 0
    all_counts = Counter()

    t0 = time.time()
    while True:
        ret, frame = cap.read()
        if not ret or frame_idx >= MAX_FRAMES:
            break
        annotated, detections, counts = run_detection_on_frame(frame)
        for label, c in counts.items():
            all_counts[label] += c
        writer.write(annotated)
        frame_idx += 1

    cap.release()
    writer.release()
    elapsed_s = round(time.time() - t0, 1)

    return jsonify(
        {
            "download_url": f"/outputs/{out_name}",
            "frames_processed": frame_idx,
            "total_frames_in_video": total_frames,
            "processing_time_s": elapsed_s,
            "object_counts": dict(all_counts),
            "note": (
                "Processing capped at 600 frames for demo performance. "
                "Increase MAX_FRAMES in app.py for full videos."
            ),
        }
    )


# --------------------------------------------------------------------------
# Static file serving for outputs (annotated images/videos)
# --------------------------------------------------------------------------
@app.route("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

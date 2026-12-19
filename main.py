"""
Real-Time Object Detection & Tracking - YOLOv8 + ByteTrack
=============================================================
Detects and tracks objects live from a webcam (or video file / RTSP
stream) using Ultralytics YOLOv8 for detection and ByteTrack for
multi-object tracking with persistent IDs.

Run:      python main.py
Quit:     press 'q' in the video window

See README.md for setup instructions and CONFIG below for tuning.
"""

import csv
import time
import random
from datetime import datetime

import cv2
import yaml
from ultralytics import YOLO


# ============================== CONFIG ===============================
# All settings live in config.yaml (shared across all three scripts),
# not in this file. Open config.yaml to change model, thresholds, video
# source, etc. - nothing below this section needs to change for normal use.
with open("config.yaml") as _f:
    _cfg = yaml.safe_load(_f)
_shared = _cfg["shared"]
_this = _cfg["main"]

MODEL_PATH = _shared["model_path"]
DEVICE = _shared["device"]
CONFIDENCE_THRESHOLD = _shared["confidence_threshold"]
TRACKER_CONFIG = _shared["tracker_config"]
VIDEO_SOURCE = _shared["video_source"]
FRAME_SKIP = _shared["frame_skip"]
RESIZE_WIDTH = _shared["resize_width"]
PRINT_TO_CONSOLE = _shared["print_to_console"]
LOG_TO_CSV = _shared["log_to_csv"]
SHOW_FPS = _shared["show_fps"]

CSV_LOG_PATH = _this["csv_log_path"]
WINDOW_NAME = _this["window_name"]
# =======================================================================


def load_model(model_path):
    """Load a YOLOv8 model (auto-downloads pretrained weights on first use)."""
    print(f"Loading model '{model_path}' ...")
    model = YOLO(model_path)
    print("Model loaded.")
    return model


def open_video_source(source):
    """Open a webcam index, video file path, or RTSP/HTTP stream URL."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Could not open video source: {source!r}")
    return cap


def resize_frame(frame, target_width):
    """Resize a frame to target_width, preserving aspect ratio."""
    if target_width is None:
        return frame
    height, width = frame.shape[:2]
    if width == target_width:
        return frame
    scale = target_width / width
    new_size = (target_width, int(height * scale))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_LINEAR)


def track_frame(model, frame):
    """Run YOLOv8 detection + ByteTrack tracking on a single frame."""
    results = model.track(
        frame,
        conf=CONFIDENCE_THRESHOLD,
        device=DEVICE,
        tracker=TRACKER_CONFIG,
        persist=True,   # remember track state between calls, since we're
                         # feeding frames in one at a time from our own loop
                         # rather than handing YOLO a whole video at once
        verbose=False,
    )
    return results[0]


def extract_detections(result):
    """
    Pull out what we care about from one frame's tracking result: track
    ID, class name, confidence, and box coordinates for every object.
    Returns a list of dicts, one per detected object.
    """
    detections = []
    boxes = result.boxes

    # boxes.id is None until the tracker has assigned at least one ID
    # (e.g. the very first frame, or a frame with nothing detected)
    if boxes is None or boxes.id is None:
        return detections

    xyxy = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)
    track_ids = boxes.id.cpu().numpy().astype(int)

    for box, confidence, class_id, track_id in zip(xyxy, confidences, class_ids, track_ids):
        x1, y1, x2, y2 = box.astype(int)
        detections.append({
            "track_id": int(track_id),
            "class_name": result.names[int(class_id)],
            "confidence": float(confidence),
            "box": (int(x1), int(y1), int(x2), int(y2)),
        })
    return detections


def color_for_track_id(track_id):
    """Deterministic color per track ID, so the same object keeps the same box color."""
    rng = random.Random(track_id)
    return (rng.randint(60, 255), rng.randint(60, 255), rng.randint(60, 255))


def draw_detections(frame, detections):
    """Draw a bounding box and an 'ID / class / confidence' label for each detection."""
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        color = color_for_track_id(det["track_id"])
        label = f'ID {det["track_id"]}  {det["class_name"]}  {det["confidence"]:.2f}'

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_top = max(y1 - text_h - baseline - 4, 0)
        cv2.rectangle(frame, (x1, label_top), (x1 + text_w + 4, label_top + text_h + baseline + 4), color, -1)
        cv2.putText(frame, label, (x1 + 2, label_top + text_h + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def draw_fps(frame, fps):
    """Overlay the current FPS in the top-left corner."""
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)


def init_csv_logger(csv_path):
    """Open the CSV log file and write its header row."""
    csv_file = open(csv_path, mode="w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["timestamp", "frame", "track_id", "class_name", "confidence", "x1", "y1", "x2", "y2"])
    return csv_file, writer


def log_detections(frame_number, detections, csv_writer):
    """Print each detection to the console and/or write it to the CSV log."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        if PRINT_TO_CONSOLE:
            print(f'frame={frame_number} id={det["track_id"]} class={det["class_name"]} '
                  f'conf={det["confidence"]:.2f} box=({x1},{y1},{x2},{y2})')
        if csv_writer is not None:
            csv_writer.writerow([timestamp, frame_number, det["track_id"], det["class_name"],
                                  f'{det["confidence"]:.4f}', x1, y1, x2, y2])


def main():
    assert FRAME_SKIP >= 1, "FRAME_SKIP must be 1 or greater"

    model = load_model(MODEL_PATH)

    try:
        cap = open_video_source(VIDEO_SOURCE)
    except IOError as e:
        print(f"Error: {e}")
        print("Check that a webcam is connected and not in use by another app, "
              "or that VIDEO_SOURCE in the config points to a valid file/stream.")
        return

    csv_file, csv_writer = init_csv_logger(CSV_LOG_PATH) if LOG_TO_CSV else (None, None)

    frame_number = 0
    last_detections = []
    fps = 0.0
    prev_time = time.time()

    print("Running. Press 'q' in the video window to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("No more frames to read (end of stream or camera disconnected).")
                break

            frame_number += 1
            frame = resize_frame(frame, RESIZE_WIDTH)

            # Only run the (expensive) model on every FRAME_SKIP-th frame.
            # In between, we redraw the last known boxes so playback stays smooth.
            if (frame_number - 1) % FRAME_SKIP == 0:
                result = track_frame(model, frame)
                last_detections = extract_detections(result)
                log_detections(frame_number, last_detections, csv_writer)

            draw_detections(frame, last_detections)

            if SHOW_FPS:
                now = time.time()
                instant_fps = 1.0 / (now - prev_time) if now > prev_time else 0.0
                fps = fps * 0.9 + instant_fps * 0.1  # exponential smoothing so the number doesn't jitter
                prev_time = now
                draw_fps(frame, fps)

            cv2.imshow(WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("'q' pressed, exiting...")
                break
    except KeyboardInterrupt:
        print("Interrupted (Ctrl+C), exiting...")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if csv_file is not None:
            csv_file.close()
        print("Video source released and windows closed.")


if __name__ == "__main__":
    main()

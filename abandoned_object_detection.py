"""
Abandoned Object Detection - extends the YOLOv8 + ByteTrack base tracker
==========================================================================
Flags a watched-class object (backpack, suitcase, handbag, ...) that has
stayed roughly in the same spot with no person nearby for too long - the
classic airport/station "unattended baggage" pattern.

Run:      python abandoned_object_detection.py
Quit:     press 'q' in the video window

Same structure and CONFIG style as main.py, plus a small per-track state
machine (see update_abandoned_state) that watches each tracked object
over time and decides when to raise an alert.
"""

import csv
import time
import math
import random
from datetime import datetime

import cv2
import yaml
from ultralytics import YOLO


# ============================== CONFIG ===============================
# All settings live in config.yaml (shared across all three scripts).
# Open config.yaml to change model, thresholds, watched classes, etc.
with open("config.yaml") as _f:
    _cfg = yaml.safe_load(_f)
_shared = _cfg["shared"]
_this = _cfg["abandoned_object"]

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
WATCHED_CLASSES = set(_this["watched_classes"])
STATIONARY_PIXEL_THRESHOLD = _this["stationary_pixel_threshold"]
PERSON_PROXIMITY_PIXELS = _this["person_proximity_pixels"]
ABANDONED_TIME_SECONDS = _this["abandoned_time_seconds"]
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
        persist=True,
        verbose=False,
    )
    return results[0]


def extract_detections(result):
    """Pull track ID, class name, confidence, and box out of a tracking result."""
    detections = []
    boxes = result.boxes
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


# ---------------------- Abandoned-object state machine ----------------------

def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def update_abandoned_state(tracker_state, detections, now):
    """
    Update the per-track "has this been abandoned?" state machine.

    tracker_state persists across frames (created once in main()), keyed by
    track_id -> {"last_center", "unaccompanied_since", "flagged"}.

    Mutates each watched-class detection in place, adding an "abandoned"
    bool so draw_detections() can highlight it. Returns the detections that
    just became newly flagged this frame (for alerting).
    """
    person_centers = [box_center(d["box"]) for d in detections if d["class_name"] == "person"]
    newly_flagged = []

    for det in detections:
        if det["class_name"] not in WATCHED_CLASSES:
            continue

        track_id = det["track_id"]
        center = box_center(det["box"])
        state = tracker_state.setdefault(track_id, {
            "last_center": center,
            "unaccompanied_since": None,
            "flagged": False,
        })

        moved = distance(center, state["last_center"]) > STATIONARY_PIXEL_THRESHOLD
        accompanied = any(distance(center, p) < PERSON_PROXIMITY_PIXELS for p in person_centers)
        state["last_center"] = center

        if moved or accompanied:
            # It's being carried, or someone's with it - reset the clock.
            state["unaccompanied_since"] = None
            state["flagged"] = False
        else:
            if state["unaccompanied_since"] is None:
                state["unaccompanied_since"] = now
            elapsed = now - state["unaccompanied_since"]
            if elapsed >= ABANDONED_TIME_SECONDS and not state["flagged"]:
                state["flagged"] = True
                newly_flagged.append(det)

        det["abandoned"] = state["flagged"]

    return newly_flagged


def log_abandoned_alerts(newly_flagged, frame_number):
    """Print a standout alert line for each object that just got flagged."""
    for det in newly_flagged:
        x1, y1, x2, y2 = det["box"]
        print(f'*** ALERT *** frame={frame_number} id={det["track_id"]} '
              f'{det["class_name"]} left unattended for {ABANDONED_TIME_SECONDS}+s '
              f'at box=({x1},{y1},{x2},{y2})')
        # Hook a real notification here if you want one, e.g. a Slack/Discord
        # webhook POST or an SMTP email - see README for pointers.


# ------------------------------- Drawing -------------------------------

def color_for_track_id(track_id):
    """Deterministic color per track ID, so the same object keeps the same box color."""
    rng = random.Random(track_id)
    return (rng.randint(60, 255), rng.randint(60, 255), rng.randint(60, 255))


def draw_detections(frame, detections):
    """Draw a box + label for each detection; abandoned ones get a red alert box."""
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        is_abandoned = det.get("abandoned", False)

        if is_abandoned:
            color = (0, 0, 255)  # red, BGR
            label = f'ABANDONED - ID {det["track_id"]} {det["class_name"]}'
            thickness = 3
        else:
            color = color_for_track_id(det["track_id"])
            label = f'ID {det["track_id"]}  {det["class_name"]}  {det["confidence"]:.2f}'
            thickness = 2

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_top = max(y1 - text_h - baseline - 4, 0)
        cv2.rectangle(frame, (x1, label_top), (x1 + text_w + 4, label_top + text_h + baseline + 4), color, -1)
        cv2.putText(frame, label, (x1 + 2, label_top + text_h + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def draw_fps(frame, fps):
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)


# -------------------------------- Logging --------------------------------

def init_csv_logger(csv_path):
    csv_file = open(csv_path, mode="w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["timestamp", "frame", "track_id", "class_name", "confidence",
                      "x1", "y1", "x2", "y2", "abandoned"])
    return csv_file, writer


def log_detections(frame_number, detections, csv_writer):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        if PRINT_TO_CONSOLE:
            print(f'frame={frame_number} id={det["track_id"]} class={det["class_name"]} '
                  f'conf={det["confidence"]:.2f} box=({x1},{y1},{x2},{y2})')
        if csv_writer is not None:
            csv_writer.writerow([timestamp, frame_number, det["track_id"], det["class_name"],
                                  f'{det["confidence"]:.4f}', x1, y1, x2, y2, det.get("abandoned", False)])


# ---------------------------------- Main ----------------------------------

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

    tracker_state = {}   # abandoned-object state machine, keyed by track_id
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

            if (frame_number - 1) % FRAME_SKIP == 0:
                result = track_frame(model, frame)
                last_detections = extract_detections(result)

                newly_flagged = update_abandoned_state(tracker_state, last_detections, time.time())
                log_abandoned_alerts(newly_flagged, frame_number)
                log_detections(frame_number, last_detections, csv_writer)

            draw_detections(frame, last_detections)

            if SHOW_FPS:
                now = time.time()
                instant_fps = 1.0 / (now - prev_time) if now > prev_time else 0.0
                fps = fps * 0.9 + instant_fps * 0.1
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

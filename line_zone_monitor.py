"""
Line-Crossing Counter & Zone Dwell Monitor - extends the base tracker
=========================================================================
Two real-world patterns in one script, switched with a config flag:

  MODE = "line"  - counts tracked objects crossing a line you draw, split
                   by direction. Foot traffic counters, vehicle counters,
                   entry/exit counters are all this same pattern.

  MODE = "zone"  - times how long each tracked object stays inside a
                   region you draw, and flags it once that dwell time
                   passes a threshold. Checkout-queue monitoring, loitering
                   alerts, and restricted-zone intrusion (set the threshold
                   to 0 for an instant alert) are all this same pattern.

No training needed - both modes work with whatever classes your model
already knows (people, vehicles, animals, ...).

Run:      python line_zone_monitor.py
Controls: during calibration - click 2 points, 'r' to reset, 'c' to confirm
          during tracking     - 'q' to quit

Same CONFIG / function-layout style as main.py and abandoned_object_detection.py.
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
# Open config.yaml to change mode, watched classes, thresholds, etc.
with open("config.yaml") as _f:
    _cfg = yaml.safe_load(_f)
_shared = _cfg["shared"]
_this = _cfg["line_zone"]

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
MODE = _this["mode"]
WATCHED_CLASSES = set(_this["watched_classes"])
ZONE_DWELL_ALERT_SECONDS = _this["zone_dwell_alert_seconds"]
AUTO_CALIBRATE = _this["auto_calibrate"]
LINE_POINTS = tuple(tuple(p) for p in _this["line_points"])
ZONE_RECT = tuple(tuple(p) for p in _this["zone_rect"])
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


def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


# ------------------------------ Line-crossing ------------------------------

def side_of_line(point, line_a, line_b):
    """+1 or -1 depending on which side of the line A->B the point is on (0 = exactly on it)."""
    ax, ay = line_a
    bx, by = line_b
    px, py = point
    cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    if cross > 0:
        return 1
    if cross < 0:
        return -1
    return 0


def update_line_crossings(line_state, counts, detections, line_a, line_b):
    """
    Update each watched track's side-of-line, counting a crossing whenever
    it flips. line_state and counts both persist across frames (created
    once in main()). Returns the list of (track_id, class_name, direction)
    events that happened this frame.
    """
    events = []
    for det in detections:
        if det["class_name"] not in WATCHED_CLASSES:
            continue

        track_id = det["track_id"]
        side = side_of_line(box_center(det["box"]), line_a, line_b)
        if side == 0:
            continue  # exactly on the line - too rare/ambiguous to act on

        prev_side = line_state.get(track_id)
        if prev_side is not None and prev_side != side:
            direction = "forward" if (prev_side == -1 and side == 1) else "backward"
            counts[direction] += 1
            events.append((track_id, det["class_name"], direction))
        line_state[track_id] = side

    return events


def log_line_events(events, frame_number, csv_writer):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    for track_id, class_name, direction in events:
        if PRINT_TO_CONSOLE:
            print(f'frame={frame_number} id={track_id} class={class_name} crossed={direction}')
        if csv_writer is not None:
            csv_writer.writerow([timestamp, frame_number, track_id, class_name, direction])


def draw_line(frame, line_a, line_b, counts):
    cv2.line(frame, line_a, line_b, (0, 255, 255), 2)

    # small arrow at the midpoint showing which way "forward" is
    dx, dy = line_b[0] - line_a[0], line_b[1] - line_a[1]
    length = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / length, dx / length  # unit normal - points toward the "forward" side
    mid = ((line_a[0] + line_b[0]) // 2, (line_a[1] + line_b[1]) // 2)
    tip = (int(mid[0] + nx * 30), int(mid[1] + ny * 30))
    cv2.arrowedLine(frame, mid, tip, (0, 255, 255), 2, tipLength=0.35)

    cv2.putText(frame, f'Forward (arrow): {counts["forward"]}   Backward: {counts["backward"]}',
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    return frame


# --------------------------------- Zone -----------------------------------

def point_in_rect(point, rect_a, rect_b):
    x1, y1 = min(rect_a[0], rect_b[0]), min(rect_a[1], rect_b[1])
    x2, y2 = max(rect_a[0], rect_b[0]), max(rect_a[1], rect_b[1])
    px, py = point
    return x1 <= px <= x2 and y1 <= py <= y2


def update_zone_dwell(zone_state, detections, rect_a, rect_b, now):
    """
    Update dwell time for every watched track currently inside the zone.
    zone_state persists across frames, keyed by track_id -> {"entered_at", "alerted"}.
    Tags each detection in place with "dwell_seconds" and "zone_alert".
    Returns (newly_alerted_detections, count_currently_inside).
    """
    currently_inside = set()
    newly_alerted = []

    for det in detections:
        if det["class_name"] not in WATCHED_CLASSES:
            continue
        track_id = det["track_id"]
        inside = point_in_rect(box_center(det["box"]), rect_a, rect_b)

        if inside:
            currently_inside.add(track_id)
            state = zone_state.setdefault(track_id, {"entered_at": now, "alerted": False})
            dwell = now - state["entered_at"]
            det["dwell_seconds"] = dwell
            det["zone_alert"] = state["alerted"]
            if dwell >= ZONE_DWELL_ALERT_SECONDS and not state["alerted"]:
                state["alerted"] = True
                det["zone_alert"] = True
                newly_alerted.append(det)

    # leaving the zone resets the timer, so a later visit starts fresh
    for track_id in list(zone_state.keys()):
        if track_id not in currently_inside:
            del zone_state[track_id]

    return newly_alerted, len(currently_inside)


def log_zone_alerts(alerts, frame_number, csv_writer):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    for det in alerts:
        if PRINT_TO_CONSOLE:
            print(f'*** ALERT *** frame={frame_number} id={det["track_id"]} {det["class_name"]} '
                  f'in zone for {det["dwell_seconds"]:.0f}s (threshold {ZONE_DWELL_ALERT_SECONDS}s)')
        if csv_writer is not None:
            csv_writer.writerow([timestamp, frame_number, det["track_id"], det["class_name"],
                                  "alert", f'{det["dwell_seconds"]:.1f}'])


def draw_zone(frame, rect_a, rect_b, inside_count, alert_active):
    x1, y1 = min(rect_a[0], rect_b[0]), min(rect_a[1], rect_b[1])
    x2, y2 = max(rect_a[0], rect_b[0]), max(rect_a[1], rect_b[1])
    color = (0, 0, 255) if alert_active else (0, 165, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, f'In zone: {inside_count}', (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    return frame


# ------------------------------- Drawing (shared) -------------------------------

def color_for_track_id(track_id):
    rng = random.Random(track_id)
    return (rng.randint(60, 255), rng.randint(60, 255), rng.randint(60, 255))


def draw_detections(frame, detections):
    """Draw a box + label for every detection; zone-alerted ones turn red."""
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        alert = det.get("zone_alert", False)
        color = (0, 0, 255) if alert else color_for_track_id(det["track_id"])
        label = f'ID {det["track_id"]}  {det["class_name"]}  {det["confidence"]:.2f}'
        if det.get("dwell_seconds", 0) > 0:
            label += f'  {det["dwell_seconds"]:.0f}s'
        thickness = 3 if alert else 2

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


# ------------------------------- CSV logging -------------------------------

def init_csv_logger(csv_path):
    csv_file = open(csv_path, mode="w", newline="")
    writer = csv.writer(csv_file)
    if MODE == "line":
        writer.writerow(["timestamp", "frame", "track_id", "class_name", "direction"])
    else:
        writer.writerow(["timestamp", "frame", "track_id", "class_name", "event", "dwell_seconds"])
    return csv_file, writer


# ------------------------------- Calibration -------------------------------

def calibrate(cap):
    """
    Let the person click 2 points in the live video to place the line (or
    the zone's two opposite corners). Keeps playing the live feed while
    they do it. Returns [point_a, point_b], or None if they quit early.
    """
    points = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))

    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    shape_word = "line (2 points)" if MODE == "line" else "zone (2 opposite corners)"
    print(f"Click to place the {shape_word}. 'r' = reset, 'c' = confirm, 'q' = quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            return None
        frame = resize_frame(frame, RESIZE_WIDTH)
        preview = frame.copy()

        for pt in points:
            cv2.circle(preview, pt, 5, (0, 255, 255), -1)
        if len(points) == 2:
            if MODE == "line":
                cv2.line(preview, points[0], points[1], (0, 255, 255), 2)
            else:
                cv2.rectangle(preview, points[0], points[1], (0, 255, 255), 2)

        cv2.putText(preview, f"Click to set the {shape_word}  |  'r'=reset  'c'=confirm  'q'=quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(WINDOW_NAME, preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            return None
        if key == ord('r'):
            points.clear()
        if key == ord('c') and len(points) == 2:
            return points


# ---------------------------------- Main ----------------------------------

def main():
    assert FRAME_SKIP >= 1, "FRAME_SKIP must be 1 or greater"
    assert MODE in ("line", "zone"), 'MODE must be "line" or "zone"'

    model = load_model(MODEL_PATH)

    try:
        cap = open_video_source(VIDEO_SOURCE)
    except IOError as e:
        print(f"Error: {e}")
        print("Check that a webcam is connected and not in use by another app, "
              "or that VIDEO_SOURCE in the config points to a valid file/stream.")
        return

    csv_file, csv_writer = init_csv_logger(CSV_LOG_PATH) if LOG_TO_CSV else (None, None)
    cv2.namedWindow(WINDOW_NAME)

    if AUTO_CALIBRATE:
        calibration = calibrate(cap)
        if calibration is None:
            print("Calibration cancelled, exiting.")
            cap.release()
            cv2.destroyAllWindows()
            if csv_file is not None:
                csv_file.close()
            return
    else:
        calibration = list(LINE_POINTS) if MODE == "line" else list(ZONE_RECT)

    point_a, point_b = calibration

    line_state, line_counts = {}, {"forward": 0, "backward": 0}
    zone_state, zone_inside_count, zone_alert_active = {}, 0, False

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

                if MODE == "line":
                    events = update_line_crossings(line_state, line_counts, last_detections, point_a, point_b)
                    log_line_events(events, frame_number, csv_writer)
                else:
                    alerts, zone_inside_count = update_zone_dwell(zone_state, last_detections, point_a, point_b, time.time())
                    zone_alert_active = any(d.get("zone_alert") for d in last_detections)
                    log_zone_alerts(alerts, frame_number, csv_writer)

            draw_detections(frame, last_detections)
            if MODE == "line":
                draw_line(frame, point_a, point_b, line_counts)
            else:
                draw_zone(frame, point_a, point_b, zone_inside_count, zone_alert_active)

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
        if MODE == "line":
            print(f'Final counts - forward: {line_counts["forward"]}  backward: {line_counts["backward"]}')


if __name__ == "__main__":
    main()

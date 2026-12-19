# Real-Time Object Detection & Tracking (YOLOv8 + ByteTrack)

Live webcam object detection and multi-object tracking. Every detected
object gets a bounding box, class name, confidence score, and a
**persistent tracking ID** that stays the same across frames — drawn
live on the video feed, and logged to the console and a CSV file.

- **Detection:** [Ultralytics YOLOv8](https://docs.ultralytics.com/) (`yolov8n.pt` by default — fast, CPU-friendly)
- **Tracking:** ByteTrack (bundled with Ultralytics, no separate install needed)
- **Three scripts, one shared config:** `main.py` (base tracker), `abandoned_object_detection.py`
  and `line_zone_monitor.py` (extensions) all read their settings from `config.yaml`, plus a
  `dashboard.py` viewer — see [Project structure](#project-structure)

## Requirements

- Python 3.9+
- A webcam (or a video file / RTSP stream URL — see [Video source](#switching-the-video-source) below)
- Internet access the *first* time you run it, so Ultralytics can download the
  model weights (a few MB, cached locally afterwards)

## Setup

```bash
# 1. (Recommended) create a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

A window opens showing your webcam feed with bounding boxes, labels, and
an FPS counter. **Press `q`** in that window to quit — this releases the
camera and closes the window cleanly. `Ctrl+C` in the terminal also
exits gracefully.

On first run, Ultralytics will automatically download `yolov8n.pt`
(the model weights) into the project folder — this only happens once.

## Configuration

All settings for all three scripts live in **`config.yaml`** — edit that
file, not the `.py` files, for normal tuning. It has a `shared:` section
(used by every script) plus one section per script for its own settings
(`main:`, `abandoned_object:`, `line_zone:`). Each script loads this file
at startup, so a change takes effect the next time you run it.

| Setting (under `shared:`) | Default | What it does |
|---|---|---|
| `model_path` | `"yolov8n.pt"` | Which model to load. See [Choosing a model](#choosing-a-model). |
| `device` | `"cpu"` | Inference device. See [Using a GPU](#using-a-gpu) / [Faster CPU inference](#faster-cpu-inference-openvino). |
| `confidence_threshold` | `0.5` | Minimum confidence (0–1) for a detection to be kept. |
| `tracker_config` | `"bytetrack.yaml"` | Tracker config bundled with Ultralytics (`botsort.yaml` is also available). |
| `video_source` | `0` | Webcam index, video file path, or RTSP/HTTP stream URL. See below. |
| `frame_skip` | `1` | Run detection every Nth frame to save CPU; `1` = every frame. |
| `resize_width` | `640` | Resize frames to this width before inference; `null` = native resolution. |
| `print_to_console` | `true` | Print each detection as a line to the terminal. |
| `log_to_csv` | `true` | Also write each detection to a CSV file. |
| `show_fps` | `true` | Overlay a live FPS counter on the video. |

Each script's own section (`main:`, `abandoned_object:`, `line_zone:`) holds
settings only it uses — CSV filename, window title, and (for the two
extensions) the thresholds documented under [Extensions](#extensions) below.

### Switching the video source

Edit `video_source` under `shared:` in `config.yaml`:

```yaml
video_source: 0                                  # default webcam
video_source: 1                                  # a second connected camera
video_source: "videos/my_clip.mp4"               # a video file
video_source: "rtsp://user:pass@192.168.1.5/stream"  # an RTSP camera
```

### Choosing a model

`yolov8n.pt` (nano) is the default — smallest and fastest, good for CPUs.
For more accuracy at the cost of speed, swap in any of:
`yolov8s.pt`, `yolov8m.pt`, `yolov8l.pt`, `yolov8x.pt`. Just change
`model_path`; the new weights download automatically the first time.

### Using a GPU

Runs on CPU by default so it works out of the box everywhere. If you have
an NVIDIA GPU with CUDA and a CUDA-enabled build of PyTorch installed,
change in `config.yaml`:

```yaml
device: 0        # first GPU (or "cuda:0"); use [0, 1] for multiple GPUs
```

### Faster CPU inference (OpenVINO)

If you're on an Intel CPU and don't have a GPU, exporting the model to
OpenVINO gives a real speedup with zero accuracy loss and zero code
changes — measured **3.2x faster** (10.9 → 34.9 FPS) in testing on this
project. This is a one-time export, not a training step:

```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='openvino')"
```

This creates a `yolov8n_openvino_model/` folder. Point `model_path` at it
in `config.yaml`:

```yaml
model_path: "yolov8n_openvino_model/"
```

That's it — tracking, drawing, and logging all work identically, since
Ultralytics handles the format difference internally. (Plain ONNX export
was also tested and gave no meaningful speedup here, which is why this
uses OpenVINO instead — Ultralytics' own export tool recommends it
specifically for Intel CPUs.) Re-export whenever you change `model_path`
to a different base model.

### Improving FPS on slower machines

- Try [OpenVINO export](#faster-cpu-inference-openvino) first — biggest win for no cost
- Increase `frame_skip` (e.g. `2` or `3`) to run detection less often
- Lower `resize_width` (e.g. `480` or `320`)
- Keep `model_path: "yolov8n.pt"` (the fastest base model)

## Output

**Console** — one line per detection:
```
frame=42 id=3 class=person conf=0.87 box=(184,120,402,610)
```

**CSV** (`detections_log.csv` by default — set per-script via `csv_log_path`
in `config.yaml`) — one row per detection:
```
timestamp,frame,track_id,class_name,confidence,x1,y1,x2,y2
2026-07-19 16:57:51.200,1,1,person,0.8743,19,182,636,596
```

Note: `main.py` and `abandoned_object_detection.py` each write to their
*own* CSV file by default (`detections_log.csv` vs.
`abandoned_detections_log.csv`) specifically so that running one doesn't
overwrite the other's log if you've used both.

## Extensions

### Abandoned object detection (`abandoned_object_detection.py`)

A standalone script, built on the same structure as `main.py`, that flags
a backpack/handbag/suitcase left stationary with no person nearby for too
long — the classic "unattended baggage" pattern. No training required;
these are already standard COCO classes.

```bash
python abandoned_object_detection.py
```

Flagged objects get a thick red box labeled `ABANDONED`, and a `*** ALERT
***` line is printed to the console the moment something is flagged.
Tunable under `abandoned_object:` in `config.yaml`:

| Setting | Default | What it does |
|---|---|---|
| `watched_classes` | `["backpack", "handbag", "suitcase"]` | Which classes count as "objects" to watch |
| `stationary_pixel_threshold` | `25` | Max center movement (px) still considered "not moved" |
| `person_proximity_pixels` | `150` | How close a person must be to count as "with" the object |
| `abandoned_time_seconds` | `15` | How long stationary + unaccompanied before flagging (raise to ~30-60 for real use — 15 is short, for easy testing) |

To test it: place a bag down, step out of frame for `abandoned_time_seconds`,
and watch the console/video for the alert. Step back into frame next to it
and the flag should clear.

**Extending it further:** `log_abandoned_alerts()` is the hook point for a
real notification — e.g. a `requests.post()` to a Slack/Discord webhook,
or `smtplib` for an email alert, right where the `*** ALERT ***` print
currently happens.

### Line-crossing counter & zone dwell monitor (`line_zone_monitor.py`)

A standalone script covering two related real-world patterns, switched
with one config flag:

- **`MODE = "line"`** — counts tracked objects crossing a line you draw,
  split by direction. Foot traffic counters, vehicle counters, entry/exit
  counters.
- **`MODE = "zone"`** — times how long each tracked object stays inside a
  region you draw, and flags it past a threshold. Checkout-queue
  monitoring, loitering alerts, restricted-zone intrusion (set the
  threshold to `0` for an instant alert).

No training needed — works with whatever classes your model already
knows.

```bash
python line_zone_monitor.py
```

On startup (when `AUTO_CALIBRATE = True`, the default) a window opens
showing your live feed. **Click 2 points** to place the line (or the
zone's two opposite corners), then:
- `c` — confirm and start tracking
- `r` — reset your clicks and try again
- `q` — quit without starting

Once confirmed, the video window shows live counts (line mode) or how
many tracked objects are currently in the zone plus any dwell alerts
(zone mode), same style as the other two scripts.

Key settings under `line_zone:` in `config.yaml`:

| Setting | Default | What it does |
|---|---|---|
| `mode` | `"line"` | `"line"` or `"zone"` |
| `watched_classes` | `["person"]` | Which classes to count/monitor — try `["car","truck","bus","motorcycle","bicycle"]` for vehicles |
| `zone_dwell_alert_seconds` | `10` | Zone mode only — seconds inside before flagging |
| `auto_calibrate` | `true` | `false` to skip the click-to-set step and use `line_points` / `zone_rect` coordinates directly |

### Live dashboard (`dashboard.py`)

A read-only web page that polls the CSV logs the other three scripts
write and shows them in a browser, auto-refreshing every 2 seconds —
so you don't need separate terminal windows open to see what each script
is doing. It doesn't touch YOLO/OpenCV at all, so it has zero effect on
the tracking scripts' performance; run it alongside them in its own
terminal.

```bash
python dashboard.py
```

Then open **http://127.0.0.1:5000** in a browser. Each panel corresponds
to one script and shows "no data yet" until that script has actually
been run at least once:

- **Feed 01 · Detections** — total count + breakdown by class, from `main.py`
- **Feed 02 · Abandoned Objects** — how many objects have been flagged, and recent alerts, from `abandoned_object_detection.py`
- **Feed 03 · Line / Zone** — forward/backward counts (line mode) or active dwell alerts (zone mode), from `line_zone_monitor.py`

You can run the dashboard while one, two, or all three tracking scripts
are running at once (in separate terminals) — it just reads whatever CSV
files currently exist.

## Project structure

```
.
├── main.py                          # base detection + tracking app
├── abandoned_object_detection.py    # extension: unattended object alerts
├── line_zone_monitor.py             # extension: line-crossing counter + zone dwell monitor
├── dashboard.py                     # live web viewer for all three scripts' CSV logs
├── config.yaml                      # shared settings for all three tracking scripts
├── requirements.txt
└── README.md
```

`main.py` (and the two extensions, same layout) is organized as: load
`config.yaml` → `load_model()` → `open_video_source()` / `resize_frame()`
→ `track_frame()` / `extract_detections()` (detection + tracking) →
`draw_detections()` / `draw_fps()` (overlays) → `init_csv_logger()` /
`log_detections()` (logging) → `main()` (the loop that ties it all
together).

## Troubleshooting

- **`Could not open video source`** — another app may be using the
  webcam, the index may be wrong (try `1` instead of `0`), or (on
  Linux) your user may need permission to access `/dev/video0`.
- **Low FPS** — see [Improving FPS](#improving-fps-on-slower-machines) above.
- **`ImportError` mentioning `libGL` on Linux** — install system
  packages: `sudo apt-get install libgl1 libglib2.0-0`.
- **First run seems to hang** — it's likely downloading model weights;
  it needs internet access the first time only.
- **`yaml.scanner.ScannerError` or similar on startup** — a syntax mistake
  in `config.yaml` (usually inconsistent indentation, or a missing quote
  around a string). YAML is indentation-sensitive; check the line number
  in the error against the working `config.yaml` structure.
- **Dashboard panel stuck on "no data yet"** — that panel's script hasn't
  been run yet (or hasn't logged anything), or its CSV file isn't in the
  same folder as `dashboard.py`. Check `csv_log_path` in `config.yaml`
  matches where you're running things from.

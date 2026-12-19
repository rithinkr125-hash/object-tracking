# YOLOv8 Object Tracking Toolkit

A Python toolkit for real-time object tracking with YOLOv8 and ByteTrack: `main.py` (detection and tracking), `abandoned_object_detection.py`, `line_zone_monitor.py`, and a Flask `dashboard.py` that reads the CSV logs.

**Run:** `pip install -r requirements.txt`, then `python main.py` (set `video_source` in `config.yaml`), then `python dashboard.py` and open `http://127.0.0.1:5000`.

**Weights:** `yolov8n.pt` is git-ignored and downloads automatically on first use — Ultralytics fetches the pretrained file when `YOLO(model_path)` is called in `load_model()` (`main.py` line 50).

**Status:** working locally. Full setup, configuration and notes: [README.full.md](README.full.md).

![Object tracking dashboard](screenshots/object-tracking-dashboard-desktop.png)

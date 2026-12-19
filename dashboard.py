"""
Live Dashboard - reads the CSV logs the other three scripts already write,
and shows them in a browser, auto-refreshing every 2 seconds. Turns three
separate terminal windows into one page.

Run:      python dashboard.py
Then open http://127.0.0.1:5000 in a browser while any of main.py /
abandoned_object_detection.py / line_zone_monitor.py are running elsewhere
(they can run at the same time, in separate terminals - the dashboard just
reads the CSV files they're writing to).

Doesn't touch YOLO or OpenCV at all - it's a read-only viewer for the logs
your other scripts produce, so it has no effect on their performance.
"""

import csv
import os
from collections import Counter
from datetime import datetime

import yaml
from flask import Flask, jsonify, render_template_string

with open("config.yaml") as _f:
    _cfg = yaml.safe_load(_f)

DETECTIONS_CSV = _cfg["main"]["csv_log_path"]
ABANDONED_CSV = _cfg["abandoned_object"]["csv_log_path"]
LINE_ZONE_CSV = _cfg["line_zone"]["csv_log_path"]

app = Flask(__name__)


def read_csv_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def build_stats():
    detections = read_csv_rows(DETECTIONS_CSV)
    abandoned = read_csv_rows(ABANDONED_CSV)
    line_zone = read_csv_rows(LINE_ZONE_CSV)

    # --- Feed 1: main.py's raw detections ---
    class_counts = Counter(r["class_name"] for r in detections)

    # --- Feed 2: abandoned_object_detection.py ---
    # that script logs every detection every frame, so count unique track
    # IDs that were ever flagged, not raw rows (which would double count
    # the same object across many frames)
    flagged_ids_seen = set()
    recent_abandoned, seen = [], set()
    for r in reversed(abandoned):
        if r.get("abandoned") == "True":
            flagged_ids_seen.add(r["track_id"])
            if r["track_id"] not in seen:
                seen.add(r["track_id"])
                recent_abandoned.append({
                    "track_id": r["track_id"], "class_name": r["class_name"], "timestamp": r["timestamp"],
                })
        if len(recent_abandoned) >= 5:
            break

    # --- Feed 3: line_zone_monitor.py - schema depends on which MODE it ran in ---
    is_line_mode = any("direction" in r for r in line_zone)
    line_forward = sum(1 for r in line_zone if r.get("direction") == "forward")
    line_backward = sum(1 for r in line_zone if r.get("direction") == "backward")
    zone_alerts = [r for r in line_zone if r.get("event") == "alert"]

    return {
        "generated_at": datetime.now().strftime("%H:%M:%S"),
        "detections": {
            "has_data": len(detections) > 0,
            "total": len(detections),
            "by_class": dict(class_counts.most_common(8)),
        },
        "abandoned": {
            "has_data": len(abandoned) > 0,
            "flagged_count": len(flagged_ids_seen),
            "recent": recent_abandoned,
        },
        "line_zone": {
            "has_data": len(line_zone) > 0,
            "mode": "line" if is_line_mode else ("zone" if line_zone else None),
            "forward": line_forward,
            "backward": line_backward,
            "zone_alert_count": len(zone_alerts),
            "recent_zone_alerts": [
                {"track_id": r["track_id"], "class_name": r["class_name"], "dwell_seconds": r.get("dwell_seconds")}
                for r in zone_alerts[-5:]
            ],
        },
    }


@app.route("/api/stats")
def api_stats():
    return jsonify(build_stats())


@app.route("/")
def index():
    return render_template_string(PAGE_HTML)


PAGE_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tracking Ops</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#0B0F14; --panel:#121821; --panel-2:#0E141C; --border:#232E3A;
    --accent:#3FD0C9; --warn:#E8A33D; --critical:#E5484D;
    --text:#E7EDF2; --muted:#7C8B99; --muted-2:#4C5A68;
  }
  *{box-sizing:border-box;}
  body{
    margin:0; background:var(--bg); color:var(--text);
    font-family:'Inter',sans-serif; min-height:100vh;
    background-image:
      radial-gradient(circle at 15% 0%, rgba(63,208,201,0.06), transparent 40%),
      radial-gradient(circle at 85% 100%, rgba(63,208,201,0.04), transparent 40%);
  }
  header{
    display:flex; align-items:center; justify-content:space-between;
    padding:22px 28px; border-bottom:1px solid var(--border);
  }
  .brand{display:flex; align-items:center; gap:12px;}
  .brand-mark{
    width:14px; height:14px; border:2px solid var(--accent); border-radius:3px;
    transform:rotate(45deg);
  }
  h1{
    font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:19px;
    letter-spacing:0.03em; margin:0; text-transform:uppercase;
  }
  .status{display:flex; align-items:center; gap:10px; font-family:'IBM Plex Mono',monospace; font-size:12px; color:var(--muted);}
  .dot{width:8px; height:8px; border-radius:50%; background:var(--accent); box-shadow:0 0 0 0 rgba(63,208,201,0.6);}
  .dot.pulse{animation:pulse 0.6s ease-out;}
  @keyframes pulse{
    0%{box-shadow:0 0 0 0 rgba(63,208,201,0.55);}
    100%{box-shadow:0 0 0 9px rgba(63,208,201,0);}
  }
  main{padding:26px 28px 40px; max-width:1180px; margin:0 auto;}
  .grid{display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:18px;}
  .panel{
    background:linear-gradient(180deg,var(--panel),var(--panel-2));
    border:1px solid var(--border); border-radius:10px; padding:20px 22px;
    position:relative; overflow:hidden;
  }
  .panel::before{
    content:""; position:absolute; top:0; left:0; right:0; height:2px;
    background:linear-gradient(90deg,var(--accent),transparent);
    opacity:0.7;
  }
  .eyebrow{
    font-family:'IBM Plex Mono',monospace; font-size:11px; letter-spacing:0.08em;
    color:var(--muted); text-transform:uppercase; display:flex; justify-content:space-between;
  }
  .eyebrow .tag{color:var(--muted-2);}
  .big-stat{
    font-family:'IBM Plex Mono',monospace; font-weight:600; font-size:40px;
    margin:14px 0 2px; transition:opacity 0.15s ease;
  }
  .big-stat.flash{animation:flash 0.5s ease;}
  @keyframes flash{
    0%{color:var(--accent);} 100%{color:var(--text);}
  }
  .big-label{font-size:12px; color:var(--muted); margin-bottom:14px;}
  .bar-row{display:flex; align-items:center; gap:10px; margin:7px 0; font-size:13px;}
  .bar-name{width:92px; color:var(--muted); flex-shrink:0; text-transform:capitalize;}
  .bar-track{flex:1; height:6px; background:var(--panel-2); border:1px solid var(--border); border-radius:3px; overflow:hidden;}
  .bar-fill{height:100%; background:var(--accent); border-radius:3px; transition:width 0.4s ease;}
  .bar-count{font-family:'IBM Plex Mono',monospace; color:var(--text); width:34px; text-align:right;}
  .split{display:flex; gap:24px; margin:14px 0 6px;}
  .split-item .val{font-family:'IBM Plex Mono',monospace; font-size:26px; font-weight:600;}
  .split-item .lbl{font-size:11px; color:var(--muted); letter-spacing:0.04em; text-transform:uppercase;}
  .split-item.fwd .val{color:var(--accent);}
  .split-item.bwd .val{color:var(--warn);}
  ul.events{list-style:none; margin:10px 0 0; padding:0; font-family:'IBM Plex Mono',monospace; font-size:12px;}
  ul.events li{
    display:flex; justify-content:space-between; padding:6px 0;
    border-top:1px solid var(--border); color:var(--muted);
  }
  ul.events li span.id{color:var(--critical);}
  .empty{
    font-size:13px; color:var(--muted-2); padding:18px 0 4px; line-height:1.6;
  }
  .empty code{
    background:var(--panel-2); border:1px solid var(--border); border-radius:4px;
    padding:1px 6px; color:var(--accent); font-family:'IBM Plex Mono',monospace;
  }
  .alert-badge{
    display:inline-block; background:rgba(229,72,77,0.12); color:var(--critical);
    border:1px solid rgba(229,72,77,0.35); border-radius:4px; padding:1px 8px;
    font-family:'IBM Plex Mono',monospace; font-size:11px; margin-left:8px;
  }
</style>
</head>
<body>

<header>
  <div class="brand">
    <div class="brand-mark"></div>
    <h1>Tracking Ops</h1>
  </div>
  <div class="status">
    <span id="clock">--:--:--</span>
    <div class="dot" id="live-dot"></div>
    <span>LIVE</span>
  </div>
</header>

<main>
  <div class="grid">

    <section class="panel" id="panel-detections">
      <div class="eyebrow"><span>Feed 01 &middot; Detections</span><span class="tag">main.py</span></div>
      <div id="detections-body"></div>
    </section>

    <section class="panel" id="panel-abandoned">
      <div class="eyebrow"><span>Feed 02 &middot; Abandoned Objects</span><span class="tag">abandoned_object_detection.py</span></div>
      <div id="abandoned-body"></div>
    </section>

    <section class="panel" id="panel-linezone">
      <div class="eyebrow"><span>Feed 03 &middot; Line / Zone</span><span class="tag">line_zone_monitor.py</span></div>
      <div id="linezone-body"></div>
    </section>

  </div>
</main>

<script>
let previous = null;

function flashIfChanged(el, key, newVal, prevVal) {
  if (prevVal !== undefined && prevVal !== newVal) {
    el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash');
  }
}

function emptyState(cmd) {
  return `<div class="empty">No data yet &mdash; run <code>python ${cmd}</code> to start this feed.</div>`;
}

function renderDetections(d, prev) {
  const el = document.getElementById('detections-body');
  if (!d.has_data) { el.innerHTML = emptyState('main.py'); return; }
  const maxCount = Math.max(1, ...Object.values(d.by_class));
  let bars = Object.entries(d.by_class).map(([cls, n]) => `
    <div class="bar-row">
      <div class="bar-name">${cls}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${(n/maxCount*100).toFixed(0)}%"></div></div>
      <div class="bar-count">${n}</div>
    </div>`).join('');
  el.innerHTML = `
    <div class="big-stat" id="det-total">${d.total}</div>
    <div class="big-label">total detections logged</div>
    ${bars}`;
  flashIfChanged(document.getElementById('det-total'), 'total', d.total, prev && prev.total);
}

function renderAbandoned(d, prev) {
  const el = document.getElementById('abandoned-body');
  if (!d.has_data) { el.innerHTML = emptyState('abandoned_object_detection.py'); return; }
  const events = d.recent.map(r => `<li><span>${r.class_name} <span class="id">#${r.track_id}</span></span><span>${r.timestamp.split(' ')[1] || ''}</span></li>`).join('');
  el.innerHTML = `
    <div class="big-stat" id="aband-total">${d.flagged_count}</div>
    <div class="big-label">objects flagged as abandoned</div>
    <ul class="events">${events || '<li>No alerts yet - all clear.</li>'}</ul>`;
  flashIfChanged(document.getElementById('aband-total'), 'flagged_count', d.flagged_count, prev && prev.flagged_count);
}

function renderLineZone(d, prev) {
  const el = document.getElementById('linezone-body');
  if (!d.has_data) { el.innerHTML = emptyState('line_zone_monitor.py'); return; }
  if (d.mode === 'line') {
    el.innerHTML = `
      <div class="split">
        <div class="split-item fwd"><div class="val" id="lz-fwd">${d.forward}</div><div class="lbl">Forward</div></div>
        <div class="split-item bwd"><div class="val" id="lz-bwd">${d.backward}</div><div class="lbl">Backward</div></div>
      </div>
      <div class="big-label">line-crossing counts</div>`;
    flashIfChanged(document.getElementById('lz-fwd'), 'forward', d.forward, prev && prev.forward);
    flashIfChanged(document.getElementById('lz-bwd'), 'backward', d.backward, prev && prev.backward);
  } else {
    const events = d.recent_zone_alerts.map(r => `<li><span>${r.class_name} <span class="id">#${r.track_id}</span></span><span>${parseFloat(r.dwell_seconds).toFixed(0)}s</span></li>`).join('');
    el.innerHTML = `
      <div class="big-stat" id="lz-alerts">${d.zone_alert_count}${d.zone_alert_count > 0 ? '<span class="alert-badge">ACTIVE</span>' : ''}</div>
      <div class="big-label">zone dwell alerts</div>
      <ul class="events">${events || '<li>No alerts yet - all clear.</li>'}</ul>`;
    flashIfChanged(document.getElementById('lz-alerts'), 'zone_alert_count', d.zone_alert_count, prev && prev.zone_alert_count);
  }
}

async function poll() {
  try {
    const res = await fetch('/api/stats');
    const data = await res.json();

    renderDetections(data.detections, previous && previous.detections);
    renderAbandoned(data.abandoned, previous && previous.abandoned);
    renderLineZone(data.line_zone, previous && previous.line_zone);

    document.getElementById('clock').textContent = data.generated_at;
    const dot = document.getElementById('live-dot');
    dot.classList.remove('pulse'); void dot.offsetWidth; dot.classList.add('pulse');

    previous = data;
  } catch (e) {
    document.getElementById('clock').textContent = 'disconnected';
  }
}

poll();
setInterval(poll, 2000);
</script>
</body>
</html>"""


if __name__ == "__main__":
    print("Dashboard running at http://127.0.0.1:5000")
    print("Leave this running and open that URL in a browser.")
    app.run(debug=False, port=5000)

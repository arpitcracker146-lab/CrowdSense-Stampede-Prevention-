# ============================================================
#  main.py — CrowdSense (Simple Single File Version)
#  Run: python main.py
#  Then open: http://localhost:8080
# ============================================================

import cv2
import threading
import time
import base64
from datetime import datetime
from flask import Flask, Response, jsonify
from ultralytics import YOLO

# ── SETTINGS — Edit these ───────────────────────────────────
CAMERA_INDEX = 0       # 0 = laptop webcam
PORT         = 8080    # browser port

# Crowd levels — how many people triggers each level
LEVEL_LOW      = 2     # 0-2 people   = LOW
LEVEL_MODERATE = 4     # 3-4 people   = MODERATE
LEVEL_HIGH     = 6     # 5-6 people   = HIGH
                       # 7+ people    = CRITICAL

# ─────────────────────────────────────────────────────────────

app   = Flask(__name__)
model = YOLO("yolov8n.pt")

# Shared data between detector thread and web server
latest = {
    "count":     0,
    "level":     "LOW",
    "time":      "--:--:--",
    "frame_b64": ""
}
lock = threading.Lock()


def get_level(count):
    if count <= LEVEL_LOW:      return "LOW"
    if count <= LEVEL_MODERATE: return "MODERATE"
    if count <= LEVEL_HIGH:     return "HIGH"
    return "CRITICAL"


def detect_loop():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("[CAM] Camera started!")

    frame_n = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.5)
            continue

        frame_n += 1
        if frame_n % 2 != 0:   # process every 2nd frame
            continue

        # Run AI detection
        results = model(frame, classes=[0], verbose=False)
        boxes   = results[0].boxes
        count   = len(boxes)
        level   = get_level(count)

        # Color per level
        colors = {
            "LOW":      (0, 220, 80),
            "MODERATE": (0, 200, 255),
            "HIGH":     (0, 120, 255),
            "CRITICAL": (0, 0, 255),
        }
        c = colors[level]

        # Draw boxes around people
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)

        # Draw info bar on frame
        cv2.rectangle(frame, (0, 0), (280, 70), (0, 0, 0), -1)
        cv2.putText(frame, f"People: {count}", (8, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, c, 2)
        cv2.putText(frame, f"Level:  {level}", (8, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, c, 2)

        # Encode frame to base64 for browser
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        b64 = base64.b64encode(buf).decode("utf-8")

        with lock:
            latest["count"]     = count
            latest["level"]     = level
            latest["time"]      = datetime.now().strftime("%H:%M:%S")
            latest["frame_b64"] = b64

        time.sleep(0.03)

    cap.release()


# ── HTML DASHBOARD (built into this file — no templates needed!)
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CrowdSense</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #07101e; color: #b8d4f0;
       font-family: 'Segoe UI', sans-serif; min-height: 100vh; }

/* header */
.header {
  background: #0d1e35; border-bottom: 2px solid #00c8ff;
  padding: 14px 24px;
  display: flex; align-items: center; justify-content: space-between;
}
.header h1 { font-size: 1.6rem; color: #fff; letter-spacing: 3px; }
.header p  { font-size: 0.7rem; color: #00c8ff; letter-spacing: 2px; margin-top: 2px; }
.live { display: flex; align-items: center; gap: 8px;
        font-size: 0.8rem; color: #00c8ff; }
.dot  { width: 9px; height: 9px; border-radius: 50%;
        background: #00e676; animation: blink 1s infinite; }
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.1} }

/* layout */
.body { display: grid; grid-template-columns: 1fr 320px;
        gap: 16px; padding: 16px; max-width: 1200px; margin: auto; }

/* panels */
.panel { background: #0d1e35; border: 1px solid #1a3050;
         border-radius: 12px; overflow: hidden; }
.panel-title {
  padding: 10px 16px; background: #091628;
  border-bottom: 1px solid #1a3050;
  font-size: 0.72rem; color: #00c8ff;
  letter-spacing: 2px; text-transform: uppercase;
}

/* video */
#cam { width: 100%; display: block; background: #000;
       aspect-ratio: 4/3; object-fit: cover; }

/* density bar */
.bar-wrap { padding: 14px 16px; }
.bar-label { display: flex; justify-content: space-between;
             font-size: 0.68rem; color: #4a6580; margin-bottom: 8px; }
.bar-track { height: 14px; background: #0a111c;
             border-radius: 7px; overflow: hidden;
             border: 1px solid #1a3050; }
.bar-fill  { height: 100%; width: 0%; border-radius: 7px;
             transition: width 0.6s ease, background 0.6s ease; }
.zones { display: flex; justify-content: space-between;
         font-size: 0.6rem; color: #243040; margin-top: 4px; }

/* status card */
.status-body { padding: 20px; text-align: center; }
.level-box {
  padding: 20px; border-radius: 10px;
  border: 2px solid #1a3050; margin-bottom: 14px;
  transition: all 0.5s;
}
.big-num { font-size: 4rem; font-weight: 700;
           font-family: monospace; line-height: 1; }
.sub     { font-size: 0.65rem; letter-spacing: 3px;
           color: #4a6580; margin: 4px 0 8px; }
.lvl-txt { font-size: 1.1rem; font-weight: 700;
           letter-spacing: 4px; }

/* colors per level */
.LOW      { border-color:#00e676; }
.MODERATE { border-color:#ffc400; }
.HIGH     { border-color:#ff6d00; }
.CRITICAL { border-color:#ff1744;
            animation: ring 0.8s infinite; }
@keyframes ring {
  0%,100%{ box-shadow:0 0 0 0 rgba(255,23,68,.5); }
  50%    { box-shadow:0 0 0 12px rgba(255,23,68,0); }
}
.cLOW      { color: #00e676; }
.cMODERATE { color: #ffc400; }
.cHIGH     { color: #ff6d00; }
.cCRITICAL { color: #ff1744; }

/* meta rows */
.meta { text-align: left; }
.mrow { display: flex; justify-content: space-between;
        padding: 8px 0; border-bottom: 1px solid #0d1e30;
        font-size: 0.75rem; }
.mrow:last-child { border-bottom: none; }
.mk { color: #4a6580; }
.mv { color: #b8d4f0; font-family: monospace; }

/* alert banner */
.alert { margin-top: 14px; padding: 10px;
         border-radius: 8px; font-size: 0.78rem;
         text-align: center; display: none; }
.alert.show { display: block; }
.alert-ok  { background:rgba(0,230,118,.07);
             border:1px solid #00e676; color:#00e676; }
.alert-bad { background:rgba(255,23,68,.08);
             border:1px solid #ff1744; color:#ff1744; }

/* legend */
.legend { display: grid; grid-template-columns:1fr 1fr;
          gap:6px; padding:14px 16px;
          border-top:1px solid #1a3050; }
.lrow { display:flex; align-items:center; gap:8px;
        font-size:0.68rem; color:#4a6580; }
.ldot { width:9px; height:9px; border-radius:50%; }

/* stats row */
.stats { display:grid; grid-template-columns:repeat(3,1fr);
         gap:12px; margin-top:16px; }
.stat { background:#0d1e35; border:1px solid #1a3050;
        border-radius:10px; padding:14px; text-align:center; }
.sval { font-family:monospace; font-size:2rem;
        font-weight:700; color:#00c8ff; }
.slbl { font-size:0.6rem; letter-spacing:2px;
        color:#4a6580; margin-top:4px;
        text-transform:uppercase; }

footer { text-align:center; padding:16px;
         font-size:0.65rem; color:#1e3044;
         letter-spacing:2px; }
</style>
</head>
<body>

<div class="header">
  <div>
    <h1>👁 CROWDSENSE</h1>
    <p>STAMPEDE PREVENTION · AI CLUB PIEMR · CODESTORM 2026</p>
  </div>
  <div class="live">
    <div class="dot"></div>
    <span id="clock">--:--:--</span>
  </div>
</div>

<div class="body">

  <!-- LEFT: Camera + Bar -->
  <div>
    <div class="panel">
      <div class="panel-title">📷 Live CCTV Feed — Main Gate</div>
      <img id="cam" src="/frame" alt="feed"/>
      <div class="bar-wrap">
        <div class="bar-label">
          <span>CROWD DENSITY</span>
          <span id="pct">0%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" id="bar"></div>
        </div>
        <div class="zones">
          <span>LOW</span><span>MODERATE</span>
          <span>HIGH</span><span>CRITICAL</span>
        </div>
      </div>
    </div>

    <div class="stats">
      <div class="stat">
        <div class="sval" id="s-count">0</div>
        <div class="slbl">Current</div>
      </div>
      <div class="stat">
        <div class="sval" id="s-peak">0</div>
        <div class="slbl">Peak</div>
      </div>
      <div class="stat">
        <div class="sval" id="s-up">00:00</div>
        <div class="slbl">Uptime</div>
      </div>
    </div>
  </div>

  <!-- RIGHT: Status -->
  <div class="panel">
    <div class="panel-title">📊 Density Status</div>
    <div class="status-body">
      <div class="level-box LOW" id="box">
        <div class="sub">PEOPLE DETECTED</div>
        <div class="big-num cLOW" id="num">—</div>
        <div class="lvl-txt cLOW" id="lvl">CONNECTING…</div>
      </div>
      <div class="meta">
        <div class="mrow">
          <span class="mk">Last Update</span>
          <span class="mv" id="t">—</span>
        </div>
        <div class="mrow">
          <span class="mk">AI Model</span>
          <span class="mv">YOLOv8n</span>
        </div>
        <div class="mrow">
          <span class="mk">Camera</span>
          <span class="mv">Webcam · Gate</span>
        </div>
      </div>
      <div class="alert alert-ok show" id="banner">
        ✅ Within Safe Limits
      </div>
    </div>
    <div class="legend">
      <div class="lrow">
        <div class="ldot" style="background:#00e676"></div>Low 0–2
      </div>
      <div class="lrow">
        <div class="ldot" style="background:#ffc400"></div>Moderate 3–4
      </div>
      <div class="lrow">
        <div class="ldot" style="background:#ff6d00"></div>High 5–6
      </div>
      <div class="lrow">
        <div class="ldot" style="background:#ff1744"></div>Critical 7+
      </div>
    </div>
  </div>

</div>

<footer>CROWDSENSE v1.0 · AI Club PIEMR · Smart Cities · CODESTORM 2026</footer>

<script>
const C = {
  LOW:'#00e676', MODERATE:'#ffc400',
  HIGH:'#ff6d00', CRITICAL:'#ff1744'
};
let peak = 0, start = Date.now();

// Clock
setInterval(()=>{
  document.getElementById('clock').textContent
    = new Date().toLocaleTimeString();
}, 1000);

// Uptime
setInterval(()=>{
  const s  = Math.floor((Date.now()-start)/1000);
  const mm = String(Math.floor(s/60)).padStart(2,'0');
  const ss = String(s%60).padStart(2,'0');
  document.getElementById('s-up').textContent = mm+':'+ss;
},1000);

function pct(n){
  if(n<=2)  return (n/2)*25;
  if(n<=4)  return 25+((n-2)/2)*25;
  if(n<=6)  return 50+((n-4)/2)*25;
  return Math.min(100, 75+((n-6)/4)*25);
}

// Fetch data every second
async function tick(){
  try{
    const d = await fetch('/data').then(r=>r.json());
    const col = C[d.level];
    const p   = pct(d.count);

    document.getElementById('num').textContent   = d.count;
    document.getElementById('num').className     = 'big-num c'+d.level;
    document.getElementById('lvl').textContent   = d.level;
    document.getElementById('lvl').className     = 'lvl-txt c'+d.level;
    document.getElementById('box').className     = 'level-box '+d.level;
    document.getElementById('t').textContent     = d.time;
    document.getElementById('s-count').textContent = d.count;

    const bar = document.getElementById('bar');
    bar.style.width      = p+'%';
    bar.style.background = col;
    document.getElementById('pct').textContent  = Math.round(p)+'%';

    if(d.count > peak){ peak = d.count;
      document.getElementById('s-peak').textContent = peak; }

    const b = document.getElementById('banner');
    if(d.level==='HIGH'||d.level==='CRITICAL'){
      b.textContent = '🚨 ALERT! High crowd density!';
      b.className   = 'alert alert-bad show';
    } else {
      b.textContent = '✅ Within Safe Limits';
      b.className   = 'alert alert-ok show';
    }
  }catch(e){}
}

// Refresh camera frame every 150ms
function refreshCam(){
  document.getElementById('cam').src = '/frame?t='+Date.now();
}

setInterval(tick, 1000);
setInterval(refreshCam, 150);
tick();
</script>
</body>
</html>
"""


# ── FLASK ROUTES ─────────────────────────────────────────────

@app.route("/")
def index():
    return DASHBOARD_HTML

@app.route("/data")
def data():
    with lock:
        return jsonify({
            "count": latest["count"],
            "level": latest["level"],
            "time":  latest["time"],
        })

@app.route("/frame")
def frame():
    with lock:
        b64 = latest["frame_b64"]
    if not b64:
        # Return tiny blank image if camera not ready yet
        blank = base64.b64decode(
            "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoH"
            "BwYIDAoMCwsKCwsNCxAQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/wAAR"
            "CAABAAEDASIAAhEBAxEB/8QAFAABAAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAA"
            "AAAAAAAAAAAAAAD/xAAUAQEAAAAAAAAAAAAAAAAAAAAA/8QAFBEBAAAAAAAAAAAAA"
            "AAAAAAAP/aAAwDAQACEQMRAD8AJQAB/9k="
        )
        return Response(blank, mimetype="image/jpeg")
    img = base64.b64decode(b64)
    return Response(img, mimetype="image/jpeg")


# ── START ────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  👁  CROWDSENSE — Starting up...")
    print("=" * 50)

    # Start camera + AI in background
    t = threading.Thread(target=detect_loop, daemon=True)
    t.start()

    print(f"\n  ✅ Open this in Chrome: http://localhost:{PORT}\n")

    app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False)

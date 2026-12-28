import time
from collections import deque

import cv2
from flask import Flask, Response, render_template_string
from ultralytics import YOLO

from db import init_db, log_event, get_events
from risk import risk_score, risk_level
from alarm import trigger_alarm

app = Flask(__name__)
init_db()
model = YOLO("best.pt")

# Restricted zone: left, top, right, bottom
ZX1, ZY1, ZX2, ZY2 = 320, 0, 640, 480

NEAR_MARGIN = 60    # pixels: how close counts as "near a machine"
LOG_EVERY = 5       # seconds between saved events

COLORS = {
    "LOW": (0, 200, 0),
    "MEDIUM": (0, 255, 255),
    "HIGH": (0, 165, 255),
    "CRITICAL": (0, 0, 255),
}


def center_inside(inner, outer):
    cx = (inner[0] + inner[2]) // 2
    cy = (inner[1] + inner[3]) // 2
    return outer[0] < cx < outer[2] and outer[1] < cy < outer[3]


def boxes_near(a, b, margin):
    """True if box a touches or is within 'margin' pixels of box b."""
    return not (a[2] + margin < b[0] or b[2] + margin < a[0] or
                a[3] + margin < b[1] or b[3] + margin < a[1])


def generate_frames():
    """Read the camera, run the safety checks, send each frame to the browser."""
    cap = cv2.VideoCapture(0)
    recent = deque(maxlen=10)
    last_log_time = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model(frame, conf=0.4, verbose=False)
            annotated = results[0].plot()
            cv2.rectangle(annotated, (ZX1, ZY1), (ZX2, ZY2), (0, 0, 255), 3)

            persons, no_helmets, no_vests, machines = [], [], [], []
            for box in results[0].boxes:
                name = model.names[int(box.cls)]
                b = tuple(map(int, box.xyxy[0].tolist()))
                if name == "Person":
                    persons.append(b)
                elif name == "NO-Hardhat":
                    no_helmets.append(b)
                elif name == "NO-Safety Vest":
                    no_vests.append(b)
                elif name in ("machinery", "vehicle"):
                    machines.append(b)

            frame_score = 0
            details = []
            for p in persons:
                cx = (p[0] + p[2]) // 2
                cy = (p[1] + p[3]) // 2
                no_helmet = any(center_inside(h, p) for h in no_helmets)
                no_vest = any(center_inside(v, p) for v in no_vests)
                in_zone = ZX1 < cx < ZX2 and ZY1 < cy < ZY2
                near_machine = any(boxes_near(p, m, NEAR_MARGIN) for m in machines)

                s = risk_score(no_helmet, no_vest, in_zone, near_machine)
                if s > frame_score:
                    frame_score = s
                    details = []
                    if no_helmet: details.append("no helmet")
                    if no_vest: details.append("no vest")
                    if in_zone: details.append("danger zone")
                    if near_machine: details.append("near machine")

            recent.append(frame_score)
            smooth_score = round(sum(recent) / len(recent))
            level = risk_level(smooth_score)
            color = COLORS[level]

            if level in ("HIGH", "CRITICAL") and details:
                trigger_alarm(level)
                if time.time() - last_log_time > LOG_EVERY:
                    log_event(level, ", ".join(details))
                    last_log_time = time.time()

            cv2.putText(annotated, f"RISK: {level}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
            if smooth_score > 0 and details:
                cv2.putText(annotated, ", ".join(details), (20, 85),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            ok2, buffer = cv2.imencode(".jpg", annotated)
            if not ok2:
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buffer.tobytes() + b"\r\n")
    finally:
        cap.release()


PAGE = """
<!doctype html>
<html>
<head>
  <title>Industrial Safety Dashboard</title>
  <style>
    body { font-family: Arial, sans-serif; background: #111; color: #eee; margin: 30px; }
    h1 { margin-bottom: 5px; }
    img { max-width: 100%; border: 2px solid #333; border-radius: 6px; }
    table { border-collapse: collapse; width: 100%; margin-top: 20px; }
    th, td { padding: 10px; border-bottom: 1px solid #333; text-align: left; }
    th { background: #222; }
    .HIGH { color: #ffa500; font-weight: bold; }
    .CRITICAL { color: #ff4444; font-weight: bold; }
  </style>
</head>
<body>
  <h1>Industrial Safety Dashboard</h1>
  <p>Live camera</p>
  <img src="/video" alt="Live camera">
  <h2>Latest incidents</h2>
  <table>
    <thead><tr><th>Time</th><th>Level</th><th>Reason</th></tr></thead>
    <tbody id="rows"></tbody>
  </table>
  <script>
    async function refreshTable() {
      try {
        const r = await fetch("/table");
        document.getElementById("rows").innerHTML = await r.text();
      } catch (e) {}
    }
    refreshTable();
    setInterval(refreshTable, 3000);
  </script>
</body>
</html>
"""

ROWS = """
{% for time, level, reason in events %}
<tr>
  <td>{{ time }}</td>
  <td class="{{ level }}">{{ level }}</td>
  <td>{{ reason }}</td>
</tr>
{% endfor %}
{% if not events %}<tr><td colspan="3">No incidents yet.</td></tr>{% endif %}
"""


@app.route("/")
def home():
    return render_template_string(PAGE)


@app.route("/video")
def video():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/table")
def table():
    return render_template_string(ROWS, events=get_events(20))


if __name__ == "__main__":
    app.run(debug=False, threaded=True)
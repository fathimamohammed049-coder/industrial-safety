import time
from collections import deque
from ultralytics import YOLO
import cv2
from risk import risk_score, risk_level
from db import init_db, log_event

model = YOLO("best.pt")
cap = cv2.VideoCapture(0)
init_db()

# Restricted zone: left, top, right, bottom
ZX1, ZY1, ZX2, ZY2 = 320, 0, 640, 480

COLORS = {
    "LOW": (0, 200, 0),
    "MEDIUM": (0, 255, 255),
    "HIGH": (0, 165, 255),
    "CRITICAL": (0, 0, 255),
}

recent = deque(maxlen=10)
last_log_time = 0          # when we last saved an event
LOG_EVERY = 5              # seconds between saved events


def center_inside(inner, outer):
    cx = (inner[0] + inner[2]) // 2
    cy = (inner[1] + inner[3]) // 2
    return outer[0] < cx < outer[2] and outer[1] < cy < outer[3]


while True:
    ok, frame = cap.read()
    if not ok:
        break

    results = model(frame, conf=0.4, verbose=False)
    annotated = results[0].plot()
    cv2.rectangle(annotated, (ZX1, ZY1), (ZX2, ZY2), (0, 0, 255), 3)

    persons, no_helmets, no_vests = [], [], []
    for box in results[0].boxes:
        name = model.names[int(box.cls)]
        b = tuple(map(int, box.xyxy[0].tolist()))
        if name == "Person":
            persons.append(b)
        elif name == "NO-Hardhat":
            no_helmets.append(b)
        elif name == "NO-Safety Vest":
            no_vests.append(b)

    frame_score = 0
    details = []
    for p in persons:
        cx = (p[0] + p[2]) // 2
        cy = (p[1] + p[3]) // 2
        no_helmet = any(center_inside(h, p) for h in no_helmets)
        no_vest = any(center_inside(v, p) for v in no_vests)
        in_zone = ZX1 < cx < ZX2 and ZY1 < cy < ZY2

        s = risk_score(no_helmet, no_vest, in_zone)
        if s > frame_score:
            frame_score = s
            details = []
            if no_helmet: details.append("no helmet")
            if no_vest: details.append("no vest")
            if in_zone: details.append("danger zone")

    recent.append(frame_score)
    smooth_score = round(sum(recent) / len(recent))
    level = risk_level(smooth_score)
    color = COLORS[level]

    # save serious incidents, at most once every 5 seconds
    if level in ("HIGH", "CRITICAL") and details:
        if time.time() - last_log_time > LOG_EVERY:
            log_event(level, ", ".join(details))
            last_log_time = time.time()
            print("SAVED:", level, details)

    cv2.putText(annotated, f"RISK: {level}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
    if smooth_score > 0 and details:
        cv2.putText(annotated, ", ".join(details), (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Safety", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
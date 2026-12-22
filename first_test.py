from ultralytics import YOLO
import cv2

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(0)

# Restricted zone: left, top, right, bottom (right half of a 640x480 frame)
ZX1, ZY1, ZX2, ZY2 = 320, 0, 640, 480

while True:
    ok, frame = cap.read()
    if not ok:
        break

    results = model(frame, verbose=False)
    annotated = results[0].plot()

    # draw the restricted zone in red
    cv2.rectangle(annotated, (ZX1, ZY1), (ZX2, ZY2), (0, 0, 255), 3)

    status = "SAFE"
    for box in results[0].boxes:
        name = model.names[int(box.cls)]
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        if name == "person":
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            # draw a yellow dot at the point we test
            cv2.circle(annotated, (cx, cy), 8, (0, 255, 255), -1)

            if ZX1 < cx < ZX2 and ZY1 < cy < ZY2:
                status = "DANGER ZONE!"
                print("WARNING: person inside restricted zone!")

    color = (0, 0, 255) if status != "SAFE" else (0, 200, 0)
    cv2.putText(annotated, status, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    cv2.imshow("Safety", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
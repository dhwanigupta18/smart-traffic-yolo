from ultralytics import YOLO
import cv2

model = YOLO("models/traffic_model.pt")

cap = cv2.VideoCapture(0)

line_y = 300
vehicle_count = 0
counted_ids = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True)

    boxes = results[0].boxes
    annotated_frame = results[0].plot()

    if boxes is not None and boxes.id is not None:
        for box, track_id in zip(boxes.xyxy, boxes.id):
            x1, y1, x2, y2 = map(int, box)
            track_id = int(track_id)

            center_y = (y1 + y2) // 2

            if center_y > line_y and track_id not in counted_ids:
                vehicle_count += 1
                counted_ids.add(track_id)

    cv2.line(annotated_frame, (0, line_y), (800, line_y), (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"Count: {vehicle_count}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Traffic Monitoring System", annotated_frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()

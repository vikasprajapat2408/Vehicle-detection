from ultralytics import YOLO
import cv2
from sort import Sort

model = YOLO("yolov8n.pt")
tracker = Sort()

cap = cv2.VideoCapture("cctv.mp4")

COUNT_LINE_Y = 350
counted_ids = set()

counts = {"Light": 0, "Medium": 0, "Heavy": 0}

CLASS_MAP = {
    "motorcycle": "Light",
    "car": "Light",
    "van": "Medium",
    "bus": "Heavy",
    "truck": "Heavy"
}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]
    detections = []

    for box in results.boxes:
        cls = model.names[int(box.cls)]
        if cls in CLASS_MAP:
            x1, y1, x2, y2 = box.xyxy[0]
            conf = box.conf.item()
            detections.append([x1, y1, x2, y2, conf])

    tracks = tracker.update(detections)

    for track in tracks:
        x1, y1, x2, y2, track_id = track
        cy = int((y1 + y2) / 2)

        if cy > COUNT_LINE_Y and track_id not in counted_ids:
            counted_ids.add(track_id)
            vehicle_type = CLASS_MAP[cls]
            counts[vehicle_type] += 1
            print("Counted:", vehicle_type)

    cv2.line(frame, (0, COUNT_LINE_Y), (frame.shape[1], COUNT_LINE_Y), (0, 255, 0), 2)
    cv2.imshow("Vehicle Counter", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

print("Final counts:", counts)

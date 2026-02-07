from ultralytics import YOLO
import cv2
import numpy as np
import math
from sort import Sort

model = YOLO("yolov8n.pt")
tracker = Sort()

cap = cv2.VideoCapture("cctv.mp4")

COUNT_LINE_Y = 350
counted_ids = set()
counts = {"Light": 0, "Medium": 0, "Heavy": 0}

# "person" is NOT in this list, so it will be ignored.
CLASS_MAP = {
    "motorcycle": "Light",
    "car": "Medium",
    "van": "Medium",
    "bus": "Heavy",
    "truck": "Heavy"
}

# A dictionary to remember which ID belongs to which type (e.g., {1: 'Light'})
id_to_type_map = {}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False, conf=0.3)[0]
    detections = []
    
    # We will store the center points of current detections to match them with tracks later
    current_frame_objects = [] 

    for box in results.boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]

        # 1. FILTER: Only process if it is a vehicle in our map (Ignores Persons)
        if cls_name in CLASS_MAP:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf.item()
            
            # Save detection for the tracker
            detections.append([x1, y1, x2, y2, conf])
            
            # Calculate center and save type for matching
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            vehicle_type = CLASS_MAP[cls_name]
            current_frame_objects.append(((cx, cy), vehicle_type))

    # Update Tracker
    if len(detections) == 0:
        tracks = tracker.update(np.empty((0, 5)))
    else:
        tracks = tracker.update(np.array(detections))

    for track in tracks:
        x1, y1, x2, y2, track_id = track
        track_id = int(track_id)
        
        tx, ty = (x1 + x2) / 2, (y1 + y2) / 2  # Track center

        # 2. MATCHING LOGIC: Find which original detection is closest to this track
        # This recovers the "Type" (Light/Medium/Heavy) for the Track ID
        closest_type = None
        min_dist = float('inf')
        
        for (dcx, dcy), v_type in current_frame_objects:
            dist = math.hypot(tx - dcx, ty - dcy)
            if dist < min_dist and dist < 50: # Threshold of 50 pixels
                min_dist = dist
                closest_type = v_type
        
        # If we found a match, update our history map
        if closest_type:
            id_to_type_map[track_id] = closest_type

        # Retrieve the type from history (if we know it)
        display_type = id_to_type_map.get(track_id, "Unknown")

        # Draw Box and Type
        color = (0, 255, 0) # Green
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(frame, f"{track_id} {display_type}", (int(x1), int(y1) - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Counting Logic
        if ty > COUNT_LINE_Y and track_id not in counted_ids:
            if display_type in counts:
                counted_ids.add(track_id)
                counts[display_type] += 1
                
                # 3. PRINT THE SPECIFIC TYPE
                print(f"Counted ID {track_id}: {display_type}")

    cv2.line(frame, (0, COUNT_LINE_Y), (frame.shape[1], COUNT_LINE_Y), (0, 0, 255), 2)
    
    # Display counts on screen
    cv2.putText(frame, str(counts), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
    
    cv2.imshow("Vehicle Counter", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
print("Final counts:", counts)
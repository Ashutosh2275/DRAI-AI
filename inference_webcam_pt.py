# inference_webcam_pt.py
# ✅ Test YOLOv8n .pt model using webcam and display detections in real-time.

import cv2
import torch
from ultralytics import YOLO

# === CONFIGURATION ===
MODEL_PATH = "runs/detect/draiv3_final/weights/best.pt"
CLASS_NAMES = ["person", "helmet", "fire"]
CONFIDENCE_THRESHOLD = 0.3
# ======================

def main():
    print("🔁 Loading YOLOv8n .pt model...")
    model = YOLO(MODEL_PATH)

    print("📷 Starting webcam...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ ERROR: Webcam could not be opened.")
        return

    print("✅ Webcam opened. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ ERROR: Failed to read frame from webcam.")
            break

        # Inference
        results = model.predict(source=frame, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]

        for box in results.boxes:
            cls_id = int(box.cls)
            conf = float(box.conf)
            label = f"{CLASS_NAMES[cls_id]} {conf:.2f}"

            x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box
            color = (0, 255, 0)  # Green box

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow("🔍 DRAI - YOLOv8n .pt Inference", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("👋 Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
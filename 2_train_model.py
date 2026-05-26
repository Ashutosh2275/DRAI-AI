# 2_train_model.py
# Final version — YOLOv8n model trained for Raspberry Pi Zero 2 W deployment

from ultralytics import YOLO
import os
import torch

# === CONFIGURATION ===
DATASET_YAML = os.path.join("data", "unified_dataset", "final_dataset.yaml")
MODEL_ARCH = "yolov8n.pt"  # nano model for small devices
EPOCHS = 100
IMG_SIZE = 416
BATCH_SIZE = 16
DEVICE = 0 if torch.cuda.is_available() else "cpu"
PROJECT_NAME = "draiv3_final"
# ======================

def main():
    print(f"\n🚀 Training YOLOv8n on device: {DEVICE}\n")

    model = YOLO(MODEL_ARCH)

    model.train(
        data=DATASET_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        project="runs/detect",
        name=PROJECT_NAME,
        exist_ok=True,

        # Augmentations (lightweight but effective)
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0, translate=0.1, scale=0.5, shear=5.0,
        mosaic=1.0, mixup=0.1, copy_paste=0.1,
        fliplr=0.5, flipud=0.0, perspective=0.0
    )

    print("\n✅ Training complete. You can now test using best.pt")
    print("Located at: runs/detect/draiv3_final/weights/best.pt")

if __name__ == "__main__":
    main()
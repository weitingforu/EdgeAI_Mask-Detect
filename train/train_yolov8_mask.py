from ultralytics import YOLO
from multiprocessing import freeze_support

def main():
    model = YOLO("yolov8s.pt")

    model.train(
        data="C:/FinalProject_EdgeAI/dataset/data.yaml",
        epochs=150,
        patience=30,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        mosaic=0.0,
        seed=42,
        project="runs_mask",
        name="yolov8s_mask3_openvino"
    )

if __name__ == "__main__":
    freeze_support()
    main()
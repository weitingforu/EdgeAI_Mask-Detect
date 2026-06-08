from ultralytics import YOLO

model = YOLO(r"C:/FinalProject_EdgeAI/best.pt")

model.export(
    format="openvino",
    imgsz=640
)
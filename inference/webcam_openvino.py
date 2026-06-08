import cv2
import time
from ultralytics import YOLO

model = YOLO(r"C:/FinalProject_EdgeAI/best_openvino_model")

class_names = {
    0: "correct_mask",
    1: "incorrect_mask",
    2: "no_mask"
}

colors = {
    0: (0, 255, 0),      # 綠色
    1: (0, 255, 255),    # 黃色
    2: (0, 0, 255)       # 紅色
}

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("無法開啟筆電內建鏡頭，請確認相機權限或改用 source=1")
    raise SystemExit

prev_time = time.time()

while True:
    ret, frame = cap.read()

    if not ret:
        print("無法讀取鏡頭畫面")
        break

    results = model.predict(
        source=frame,
        imgsz=640,
        conf=0.25,
        device="intel:cpu",
        verbose=False
    )

    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            label = f"{class_names[cls_id]} {conf:.2f}"
            color = colors.get(cls_id, (255, 255, 255))

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

    cv2.putText(
        frame,
        f"FPS: {fps:.2f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2
    )

    cv2.imshow("OpenVINO Mask Detection", frame)

    # 按 q 離開
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
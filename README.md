# Edge AI Mask Wearing Detection with YOLOv8 and OpenVINO

本專題實作一套基於 YOLOv8 與 OpenVINO 的離線邊緣端口罩配戴狀態辨識系統。系統可透過筆電內建鏡頭即時辨識三種狀態：

- correct_mask：正確配戴
- incorrect_mask：錯誤配戴
- no_mask：未配戴

## Project Features

- 使用 YOLOv8s Detect 模型訓練口罩配戴狀態偵測模型
- 整合 Kaggle、Roboflow 與自建筆電鏡頭資料
- 將 best.pt 匯出為 OpenVINO 模型
- 使用 OpenVINO 在 Intel CPU 上進行本機端推論
- 支援筆電內建鏡頭即時偵測
- 推論階段不依賴 NVIDIA GPU，也不需連接網路

## Dataset

本專題使用以下資料來源：

1. Kaggle Face Mask Detection
2. Roboflow Wearing Mask Incorrectly Dataset
3. 自建筆電鏡頭資料

所有資料集皆統一成三個類別：

```yaml
0: correct_mask
1: incorrect_mask
2: no_mask
```
## Code
1. Train: /train/train_yolov8_mask.py
2. YOLO to OpenVINO: export_to_openvino.py
3. Inference: /inference/webcam_openvino.py
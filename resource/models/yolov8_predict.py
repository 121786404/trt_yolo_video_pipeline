#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# YOLOv8 (ultralytics) 推理参考脚本 —— 用于和本项目 C++ engine 的检测结果对照。
#
# 与 C++ 推理(YoloDetectionInfer)对齐的关键参数：
#   - imgsz=(352, 640)   : 模型输入 H×W，对应引擎 yolov8s.640x352.b32.engine（宽640 高352）
#   - conf=0.25          : 置信度阈值（同 config_threshold）
#   - iou=0.5            : NMS IoU 阈值（同 nms_threshold）
#   - agnostic_nms=False : class-aware NMS（默认）——与 C++ 后处理 nms_kernel 一致
#                          (同类抑制、跨类保留；故 car/truck 边界目标会出现重叠框，属预期行为)
#
# 用法:
#   python3 yolov8_predict.py [图片路径] [输出目录]
# 默认对 ../test_img/highway.jpg 推理，结果存到 ./pred_out/
#
import os
import sys

from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))

img = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "../test_img/highway.jpg")
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "pred_out")

model = YOLO(os.path.join(HERE, "yolov8s.pt"))
results = model.predict(
    img,
    imgsz=(352, 640),     # H, W —— 对齐 C++ engine 640x352
    conf=0.25,
    iou=0.5,
    agnostic_nms=False,   # class-aware NMS，与 C++ nms_kernel 一致
    save=True,
    project=out,
    name="",
    exist_ok=True,
)
for r in results:
    print(r.verbose())    # 打印每类计数，便于和 C++ 输出对照
print("结果图已保存到:", out)

#!/bin/bash
# onnx -> TensorRT engine 转换（在带 trtexec 的容器/环境里执行，如 jinbao_triton）
#
# 上游 onnx 约定（*.dynamic.transd.onnx）：
#   - ultralytics 以 dynamic=True 导出（batch / H / W 都动态）；
#   - 再对检测输出做一次 Transpose，转成 transd 布局 [N, anchors, attrs]
#     （检测 attrs=84=4+80；分割 attrs=116=4+80+32，另有 proto 输出 [N,32,h,w]）。
#
# 输入张量为 NCHW = [N, 3, H, W]。为保持原画面 16:9（如 1280x720），
# 用 640 宽 × 352 高 => H=352, W=640 => images:Nx3x352x640（352=11*32, 640=20*32）。
# batch 动态 1~16，fp16。
set -e

MODELS=${MODELS:-resource/models}
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}

# 输入分辨率（W=宽, H=高）。保持原画面 16:9 用 640x352。
W=${W:-640}
H=${H:-352}
SHAPE="images:1x3x${H}x${W}"
OPT="images:8x3x${H}x${W}"
MAX="images:16x3x${H}x${W}"

build() {  # build <onnx> <engine>  动态 batch 1~16
    echo "==> [dynamic 1-16] $1  ->  $2   (NCHW Nx3x${H}x${W})"
    "$TRTEXEC" --onnx="$1" \
        --minShapes="$SHAPE" --optShapes="$OPT" --maxShapes="$MAX" \
        --fp16 --saveEngine="$2"
}

build_b32() {  # build_b32 <onnx> <engine>  静态 batch=32(test_bench_detect 默认引擎)
    echo "==> [static  b32 ] $1  ->  $2   (NCHW 32x3x${H}x${W})"
    "$TRTEXEC" --onnx="$1" \
        --minShapes="images:32x3x${H}x${W}" --optShapes="images:32x3x${H}x${W}" \
        --maxShapes="images:32x3x${H}x${W}" \
        --fp16 --saveEngine="$2"
}

# yolov8n-seg（分割：det + proto 双输出）—— 动态
build "$MODELS/yolov8n-seg.dynamic.transd.onnx" "$MODELS/yolov8n-seg.${W}x${H}.transd.engine"

# yolov8s（检测）—— 动态 + 静态 b32(单实例吞吐压测默认引擎)
build     "$MODELS/yolov8s.dynamic.transd.onnx" "$MODELS/yolov8s.${W}x${H}.transd.engine"
build_b32 "$MODELS/yolov8s.dynamic.transd.onnx" "$MODELS/yolov8s.${W}x${H}.b32.engine"

echo "done."

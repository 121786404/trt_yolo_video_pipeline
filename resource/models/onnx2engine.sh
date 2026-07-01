#!/bin/bash
# ONNX → IxRT/TensorRT engine 转换脚本(Iluvatar Corex 用 ixrtexec / NVIDIA 用 trtexec)。
#
# 用法:
#   ./onnx2engine.sh [onnx] [batch] [H] [W] [precision] [out_engine]
# 默认:静态 b32、352x640、fp16,即 test_* 用例默认引擎。
#   onnx       输入 onnx(默认 yolov8s.dynamic.transd.onnx)
#   batch      静态 batch 数(默认 32);min=opt=max 都用它 → 推理时 batch 恒定，
#              不触发 setInputShape(动态引擎在 batch 变化时会重建 shape，吞吐抖动)
#   H W        模型输入高/宽(默认 352 640)
#   precision  fp16 / fp32 / int8(默认 fp16)
#   out_engine 输出引擎名(默认从 onnx 名派生: <onnx前缀>.<W>x<H>.b<batch>.engine)
#
# 例(检测 + 分割两个模型都能用，输出名自动按 onnx 前缀派生):
#   ./onnx2engine.sh                                       # yolov8s 检测  → yolov8s.640x352.b32.engine
#   ./onnx2engine.sh yolov8n-seg.dynamic.transd.onnx       # 分割(seg)    → yolov8n-seg.640x352.b32.engine
#   ./onnx2engine.sh yolov8s.dynamic.transd.onnx 16        # 检测 静态 b16
#
# 注:
#  - 输入名固定为 onnx 的 "images"(yolov8 导出默认)。换模型请改 INPUT 变量。
#  - seg 模型是双输出(检测 + proto)，ixrtexec 按 onnx 自动构建，无需额外参数。
#  - .engine 为平台相关二进制,已被 .gitignore 忽略,不入仓;换机器需重转。
#  - Corex 需容器内有 ixrtexec(/usr/local/bin/ixrtexec)。NVIDIA 改用下方 trtexec 段。
set -e

ONNX=${1:-yolov8s.dynamic.transd.onnx}
BATCH=${2:-32}
H=${3:-352}
W=${4:-640}
PREC=${5:-fp16}
INPUT=images
SHAPE="${INPUT}:${BATCH}x3x${H}x${W}"
# 输出名默认从 onnx 文件名前缀派生(yolov8s / yolov8n-seg ...)，detect 与 seg 都适用
BASE=$(basename "$ONNX"); BASE=${BASE%%.*}
OUT=${6:-${BASE}.${W}x${H}.b${BATCH}.engine}

cd "$(dirname "$0")"

echo "转换: $ONNX  ->  $OUT   (静态 ${SHAPE}, ${PREC})"

# ===== Iluvatar Corex (ixrtexec) =====
ixrtexec \
  --onnx "$ONNX" \
  --min_shape "$SHAPE" \
  --opt_shape "$SHAPE" \
  --max_shape "$SHAPE" \
  --precision "$PREC" \
  --save_engine "$OUT"

# ===== NVIDIA (trtexec) —— 如在 N 卡上转，注释掉上面 ixrtexec，改用: =====
# trtexec \
#   --onnx="$ONNX" \
#   --minShapes="$SHAPE" --optShapes="$SHAPE" --maxShapes="$SHAPE" \
#   --fp16 \
#   --saveEngine="$OUT"

echo "完成: $(ls -lh "$OUT" | awk '{print $5, $9}')"

#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR}/../../scripts/common.sh"

MODEL_NAME=mot_ppyoloe_l_36e_ppvehicle
MODEL_URL=${MODEL_URL:-https://bj.bcebos.com/v1/paddledet/models/pipeline/${MODEL_NAME}.zip}
ARCHIVE="${SCRIPT_DIR}/${MODEL_NAME}.zip"
MODEL_DIR="${SCRIPT_DIR}/${MODEL_NAME}"
RAW_ONNX="${SCRIPT_DIR}/${MODEL_NAME}.onnx"
TRTYOLO_ONNX="${SCRIPT_DIR}/${MODEL_NAME}.fullgraph.trtyolo.onnx"
ENGINE="${SCRIPT_DIR}/${MODEL_NAME}.fullgraph.trtyolo.dynamic_b32.fp16.engine"

BATCH=${BATCH:-32}
OPT_BATCH=${OPT_BATCH:-16}
HEIGHT=${HEIGHT:-640}
WIDTH=${WIDTH:-640}
PRECISION=${PRECISION:-fp16}

download_archive "${MODEL_URL}" "${ARCHIVE}"
ensure_inference_dir "${ARCHIVE}" "${SCRIPT_DIR}" "${MODEL_DIR}"
paddle_to_onnx "${MODEL_DIR}" "${RAW_ONNX}" 11
# Match PPYOLOEHead.MultiClassNMS in PaddleDetection's
# configs/ppvehicle/mot_ppyoloe_l_36e_ppvehicle.yml. The runtime node applies
# the user-facing 0.5 draw/tracking threshold after EfficientNMS.
trtyolo_export_onnx "${RAW_ONNX}" "${TRTYOLO_ONNX}" 100 0.01 0.6
build_ixrt_engine \
    "${TRTYOLO_ONNX}" "${ENGINE}" "${PRECISION}" \
    "image:1x3x${HEIGHT}x${WIDTH}" \
    "image:${OPT_BATCH}x3x${HEIGHT}x${WIDTH}" \
    "image:${BATCH}x3x${HEIGHT}x${WIDTH}" \
    auto

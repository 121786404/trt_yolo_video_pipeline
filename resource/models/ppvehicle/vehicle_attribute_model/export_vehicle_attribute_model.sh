#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR}/../../scripts/common.sh"

MODEL_NAME=vehicle_attribute_model
MODEL_URL=${MODEL_URL:-https://bj.bcebos.com/v1/paddledet/models/pipeline/${MODEL_NAME}.zip}
ARCHIVE="${SCRIPT_DIR}/${MODEL_NAME}.zip"
MODEL_DIR="${SCRIPT_DIR}/${MODEL_NAME}"
ONNX="${SCRIPT_DIR}/${MODEL_NAME}.onnx"
ENGINE="${SCRIPT_DIR}/${MODEL_NAME}.dynamic_b32.fp16.engine"

BATCH=${BATCH:-32}
OPT_BATCH=${OPT_BATCH:-16}
HEIGHT=${HEIGHT:-192}
WIDTH=${WIDTH:-256}
PRECISION=${PRECISION:-fp16}

download_archive "${MODEL_URL}" "${ARCHIVE}"
ensure_inference_dir "${ARCHIVE}" "${SCRIPT_DIR}" "${MODEL_DIR}"
paddle_to_onnx "${MODEL_DIR}" "${ONNX}" 14
build_ixrt_engine \
    "${ONNX}" "${ENGINE}" "${PRECISION}" \
    "x:1x3x${HEIGHT}x${WIDTH}" \
    "x:${OPT_BATCH}x3x${HEIGHT}x${WIDTH}" \
    "x:${BATCH}x3x${HEIGHT}x${WIDTH}" \
    none

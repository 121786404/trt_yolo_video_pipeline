#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR}/../../scripts/common.sh"

MODEL_NAME=deepsort_pplcnet_vehicle
MODEL_URL=${MODEL_URL:-https://paddledet.bj.bcebos.com/models/mot/deepsort/${MODEL_NAME}.tar}
ARCHIVE="${SCRIPT_DIR}/${MODEL_NAME}.tar"
MODEL_DIR="${SCRIPT_DIR}"
ONNX="${SCRIPT_DIR}/${MODEL_NAME}.onnx"
ENGINE="${SCRIPT_DIR}/${MODEL_NAME}.dynamic_b50.fp16.engine"

BATCH=${BATCH:-50}
OPT_BATCH=${OPT_BATCH:-16}
HEIGHT=${HEIGHT:-192}
WIDTH=${WIDTH:-64}
PRECISION=${PRECISION:-fp16}

download_archive "${MODEL_URL}" "${ARCHIVE}"
ensure_inference_dir "${ARCHIVE}" "${SCRIPT_DIR}/.." "${MODEL_DIR}"
paddle_to_onnx "${MODEL_DIR}" "${ONNX}" 11
build_ixrt_engine \
    "${ONNX}" "${ENGINE}" "${PRECISION}" \
    "crops:1x3x${HEIGHT}x${WIDTH}" \
    "crops:${OPT_BATCH}x3x${HEIGHT}x${WIDTH}" \
    "crops:${BATCH}x3x${HEIGHT}x${WIDTH}" \
    none

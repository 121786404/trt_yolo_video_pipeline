#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR}/../../scripts/common.sh"

MODEL_NAME=fairmot_hrnetv2_w18_dlafpn_30e_576x320
MODEL_URL=${MODEL_URL:-https://bj.bcebos.com/v1/paddledet/models/mot/${MODEL_NAME}.tar}
ARCHIVE="${SCRIPT_DIR}/${MODEL_NAME}.tar"
MODEL_DIR="${SCRIPT_DIR}/${MODEL_NAME}"
ONNX="${SCRIPT_DIR}/${MODEL_NAME}.onnx"
ENGINE="${SCRIPT_DIR}/${MODEL_NAME}.dynamic_b32.fp16.engine"

BATCH=${BATCH:-32}
OPT_BATCH=${OPT_BATCH:-1}
HEIGHT=${HEIGHT:-320}
WIDTH=${WIDTH:-576}
PRECISION=${PRECISION:-fp16}

download_archive "${MODEL_URL}" "${ARCHIVE}"
ensure_inference_dir "${ARCHIVE}" "${SCRIPT_DIR}" "${MODEL_DIR}"
paddle_to_onnx "${MODEL_DIR}" "${ONNX}" 11

build_ixrt_engine \
    "${ONNX}" "${ENGINE}" "${PRECISION}" \
    "image:1x3x${HEIGHT}x${WIDTH},im_shape:1x2,scale_factor:1x2" \
    "image:${OPT_BATCH}x3x${HEIGHT}x${WIDTH},im_shape:${OPT_BATCH}x2,scale_factor:${OPT_BATCH}x2" \
    "image:${BATCH}x3x${HEIGHT}x${WIDTH},im_shape:${BATCH}x2,scale_factor:${BATCH}x2" \
    none

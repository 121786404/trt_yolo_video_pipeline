#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR}/../../scripts/common.sh"

MODEL_NAME=ch_PP-OCRv3_det
MODEL_URL=${MODEL_URL:-https://bj.bcebos.com/v1/paddledet/models/pipeline/ch_PP-OCRv3_det_infer.tar.gz}
ARCHIVE="${SCRIPT_DIR}/${MODEL_NAME}_infer.tar.gz"
MODEL_DIR="${SCRIPT_DIR}/${MODEL_NAME}_infer"
ONNX="${SCRIPT_DIR}/${MODEL_NAME}.onnx"
BATCH=${BATCH:-32}
OPT_BATCH=${OPT_BATCH:-16}
HEIGHT=${HEIGHT:-416}
WIDTH=${WIDTH:-736}
PRECISION=${PRECISION:-fp16}
ENGINE="${SCRIPT_DIR}/${MODEL_NAME}.${WIDTH}x${HEIGHT}.dynamic_b${BATCH}.${PRECISION}.engine"

download_archive "${MODEL_URL}" "${ARCHIVE}"
if [[ ! -d "${MODEL_DIR}" ]]; then
    tar -xzf "${ARCHIVE}" -C "${SCRIPT_DIR}"
fi
if [[ ! -f "${MODEL_DIR}/model.pdmodel" && -f "${MODEL_DIR}/inference.pdmodel" ]]; then
    cp "${MODEL_DIR}/inference.pdmodel" "${MODEL_DIR}/model.pdmodel"
    cp "${MODEL_DIR}/inference.pdiparams" "${MODEL_DIR}/model.pdiparams"
fi

paddle_to_onnx "${MODEL_DIR}" "${ONNX}" 11
build_ixrt_engine \
    "${ONNX}" "${ENGINE}" "${PRECISION}" \
    "x:1x3x${HEIGHT}x${WIDTH}" \
    "x:${OPT_BATCH}x3x${HEIGHT}x${WIDTH}" \
    "x:${BATCH}x3x${HEIGHT}x${WIDTH}" \
    none

#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../../../.." && pwd)
source "${SCRIPT_DIR}/../../scripts/common.sh"

MODEL_NAME=ch_PP-OCRv3_rec
MODEL_URL=${MODEL_URL:-https://bj.bcebos.com/v1/paddledet/models/pipeline/ch_PP-OCRv3_rec_infer.tar.gz}
ARCHIVE="${SCRIPT_DIR}/${MODEL_NAME}_infer.tar.gz"
MODEL_DIR="${SCRIPT_DIR}/${MODEL_NAME}_infer"
ONNX="${SCRIPT_DIR}/${MODEL_NAME}.onnx"
ENGINE="${SCRIPT_DIR}/${MODEL_NAME}.dynamic_b6.fp16.engine"
DICT_SRC=${DICT_SRC:-/root/code/PaddleDetection/deploy/pipeline/ppvehicle/rec_word_dict.txt}
DICT_DST="${REPO_ROOT}/resource/labels/ppvehicle_plate_rec_word_dict.txt"

BATCH=${BATCH:-6}
OPT_BATCH=${OPT_BATCH:-6}
HEIGHT=${HEIGHT:-48}
WIDTH=${WIDTH:-320}
PRECISION=${PRECISION:-fp16}

download_archive "${MODEL_URL}" "${ARCHIVE}"
if [[ ! -d "${MODEL_DIR}" ]]; then
    tar -xzf "${ARCHIVE}" -C "${SCRIPT_DIR}"
fi
if [[ ! -f "${MODEL_DIR}/model.pdmodel" && -f "${MODEL_DIR}/inference.pdmodel" ]]; then
    cp "${MODEL_DIR}/inference.pdmodel" "${MODEL_DIR}/model.pdmodel"
    cp "${MODEL_DIR}/inference.pdiparams" "${MODEL_DIR}/model.pdiparams"
fi
mkdir -p "$(dirname "${DICT_DST}")"
cp "${DICT_SRC}" "${DICT_DST}"

paddle_to_onnx "${MODEL_DIR}" "${ONNX}" 11
build_ixrt_engine \
    "${ONNX}" "${ENGINE}" "${PRECISION}" \
    "x:1x3x${HEIGHT}x${WIDTH}" \
    "x:${OPT_BATCH}x3x${HEIGHT}x${WIDTH}" \
    "x:${BATCH}x3x${HEIGHT}x${WIDTH}" \
    none

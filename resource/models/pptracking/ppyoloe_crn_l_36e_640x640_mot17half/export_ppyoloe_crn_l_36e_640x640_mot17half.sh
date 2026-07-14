#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR}/../../scripts/common.sh"

MODEL_NAME=ppyoloe_crn_l_36e_640x640_mot17half
MODEL_URL=${MODEL_URL:-https://paddledet.bj.bcebos.com/models/mot/${MODEL_NAME}.pdparams}
WEIGHTS="${SCRIPT_DIR}/${MODEL_NAME}.pdparams"
MODEL_DIR="${SCRIPT_DIR}/model"
RAW_ONNX="${SCRIPT_DIR}/${MODEL_NAME}.onnx"
TRTYOLO_ONNX="${SCRIPT_DIR}/${MODEL_NAME}.fullgraph.trtyolo.onnx"
ENGINE="${SCRIPT_DIR}/${MODEL_NAME}.fullgraph.trtyolo.dynamic_b32.fp16.engine"

PADDLE_DETECTION_DIR=${PADDLE_DETECTION_DIR:-/root/code/PaddleDetection}
PADDLE_PYTHON=${PADDLE_PYTHON:-/root/miniconda3/envs/paddle26_py312/bin/python}
PADDLE_CONFIG=${PADDLE_CONFIG:-configs/mot/bytetrack/detector/${MODEL_NAME}.yml}

BATCH=${BATCH:-32}
OPT_BATCH=${OPT_BATCH:-16}
HEIGHT=${HEIGHT:-640}
WIDTH=${WIDTH:-640}
PRECISION=${PRECISION:-fp16}

download_archive "${MODEL_URL}" "${WEIGHTS}"

if [[ ! -f "${MODEL_DIR}/model.pdmodel" || ! -f "${MODEL_DIR}/model.pdiparams" ]]; then
    EXPORT_DIR="${SCRIPT_DIR}/.paddle_export"
    rm -rf "${EXPORT_DIR}"
    (
        cd "${PADDLE_DETECTION_DIR}"
        "${PADDLE_PYTHON}" tools/export_model.py \
            -c "${PADDLE_CONFIG}" \
            --output_dir "${EXPORT_DIR}" \
            -o use_gpu=False "weights=${WEIGHTS}"
    )
    rm -rf "${MODEL_DIR}"
    mv "${EXPORT_DIR}/${MODEL_NAME}" "${MODEL_DIR}"
    rm -rf "${EXPORT_DIR}"
else
    echo "reuse Paddle inference model: ${MODEL_DIR}"
fi

# The MOT17 checkpoint is single-class. Exporting without a local MOT17 annotation
# makes PaddleDetection fall back to COCO labels even though the model head has one class.
"${PADDLE_PYTHON}" - "${MODEL_DIR}/infer_cfg.yml" <<'PY'
import pathlib
import sys
import yaml

path = pathlib.Path(sys.argv[1])
config = yaml.safe_load(path.read_text())
config["label_list"] = ["person"]
path.write_text(yaml.safe_dump(config, sort_keys=False))
PY

paddle_to_onnx "${MODEL_DIR}" "${RAW_ONNX}" 11
# Match PPYOLOEHead.MultiClassNMS in the PaddleDetection ByteTrack config.
trtyolo_export_onnx "${RAW_ONNX}" "${TRTYOLO_ONNX}" 100 0.01 0.6
build_ixrt_engine \
    "${TRTYOLO_ONNX}" "${ENGINE}" "${PRECISION}" \
    "image:1x3x${HEIGHT}x${WIDTH}" \
    "image:${OPT_BATCH}x3x${HEIGHT}x${WIDTH}" \
    "image:${BATCH}x3x${HEIGHT}x${WIDTH}" \
    auto

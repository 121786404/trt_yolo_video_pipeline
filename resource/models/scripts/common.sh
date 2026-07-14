#!/usr/bin/env bash

set -euo pipefail

COMMON_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RESOURCE_MODELS_DIR=$(cd "${COMMON_DIR}/.." && pwd)
REPO_ROOT=$(cd "${RESOURCE_MODELS_DIR}/../.." && pwd)

download_archive() {
    local url=$1
    local archive=$2

    mkdir -p "$(dirname "${archive}")"
    if [[ -s "${archive}" ]]; then
        echo "reuse archive: ${archive}"
        return
    fi

    echo "download: ${url}"
    if command -v curl >/dev/null 2>&1; then
        curl -L --retry 3 --retry-delay 2 -o "${archive}.tmp" "${url}"
    else
        wget -O "${archive}.tmp" "${url}"
    fi
    mv "${archive}.tmp" "${archive}"
}

ensure_inference_dir() {
    local archive=$1
    local extract_to=$2
    local model_dir=$3

    if [[ -f "${model_dir}/model.pdmodel" && -f "${model_dir}/model.pdiparams" ]]; then
        echo "reuse paddle inference model: ${model_dir}"
        return
    fi

    mkdir -p "${extract_to}"
    case "${archive}" in
        *.zip) unzip -q -o "${archive}" -d "${extract_to}" ;;
        *.tar) tar -xf "${archive}" -C "${extract_to}" ;;
        *) echo "unsupported archive: ${archive}" >&2; exit 1 ;;
    esac
}

paddle_to_onnx() {
    local model_dir=$1
    local onnx_path=$2
    local opset=${3:-11}

    mkdir -p "$(dirname "${onnx_path}")"
    rm -f "${onnx_path}"
    paddle2onnx \
        --model_dir "${model_dir}" \
        --model_filename model.pdmodel \
        --params_filename model.pdiparams \
        --save_file "${onnx_path}" \
        --opset_version "${opset}" \
        --enable_onnx_checker True \
        --enable_auto_update_opset True
}

trtyolo_export_onnx() {
    local raw_onnx=$1
    local trtyolo_onnx=$2
    local max_dets=${3:-100}
    local conf_thres=${4:-0.25}
    local iou_thres=${5:-0.45}
    local trtyolo_export_dir=${TRTYOLO_EXPORT_DIR:-/root/code/trtyolo-export}

    rm -f "${trtyolo_onnx}"
    PYTHONPATH="${trtyolo_export_dir}:${PYTHONPATH:-}" python3 -m trtyolo_export \
        -i "${raw_onnx}" \
        -o "${trtyolo_onnx}" \
        --max-dets "${max_dets}" \
        --conf-thres "${conf_thres}" \
        --iou-thres "${iou_thres}" \
        --simplify
}

default_ixrt_plugins() {
    local candidates=(
        "${REPO_ROOT}/build_corex/libtrt_yolo_plugins.so"
        "/usr/local/corex/lib64/libixrt_plugin.so"
        "/usr/local/corex/lib64/liboss_ixrt_plugin.so"
        "/usr/local/lib/python3.12/dist-packages/ixrt/lib/libixrt_plugin.so"
        "/usr/local/lib/python3.12/dist-packages/ixrt/lib/liboss_ixrt_plugin.so"
    )
    local p
    for p in "${candidates[@]}"; do
        [[ -f "${p}" ]] && printf '%s\n' "${p}"
    done
}

build_ixrt_engine() {
    local onnx_path=$1
    local engine_path=$2
    local precision=$3
    local min_shape=$4
    local opt_shape=$5
    local max_shape=$6
    local plugin_mode=${7:-auto}

    mkdir -p "$(dirname "${engine_path}")"
    rm -f "${engine_path}"

    local cmd=(
        ixrtexec
        --onnx "${onnx_path}"
        --min_shape "${min_shape}"
        --opt_shape "${opt_shape}"
        --max_shape "${max_shape}"
        --precision "${precision}"
        --save_engine "${engine_path}"
    )

    if [[ "${plugin_mode}" != "none" ]]; then
        local plugins=()
        mapfile -t plugins < <(default_ixrt_plugins)
        if (( ${#plugins[@]} > 0 )); then
            cmd+=(--plugins "${plugins[@]}")
        fi
    fi

    echo "+ ${cmd[*]}"
    "${cmd[@]}"
}

export_paddledet_checkpoint() {
    local config_path=$1
    local weights=$2
    local output_dir=$3
    local model_name=$4

    local paddle_det_dir=${PADDLE_DETECTION_DIR:-/root/code/PaddleDetection}
    mkdir -p "${output_dir}"

    if [[ -f "${output_dir}/${model_name}/model.pdmodel" && -f "${output_dir}/${model_name}/model.pdiparams" ]]; then
        echo "reuse PaddleDetection exported model: ${output_dir}/${model_name}"
        return
    fi

    (
        cd "${paddle_det_dir}"
        python3 tools/export_model.py \
            -c "${config_path}" \
            --output_dir "${output_dir}" \
            -o "weights=${weights}"
    )
}

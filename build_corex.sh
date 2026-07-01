#!/usr/bin/env bash
#
# 在 Iluvatar Corex 容器(如 corex_4.4.0_jinbao_v7)内编译本工程的 corex/IxRT 版本。
# 与 build_nv.sh 对称：参照 cmake-corex-ixrt-template 的「注入式」做法——一份 CMakeLists
# 两平台通吃，平台差异全部由本脚本通过 -D 注入：
#   - 推理      : TensorRT -> IxRT(ixrt/ixrt_plugin/ixrtonnxparser)，头/库走 /usr/local/corex
#   - CUDA/.cu  : CUDA_TOOLKIT_ROOT_DIR=/usr/local/corex(自带 nvcc 包装器 + cudart/cublas/cudnn)
#   - 视频解码  : corex nvviddec(IxDecoder，无 parser 轮询模型) + libnvcuvid
#   - 图像编码  : corex libnvjpeg(NVJPEG 关键帧)
#   - 视频编码  : corex 无 NVENC -> 关闭(录制/推流类用例不构建)
# 构建配置：Release + ENABLE_COREX/CUDA/TENSORRT/TEST=ON、ENABLE_TRITON=OFF(按需另开)。
# 脚本以自身所在目录为工程根。
#
# 用法:
#   ./build_corex.sh                       # 增量编译(全部可构建目标)
#   ./build_corex.sh clean                 # 删除 build_corex/ 后全量重编
#   ./build_corex.sh stats                 # 打开 ENABLE_BENCH_STATS(每路fps/全局丢帧)
#   ./build_corex.sh clean stats           # 组合
#   ./build_corex.sh -- test_bench_detect  # 只编指定目标(-- 之后均为目标名)
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

BUILD_DIR="build_corex"
DO_CLEAN=0
BENCH_STATS=0
TARGETS=()
collect_targets=0
for arg in "$@"; do
    if [ "$collect_targets" -eq 1 ]; then TARGETS+=("$arg"); continue; fi
    case "$arg" in
    clean) DO_CLEAN=1 ;;
    stats) BENCH_STATS=1 ;;
    --) collect_targets=1 ;;
    *)
        echo "未知参数: $arg" >&2
        echo "用法: ./build_corex.sh [clean] [stats] [-- 目标名...]" >&2
        exit 1
        ;;
    esac
done

[ "$DO_CLEAN" -eq 1 ] && rm -rf "$BUILD_DIR"

# corex 工具链与库根。链接期裸名库(ixrt/nvcuvid/nvjpeg 等不在 ld 默认搜索路径)靠 LIBRARY_PATH 补。
COREX_HOME=/usr/local/corex
export CUDA_HOME="$COREX_HOME"
export CUDAToolkit_ROOT="$COREX_HOME"
export LIBRARY_PATH="$COREX_HOME/lib64:${LIBRARY_PATH:-}"

# 压测统计宏(全局，保证 FpsCountNode 跨 .o 一致、避免 ODR)。始终显式传，覆盖 cmake 缓存。
CXX_FLAGS=""
[ "$BENCH_STATS" -eq 1 ] && CXX_FLAGS="-DENABLE_BENCH_STATS"

cmake -S . -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_COREX=ON \
    -DENABLE_CUDA=ON \
    -DENABLE_TENSORRT=ON \
    -DENABLE_TEST=ON \
    -DENABLE_TRITON=ON \
    -DENABLE_NVENC=ON \
    -DCUDA_TOOLKIT_ROOT_DIR="$COREX_HOME" \
    -DTENSORRT_INCLUDE_DIR="$COREX_HOME/include" \
    -DTENSORRT_LIB_DIR="$COREX_HOME/lib64" \
    -DTRT_LIBS="ixrt;ixrt_plugin;ixrtonnxparser" \
    -DCMAKE_CXX_FLAGS="$CXX_FLAGS"

JOBS="$(nproc)"
if [ "${#TARGETS[@]}" -gt 0 ]; then
    cmake --build "$BUILD_DIR" -j"$JOBS" --target "${TARGETS[@]}"
else
    cmake --build "$BUILD_DIR" -j"$JOBS"
fi

echo
echo "✅ corex 构建完成 → $SCRIPT_DIR/$BUILD_DIR"
echo "   平台: Iluvatar Corex (IxRT) | NVDEC(IxDecoder)+NVJPEG+NVENC 开"
[ "$BENCH_STATS" -eq 1 ] && echo "   ENABLE_BENCH_STATS 已开启：bench 用例会输出吞吐/丢帧统计"
exit 0

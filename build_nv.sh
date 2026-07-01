#!/usr/bin/env bash
#
# 在 NV 环境(CUDA + TensorRT + Triton + 原生 NVDEC/NVENC，如容器 jinbao_triton)编译本工程。
# 构建配置：Release + ENABLE_CUDA/TENSORRT/TEST/TRITON=ON。
# 脚本以自身所在目录为工程根，在哪个环境运行就在哪编译(容器内/宿主机均可)。
# 注：ENABLE_TRITON 下默认 TRITON_SERVER=ON / TRITON_CLIENT=OFF(两者都定义 triton_cpp_lib，
# 不能同开)。如需 client 路径，在 cmake 时另传 -DENABLE_TRITON_SERVER=OFF -DENABLE_TRITON_CLIENT=ON。
#
# 用法:
#   ./build_nv.sh                       # 增量编译(全部目标)
#   ./build_nv.sh clean                 # 删除 build/ 后全量重编
#   ./build_nv.sh stats                 # 打开 ENABLE_BENCH_STATS(压测统计: 每路fps/全局丢帧)
#   ./build_nv.sh clean stats           # 组合
#   ./build_nv.sh -- test_bench_detect  # 只编指定目标(-- 之后均为目标名)
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

BUILD_DIR="build"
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
        echo "用法: ./build_nv.sh [clean] [stats] [-- 目标名...]" >&2
        exit 1
        ;;
    esac
done

[ "$DO_CLEAN" -eq 1 ] && rm -rf "$BUILD_DIR"

# 压测统计宏(全局，保证 FpsCountNode 跨 .o 一致、避免 ODR)。始终显式传 CMAKE_CXX_FLAGS，
# 这样不删 build/ 也能正确切换 stats 开/关(覆盖 cmake 缓存)。
CXX_FLAGS=""
[ "$BENCH_STATS" -eq 1 ] && CXX_FLAGS="-DENABLE_BENCH_STATS"

cmake -S . -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_CUDA=ON \
    -DENABLE_TENSORRT=ON \
    -DENABLE_TEST=ON \
    -DENABLE_TRITON=ON \
    -DCMAKE_CXX_FLAGS="$CXX_FLAGS"

JOBS="$(nproc)"
if [ "${#TARGETS[@]}" -gt 0 ]; then
    cmake --build "$BUILD_DIR" -j"$JOBS" --target "${TARGETS[@]}"
else
    cmake --build "$BUILD_DIR" -j"$JOBS"
fi

echo
echo "✅ 构建完成 → $SCRIPT_DIR/$BUILD_DIR"
[ "$BENCH_STATS" -eq 1 ] && echo "   ENABLE_BENCH_STATS 已开启：bench/record 用例会输出吞吐/丢帧统计"
exit 0

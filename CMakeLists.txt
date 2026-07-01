cmake_minimum_required(VERSION 3.15)

project(VideoPipeline)

set(CMAKE_CXX_STANDARD 17)
add_compile_options(-std=c++17 -lpthread)

OPTION(ENABLE_CUDA "使用CUDA,TensorRT" ON)
OPTION(ENABLE_TENSORRT "使用TensorRT" OFF)
option(ENABLE_TEST "编译测试代码" ON)
option(ENABLE_TRITON "使用Triton" ON)

option(ENABLE_COREX "构建 Iluvatar Corex(IxRT) 版本" OFF)
if(ENABLE_COREX)
    add_compile_definitions(__ILUVATAR__)
endif()

add_compile_definitions(ENABLE_NVJPEG ENABLE_NVDEC)

option(ENABLE_NVENC "视频硬件编码(NvEncoder, mp4/rtmp 录制推流)" OFF)
if(ENABLE_NVENC)
    add_compile_definitions(ENABLE_NVENC)
endif()

# 压测统计开关(默认关闭)：打开后 FpsCountNode 启用每路 fps + 全局吞吐/丢帧计数(g_inferred/
# g_dropped)，供 test_bench_detect / test_yolo_detect_record 监控用。
add_compile_definitions(ENABLE_BENCH_STATS)

# 基础代码依赖配置
include(${CMAKE_SOURCE_DIR}/cmake/base.cmake)
if (ENABLE_CUDA)
    # CUDA依赖配置
    include(${CMAKE_SOURCE_DIR}/cmake/cuda.cmake)
endif ()
if (ENABLE_TENSORRT)
    # TensorRT依赖配置
    include(${CMAKE_SOURCE_DIR}/cmake/tensorrt.cmake)
endif ()
if(ENABLE_TEST)
    # 测试代码依赖配置
    include(${CMAKE_SOURCE_DIR}/cmake/test.cmake)
endif()
if(ENABLE_TRITON)
    # Triton依赖配置
    include(${CMAKE_SOURCE_DIR}/cmake/triton.cmake)
endif()
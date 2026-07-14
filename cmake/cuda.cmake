message("配置cuda环境")

#
# cuda环境的修改路径
# NV 默认 /usr/local/cuda-11.7；corex 由 build_corex.sh 注入 -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/corex
# (corex 自带 nvcc 包装器 + cudart/cublas/cudnn + 编解码头库, 都在该根下)。
#
if(NOT DEFINED CUDA_TOOLKIT_ROOT_DIR)
    set(CUDA_TOOLKIT_ROOT_DIR /usr/local/cuda-11.7)
endif()
find_package(CUDA REQUIRED)
find_package(CUDAToolkit REQUIRED)

include_directories(${CUDA_TOOLKIT_ROOT_DIR}/include)
link_directories(${CUDA_TOOLKIT_ROOT_DIR}/lib64)

set(CUDA_LIBS ${CUDA_LIBS} cuda cublas cudart cudnn)

# === cuOSD: 文字后端用 stb(自包含,免装 pango/cairo)，并把 cuosd 目录加入 include 路径 ===
add_definitions(-DENABLE_TEXT_BACKEND_STB)

# === 视频编解码头/库 ===
# NV: vendored Video Codec SDK(NVENC/NVDEC 原生头 + 链接桩，不依赖 ffnvcodec)。
# corex: 不使用 vendored SDK，编解码头(nvviddec.h/nvEncodeAPI.h/nvjpeg.h)与库(nvcuvid/nvjpeg)
#        均来自 /usr/local/corex(已由上面的 include/link_directories 加入)。
if(NOT ENABLE_COREX)
    set(VCSDK_DIR ${CMAKE_SOURCE_DIR}/vendor/Video_Codec_SDK_13.1.15)
    include_directories(BEFORE ${VCSDK_DIR}/Interface)
    link_directories(${VCSDK_DIR}/Lib/linux/stubs/x86_64)
endif()

# 把所有的cu文件都编译成一个动态库
file(GLOB_RECURSE CU_SRC
        ${CMAKE_SOURCE_DIR}/src/graph/cuda/*.cu
        ${CMAKE_SOURCE_DIR}/src/graph/cuda/*.cpp
        ${CMAKE_SOURCE_DIR}/src/graph/cuda/*.cc
        )
cuda_add_library(cuda_lib SHARED ${CU_SRC})
target_include_directories(cuda_lib PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/src/graph/cuda/cuosd)
# === 给 cpp_lib 挂 CUDA driver + 编解码库 ===
# 注：ENABLE_NVENC/ENABLE_NVDEC 已在顶层 CMakeLists 全局定义(布局一致性)，此处不再重复。
target_include_directories(cpp_lib PRIVATE ${CUDA_TOOLKIT_ROOT_DIR}/include)
target_link_libraries(cpp_lib PUBLIC cuda CUDA::cudart CUDA::nvjpeg nvcuvid)
if(ENABLE_COREX)
    target_link_libraries(cpp_lib PUBLIC nvencode)
else()
    target_include_directories(cpp_lib BEFORE PRIVATE ${VCSDK_DIR}/Interface)
    target_link_directories(cpp_lib PRIVATE ${VCSDK_DIR}/Lib/linux/stubs/x86_64)
    target_link_libraries(cpp_lib PUBLIC nvidia-encode)
endif()

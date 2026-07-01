message("配置tensorrt环境")

if(NOT DEFINED TENSORRT_INCLUDE_DIR)
    set(TENSORRT_INCLUDE_DIR /usr/include/x86_64-linux-gnu)
endif()
if(NOT DEFINED TENSORRT_LIB_DIR)
    set(TENSORRT_LIB_DIR /usr/lib/x86_64-linux-gnu)
endif()
if(NOT DEFINED TRT_LIBS)
    set(TRT_LIBS nvinfer nvinfer_plugin nvonnxparser)
endif()

include_directories(${TENSORRT_INCLUDE_DIR})
link_directories(${TENSORRT_LIB_DIR})

file(GLOB_RECURSE TRT_SRC
        ${CMAKE_SOURCE_DIR}/src/trt/*.cpp)
add_library(trt_cpp_lib SHARED ${TRT_SRC})
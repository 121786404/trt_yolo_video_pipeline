message("配置tensorrt环境")
enable_language(CUDA)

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

message("配置TensorRT-YOLO plugins")

set(TRT_YOLO_PLUGIN_ROOT ${CMAKE_SOURCE_DIR}/plugin)

set(TRT_YOLO_PLUGIN_DIRS
        ${TRT_YOLO_PLUGIN_ROOT}/common
        ${TRT_YOLO_PLUGIN_ROOT}/efficientIdxNMSPlugin
        ${TRT_YOLO_PLUGIN_ROOT}/efficientRotatedNMSPlugin
)

set(TRT_YOLO_PLUGIN_SRC)
foreach(PLUGIN_DIR ${TRT_YOLO_PLUGIN_DIRS})
    file(GLOB PLUGIN_CPP_SRC "${PLUGIN_DIR}/*.cpp")
    file(GLOB PLUGIN_CUDA_SRC "${PLUGIN_DIR}/*.cu")
    list(APPEND TRT_YOLO_PLUGIN_SRC ${PLUGIN_CPP_SRC} ${PLUGIN_CUDA_SRC})
endforeach()

add_library(trt_yolo_plugins SHARED ${TRT_YOLO_PLUGIN_SRC})

target_include_directories(trt_yolo_plugins PRIVATE
        ${TRT_YOLO_PLUGIN_ROOT}
        ${TRT_YOLO_PLUGIN_ROOT}/common
        ${TRT_YOLO_PLUGIN_ROOT}/efficientIdxNMSPlugin
        ${TRT_YOLO_PLUGIN_ROOT}/efficientRotatedNMSPlugin
        ${TENSORRT_INCLUDE_DIR}
        ${CUDA_TOOLKIT_ROOT_DIR}/include
)

target_compile_definitions(trt_yolo_plugins PRIVATE COMPILE_VFC_PLUGIN)

target_link_directories(trt_yolo_plugins PRIVATE
        ${TENSORRT_LIB_DIR}
)

target_link_libraries(trt_yolo_plugins
        CUDA::cudart
        ${TRT_LIBS}
)

set_target_properties(trt_yolo_plugins PROPERTIES
        OUTPUT_NAME "trt_yolo_plugins"
        CXX_VISIBILITY_PRESET "hidden"
        LINKER_LANGUAGE CUDA
)

target_include_directories(cpp_lib PRIVATE ${TENSORRT_INCLUDE_DIR})
target_link_directories(cpp_lib PRIVATE ${TENSORRT_LIB_DIR})
target_link_libraries(cpp_lib PUBLIC trt_yolo_plugins ${TRT_LIBS})

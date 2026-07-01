message("启用triton模块")


option(ENABLE_TRITON_CLIENT "使用Triton" ON)
option(ENABLE_TRITON_SERVER "使用Triton" ON)


if (ENABLE_TRITON_CLIENT)
    message("启用triton client")

    # 官方预编译 C++ client SDK(v2.69.0 ubuntu2404)解压在工程 vendor 下,
    # 提供 libgrpcclient.so / libhttpclient.so + headers。
    set(triton_lib_path ${CMAKE_SOURCE_DIR}/vendor/triton_client)

    set(TRITON_COMMON_ENABLE_PROTOBUF ON)
    set(TRITON_COMMON_ENABLE_GRPC ON)
    add_compile_definitions(TRITON_ENABLE_GPU)

    include_directories(${triton_lib_path}/include)
    link_directories(${triton_lib_path}/lib)


    # client 用例(尤其 yolo_pipeline)依赖 triton_infer 里的 YoloDetectionInfer/YoloDetectPipeline，
    # 它们通过 triton client 做远程推理，故一并编进 client 的 triton_cpp_lib。
    file(GLOB_RECURSE TRITON_SRC  ${CMAKE_SOURCE_DIR}/src/triton/triton_client/*.cpp
                                  ${CMAKE_SOURCE_DIR}/src/triton/triton_infer/*.cpp)
    file(GLOB_RECURSE TRITON_cc  ${CMAKE_SOURCE_DIR}/src/triton/triton_client/*.cc)
    add_library(triton_cpp_lib SHARED ${TRITON_SRC} ${TRITON_cc})


    add_executable(test_triton_http_client test/test_triton_http_demo.cpp)
    target_link_libraries(test_triton_http_client
            triton_cpp_lib
            httpclient
            grpcclient
            protobuf
            cpp_lib
            cuda_lib
            ${CUDA_LIBS}
            ${local_libs}

    )

    add_executable(test_triton_grpc_client test/test_triton_grpc_demo.cpp)
    target_link_libraries(test_triton_grpc_client
            triton_cpp_lib
            protobuf
            grpcclient
            httpclient
            cpp_lib
            cuda_lib
            ${CUDA_LIBS}
            ${local_libs}
    )

    add_executable(test_triton_yolo_pipeline test/test_triton_yolo_pipeline.cpp)
    target_link_libraries(test_triton_yolo_pipeline
            triton_cpp_lib
            protobuf
            grpcclient
            httpclient
            cpp_lib
            cuda_lib
            ${CUDA_LIBS}
            ${local_libs}
    )


endif ()

if (ENABLE_TRITON_SERVER)
    message("启用triton server")

    include_directories(/opt/tritonserver/include)
    link_directories(/opt/tritonserver/lib)

    add_compile_definitions(TRITON_ENABLE_GPU)
    # TRITON_MIN_COMPUTE_CAPABILITY  根据显卡的计算能力设置。
    # Iluvatar Corex GPU 经 CUDA shim 上报的 compute capability 不被 triton 识别为 >=8.0，
    # 设 8.0 会让 KIND_GPU 实例组报 "unsupported gpu id 0 / GPUs ... are:(空)"。
    # 降到 0 即放行(corex 的 tensorrt 后端自行处理设备)。
    add_compile_definitions(TRITON_MIN_COMPUTE_CAPABILITY=0.0)

    # server 段独立库名(避免与 client 段的 triton_cpp_lib 同名冲突——两者可同时启用)
    file(GLOB_RECURSE TRITON_SERVER_SRC  ${CMAKE_SOURCE_DIR}/src/triton/triton_server/*.cpp)
    file(GLOB_RECURSE TRITON_SERVER_cc   ${CMAKE_SOURCE_DIR}/src/triton/triton_server/*.cc)
    add_library(triton_server_lib SHARED ${TRITON_SERVER_SRC} ${TRITON_SERVER_cc})


    add_executable(test_triton_server_demo test/test_triton_server_demo.cpp)
    target_link_libraries(test_triton_server_demo
            PRIVATE
            triton_server_lib
            tritonserver
            cpp_lib
            cuda_lib
            ${CUDA_LIBS}
            ${local_libs}
    )


endif ()


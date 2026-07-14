add_library(test_pipeline_support STATIC
        test/support/pipeline/TritonYoloDetectPipeline.cpp
        test/support/pipeline/YoloDetectBenchPipeline.cpp
        test/support/pipeline/YoloDetectJpegPipeline.cpp
        test/support/pipeline/YoloDetectPipeline.cpp)
target_include_directories(test_pipeline_support PUBLIC ${CMAKE_SOURCE_DIR}/test)
target_link_libraries(test_pipeline_support PUBLIC cpp_lib)

# 多路 N-1-M: N 路解码 -> 共享推理 -> M 路 OSD+编码+推流, 其余路只推理(吞吐统计)
add_executable(test_detect_osd_enc_push_multi test/test_detect_osd_enc_push_multi.cpp)
target_link_libraries(test_detect_osd_enc_push_multi test_pipeline_support cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})


add_executable(test_pptracking_deepsort_pipeline test/test_pptracking_deepsort_pipeline.cpp)
target_link_libraries(test_pptracking_deepsort_pipeline cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})

add_executable(test_pptracking_jde_pipeline test/test_pptracking_jde_pipeline.cpp)
target_link_libraries(test_pptracking_jde_pipeline cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})

add_executable(test_pptracking_sde_pipeline test/test_pptracking_sde_pipeline.cpp)
target_link_libraries(test_pptracking_sde_pipeline cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})

# 吞吐基准: 单卡 N 路解码+检测, 不画框/不编码, 输出每路 fps
add_executable(test_detect_bench test/test_detect_bench.cpp)
target_link_libraries(test_detect_bench test_pipeline_support cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})

# 解码+推理+OSD画框+NVJPEG每秒抽帧存jpg(无 NVENC)
add_executable(test_detect_osd_jpeg test/test_detect_osd_jpeg.cpp)
target_link_libraries(test_detect_osd_jpeg test_pipeline_support cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})

# 单张图片: FFmpeg 软件解码 -> 推理 -> OSD画框 -> NVJPEG 存jpg
add_executable(test_image_detect_osd_jpeg test/test_image_detect_osd_jpeg.cpp)
target_link_libraries(test_image_detect_osd_jpeg cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})

# 单张图片: JPEG 解码(YUV420) -> CUDA YUV420ToBGR -> dump GPU BGR tensor
# 单张图片: ImageDecode -> PPVehicle 检测 -> 车辆属性 -> 车牌识别
add_executable(test_image_ppvehicle test/test_image_ppvehicle.cpp)
target_link_libraries(test_image_ppvehicle cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})

# 分割版暂不构建：当前资源目录不提供 yolov8-seg engine。
# add_executable(test_seg_osd_jpeg test/test_seg_osd_jpeg.cpp)
# target_link_libraries(test_seg_osd_jpeg test_pipeline_support cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})

# Save decoded raw frames as y4m through FFmpeg yuv4mpegpipe muxer
add_executable(test_save_y4m test/test_save_y4m.cpp)
target_link_libraries(test_save_y4m cpp_lib cuda_lib ${CUDA_LIBS} ${local_libs})

# 视频录制测试
if(ENABLE_NVENC)
    # 单路 检测+OSD+编码+推流 + RecordConfig 录制 MP4
    add_executable(test_detect_osd_enc_record test/test_detect_osd_enc_record.cpp)
    target_link_libraries(test_detect_osd_enc_record test_pipeline_support cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})

    # 纯转码(无推理): N 路 解码(可选硬件缩放)->重编码 H264/H265->写 MP4
    add_executable(test_transcode test/test_transcode.cpp)
    target_link_libraries(test_transcode cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})
endif()

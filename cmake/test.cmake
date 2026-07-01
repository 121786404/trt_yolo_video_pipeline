if (ENABLE_TENSORRT)
# 多路 N-1-M: N 路解码 → 共享推理 → M 路 OSD+编码+推流, 其余路只推理(吞吐统计)
add_executable(test_detect_osd_enc_push_multi test/test_detect_osd_enc_push_multi.cpp)
target_link_libraries(test_detect_osd_enc_push_multi cpp_lib trt_cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})

# 吞吐基准: 单卡 N 路解码+检测, 不画框/不编码, 输出每路 fps
add_executable(test_detect_bench test/test_detect_bench.cpp)
target_link_libraries(test_detect_bench cpp_lib trt_cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})

# 解码+推理+OSD画框+NVJPEG每秒抽帧存jpg(无 NVENC)
add_executable(test_detect_osd_jpeg test/test_detect_osd_jpeg.cpp)
target_link_libraries(test_detect_osd_jpeg cpp_lib trt_cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})

# 分割版: 解码+yolov8-seg+OSD(框+掩码)+NVJPEG 抽帧(无 NVENC)
add_executable(test_seg_osd_jpeg test/test_seg_osd_jpeg.cpp)
target_link_libraries(test_seg_osd_jpeg cpp_lib trt_cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})

# 视频录制测试
if(ENABLE_NVENC)
    # 单路 检测+OSD+编码+推流 + RecordConfig 录制 MP4
    add_executable(test_detect_osd_enc_record test/test_detect_osd_enc_record.cpp)
    target_link_libraries(test_detect_osd_enc_record cpp_lib trt_cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})

    # 纯转码(无推理): N 路 解码(可选硬件缩放)→重编码 H264/H265→写 MP4
    add_executable(test_transcode test/test_transcode.cpp)
    target_link_libraries(test_transcode cpp_lib cuda_lib ${CUDA_LIBS} ${TRT_LIBS} ${local_libs})
endif()
endif ()


if (ENABLE_TRITON)

endif ()
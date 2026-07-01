find_package(Threads REQUIRED)
find_package(oatpp 1.3.0 REQUIRED)
find_package(oatpp-swagger 1.3.0 REQUIRED)

# 已去除 OpenCV 依赖：图像数据全程 GPU NV12，编码用 NVENC/NVJPEG 硬件编码
include_directories(/usr/local/include/oatpp-1.3.0/oatpp)
include_directories(/usr/local/include/oatpp-1.3.0/oatpp-swagger)

# oatpp-swagger res path
add_definitions(-DOATPP_SWAGGER_RES_PATH="/usr/local/include/oatpp-1.3.0/bin/oatpp-swagger/res")

include_directories(${CMAKE_SOURCE_DIR}/src)


# ffmpeg动态库（apt 安装路径）
file(GLOB FFmpeg_LIBS
        /usr/lib/x86_64-linux-gnu/libav*.so
        /usr/lib/x86_64-linux-gnu/libsw*.so
        /usr/lib/x86_64-linux-gnu/libpostproc*.so)

link_directories(/usr/lib/x86_64-linux-gnu)

set(local_libs
        pthread
        ${FFmpeg_LIBS}
        oatpp::oatpp
        oatpp::oatpp-swagger
        )

file(GLOB_RECURSE CPP_SRC
        ${CMAKE_SOURCE_DIR}/src/ffmpeg/*.cpp
        ${CMAKE_SOURCE_DIR}/src/graph/*.cpp
        ${CMAKE_SOURCE_DIR}/src/infer/*.cpp
        ${CMAKE_SOURCE_DIR}/src/utils/*.cpp)
add_library(cpp_lib SHARED ${CPP_SRC})
target_link_libraries(cpp_lib PUBLIC ${local_libs})

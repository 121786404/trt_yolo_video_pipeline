find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)

pkg_check_modules(AVCODEC REQUIRED IMPORTED_TARGET libavcodec)
pkg_check_modules(AVFORMAT REQUIRED IMPORTED_TARGET libavformat)
pkg_check_modules(AVUTIL REQUIRED IMPORTED_TARGET libavutil)
pkg_check_modules(SWSCALE REQUIRED IMPORTED_TARGET libswscale)

set(local_libs
        pthread
        PkgConfig::AVCODEC
        PkgConfig::AVFORMAT
        PkgConfig::AVUTIL
        PkgConfig::SWSCALE
        jpeg
        )

file(GLOB_RECURSE CPP_SRC
        ${CMAKE_SOURCE_DIR}/src/graph/*.cpp
        ${CMAKE_SOURCE_DIR}/src/utils/*.cpp)
list(FILTER CPP_SRC EXCLUDE REGEX "/src/graph/(cuda/|infer/triton/)")
add_library(cpp_lib SHARED ${CPP_SRC})
target_include_directories(cpp_lib PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
        PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(cpp_lib PUBLIC ${local_libs})

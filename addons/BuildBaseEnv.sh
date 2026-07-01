#!/bin/bash
# 初始化基础三方库环境（建议在容器中安装）
#
# 注：
#   - OpenCV 已从本项目移除（画面全程 GPU NV12，画框用 cuOSD，编码用 NVENC/NVJPEG）。
#   - ffmpeg 改用 apt 安装（自带 cuvid/nvenc 硬件编解码支持），无需源码编译。
#   - 仅 oatpp / oatpp-swagger 仍由源码安装。

# 1) apt 安装 ffmpeg 开发库（含 h264_cuvid / h264_nvenc）
apt update
apt install -y libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libavdevice-dev libswresample-dev

# 2) 源码安装 oatpp
tar -xzvf oatpp.tar.gz
cd ./oatpp \
  && mkdir -p build \
  && cd build \
  && cmake -D BUILD_SHARED_LIBS=ON .. \
  && make -j \
  && make install \
  && cd ../../

# 3) 源码安装 oatpp-swagger
tar -xzvf oatpp-swagger.tar.gz
cd ./oatpp-swagger \
  && mkdir -p build \
  && cd build \
  && cmake -D BUILD_SHARED_LIBS=ON .. \
  && make -j \
  && make install \
  && cd ../../

ldconfig

rm -rf ./oatpp
rm -rf ./oatpp-swagger

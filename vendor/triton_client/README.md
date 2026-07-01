# triton client C++ SDK（源码精简版）

本目录是 Triton Inference Server 的 C++ client SDK（libgrpcclient.so / libhttpclient.so + 头），
供 test_triton_grpc_client / test_triton_http_client / test_triton_yolo_pipeline 等用例链接。

## 由来：源码编译 + 系统 grpc（非官方预编译包）

官方预编译 client 包会把构建期的全套依赖头与静态库（absl/grpc/grpc++/protobuf/rapidjson…）
一并塞进 include/、lib/，约 105MB，绝大多数是与本工程无关的依赖头。
本目录改为【从源码编译】、链接系统 grpc/protobuf（动态），include/ 只留 triton client 自己的头，约 5MB。

构建（Ubuntu 24.04 / corex 容器内）：
  # 1) 系统依赖（grpc 1.51 / protobuf 3.21）
  apt-get install -y libgrpc++-dev libprotobuf-dev protobuf-compiler protobuf-compiler-grpc \
                     rapidjson-dev libcurl4-openssl-dev libssl-dev zlib1g-dev
  # 2) 编 cc-clients（用系统第三方库）
  git clone --depth 1 -b r25.01 https://github.com/triton-inference-server/client.git
  cd client/src/c++
  cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DTRITON_REPO_ORGANIZATION=https://github.com/triton-inference-server \
    -DTRITON_ENABLE_CC_GRPC=ON -DTRITON_ENABLE_CC_HTTP=ON -DTRITON_ENABLE_GPU=ON \
    -DTRITON_ENABLE_PERF_ANALYZER=OFF -DTRITON_ENABLE_EXAMPLES=OFF -DTRITON_ENABLE_TESTS=OFF \
    -DTRITON_USE_THIRD_PARTY=OFF -DTRITON_COMMON_REPO_TAG=r25.01 -DCMAKE_INSTALL_PREFIX=/tmp/tc_install .
  # 注：Ubuntu protobuf 无 CONFIG cmake，需把 find_package(Protobuf CONFIG) 改 module 模式
  cmake --build build -j && cmake --install build
  # 取 /tmp/tc_install/{lib/*.so, include/*}（去静态 .a 与 gmock/gtest）

## 依赖（编译期与运行期）
.so 动态依赖系统 libgrpc++.so.1.51 / libgrpc.so.29 / libprotobuf.so.32 / libabsl_*，
构建与运行机器都需装上述 apt 包。

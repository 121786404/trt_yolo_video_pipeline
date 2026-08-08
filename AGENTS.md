# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A C++17 multi-stream video analytics pipeline: pull stream → hardware decode → YOLO TensorRT inference → OSD rendering → hardware encode → push/record. All image data stays on the GPU as NV12 (no OpenCV); pre/post-processing, decode (NVDEC), JPEG encode (NVJPEG) and video encode (NVENC) are all hardware-accelerated. Supports multi-GPU, multi-instance inference scheduling and RTSP/RTMP/MP4 in, RTSP/RTMP out + local MP4 recording.

## Two Build Platforms (important)

A single `CMakeLists.txt` targets two GPU platforms; the difference is injected entirely via `-D` flags by the build scripts. Do not hardcode platform paths in CMake — follow the injection pattern.

- **NVIDIA** — `./build_nv.sh` → `build/`. TensorRT (`nvinfer`), CUDA `/usr/local/cuda-11.7`, vendored Video Codec SDK for NVENC/NVDEC.
- **Iluvatar Corex (IxRT)** — `./build_corex.sh` → `build_corex/`. Defines `__ILUVATAR__`; swaps TensorRT for IxRT (`ixrt;ixrt_plugin;ixrtonnxparser`), CUDA toolkit + codec headers/libs all under `/usr/local/corex`. Enabled via `-DENABLE_COREX=ON`.

Both scripts share the same arguments:
```
./build_nv.sh                       # incremental build, all targets
./build_nv.sh clean                 # rm build dir, full rebuild
./build_nv.sh stats                 # define ENABLE_BENCH_STATS (per-stream fps + global throughput/drop counters)
./build_nv.sh clean stats           # combine
./build_nv.sh -- test_bench_detect  # build only named target(s) after `--`
```
`build_corex.sh` is identical in usage. Build type is Release. There is no test framework / lint step — "tests" are standalone executables under `test/` (see CMake targets below).

### Key CMake options (`CMakeLists.txt`)
- CUDA and TensorRT are required. Optional switches are `ENABLE_TEST` (ON), `ENABLE_TRITON` (ON), `ENABLE_NVENC` (gated; record/push targets only built when ON), and `ENABLE_COREX`.
- Triton has two independent sub-options `ENABLE_TRITON_CLIENT` / `ENABLE_TRITON_SERVER`, both default ON under `ENABLE_TRITON`. CLIENT builds `triton_cpp_lib` (remote gRPC/HTTP inference via `vendor/triton_client`); SERVER builds `triton_server_lib` (in-process Triton server via `/opt/tritonserver`). Distinct lib names so both can be enabled simultaneously. Server uses `TRITON_MIN_COMPUTE_CAPABILITY=0.0` to let Corex GPUs pass Triton's compute-capability gate.

### Libraries produced (cmake/)
- `cpp_lib` (`cmake/base.cmake`) — graph runtime, codec, inference, tracking, TensorRT implementations, and utilities.
- `cuda_lib` (`cmake/cuda.cmake`) — all `.cu`/`.cpp` under `src/graph/cuda` (pre/postprocess kernels, cuOSD with self-contained `stb` text backend).
- `triton_cpp_lib` / `triton_server_lib` (`cmake/triton.cmake`) — Triton client / server paths.

### Common test/run targets
`test_yolo_detect` (single stream), `test_yolo_detect_multi` (N-1-N multi-stream), `test_bench_detect` (throughput bench, decode+detect only), `test_yolo_detect_jpeg` (OSD + NVJPEG frame grab), and when `ENABLE_NVENC`: `test_record_video`, `test_yolo_detect_record`. Triton: `test_triton_http_client`, `test_triton_grpc_client`, `test_triton_yolo_pipeline`, `test_triton_server_demo`. Source for each is in `test/`.

### Running test binaries (from project root)
Run from project root so relative paths like `resource/...` resolve:
```bash
# Single-stream detect + push
./build/test_yolo_detect <input_url> <output_url> <engine> <labels>

# N-1-M: N decode streams, M encode/push streams, shared single inference instance
./build/test_yolo_detect_multi <dec_num> <enc_num> <input> <output_prefix> <engine> <labels>
# Legacy 4-arg form (enc_num = dec_num):
./build/test_yolo_detect_multi <dec_num> <input> <output_prefix> <engine> <labels>

# Throughput bench (decode+detect only, no encode) — use stats build for fps/drop counters
./build/test_bench_detect [stream_num=96] [instance_num=1] [video] [engine]
# Example: 4 streams, 1 instance, default video/engine
./build/test_bench_detect 4 1

# OSD + NVJPEG keyframe grab
./build/test_yolo_detect_jpeg <input_url> <engine> <labels>

# NVENC targets (only built with ENABLE_NVENC=ON)
./build/test_record_video <input_url> <output_mp4> <engine> <labels>
./build/test_yolo_detect_record <input_url> <output_url> <output_mp4> <engine> <labels>

# Triton server (in-process, needs /opt/tritonserver + model_repository)
./build/test_triton_server_demo
# Triton client (remote, needs a running Triton gRPC server at localhost:8001)
./build/test_triton_grpc_client
./build/test_triton_yolo_pipeline
```
Corex builds land in `build_corex/` instead of `build/`.

## Architecture

### Graph / Node model (`src/graph`)
The pipeline is a **directed acyclic graph of nodes**, each running its own worker thread. Design adapted from `video_pipe_c`.
- `GraphCore::Node` (`src/graph/runtime/ProcessNode.h`) is the base. Node types: `SRC_NODE`, `MID_NODE`, `DES_NODE`. Nodes connect via `add_input(tag, queue)` / `add_output(tag, queue)` using shared `ThreadSaveQueue`s; all of a node's input queues share one condition variable, so any input wakes the worker.
- Data flows as `Data::BaseData::ptr` through queues. Data/control types live in `src/graph/data/` (`BaseData.h`, `ControlData.h`, `DetectionBox.h`, etc.).
- `pipeline::Pipeline` (`src/graph/runtime/Pipeline.h`) is the orchestration base. Subclasses build the node graph and wiring in their `Init()`; `Start()`/`Stop()` drive all node threads.

### Reusable nodes
- FFmpeg I/O nodes (`src/graph/node`): `FFmpegReadNode` (decode, with network-jitter tolerance), `FFmpegOutputNode`, `FFmpegRecordNode`, and `FFmpegPusherRecorderNode` (shared encode for push + MP4 record). Codec core in `src/graph/codec` — note platform split: `NvDecoder`/`NvEncoder` (NV) vs `IxDecoder`/`IxEncoder` (Corex), plus `NvJpegEncoder`, demux/mux helpers.
- Common nodes (`src/graph/node`): `ImageDrawNode` (cuOSD box/text render), `KeyframePostNode` (HTTP upload of detection results), `FpsCountNode` (gated by `ENABLE_BENCH_STATS`).
- Tracking algorithms live in `src/graph/tracking`; `TrackNode` in `src/graph/node` selects and runs them.

### Inference (`src/graph/inference`)
- `infer::Infer` is the interface. `infer::MultipleInferenceInstances<T>` (`src/graph/inference/core/MultipleInferenceInstances.h`) provides multi-GPU multi-instance scheduling — constructed with a `device_list` (vector of GPU indices, one entry per instance). `InferNode` wraps an inference instance so multiple pipelines share one instance.
- TensorRT path: `src/graph/inference/trt/YoloInfer` implements inference, graph adapters live in `src/graph/node`, and complete detection pipelines live in `src/graph/pipeline`. Engine wrappers remain in `src/graph/inference/trt` (`TRTEngine`, `EngineContext`).
- Triton client and server implementations live under `src/graph/inference/triton` (remote inference via the C++ client SDK in `vendor/triton_client`).

See README.md for a ~30-line end-to-end usage example (build `MultipleInferenceInstances` → `YoloDetectPipeline` → `Start()`).

### CUDA kernels (`src/graph/cuda`)
Preprocess/postprocess kernels, CUDA tools (`GpuImage`, `GpuTensor`, `GpuMemory`, `GpuWorkspace`, `AffineMatrix`), and `cuosd` for on-GPU text/box drawing (uses bundled `stb_truetype`, no pango/cairo dependency).

## Model conversion
Use ONNX + `trtexec`. Helper script: `tools/onnx2trtengine.sh` (edit dynamic shape / quantization precision / max batch). Sample models in `resource/models`, labels in `resource/labels`, test media in `resource/test_video` and `resource/test_img`.

## Third-party environment
ffmpeg 5.2, opencv 4.8 (legacy; core no longer links OpenCV), TensorRT 8.6, gcc ≥7.5. `addons/BuildBaseEnv.sh` builds ffmpeg+opencv — note ffmpeg must be recompiled with NVIDIA hwaccel enabled (not on by default). Dev containers under `tools/{tensorrt,triton_server,triton_client}_dev_env`. oatpp 1.3.0 / oatpp-swagger are required (HTTP/Swagger). Code style: `.clang-format` (C++17).

## Segmentation
yolov8-seg works: `YoloType::V8Seg` in `YoloDetectionInfer` decodes masks, `ImageDrawNode` renders them via cuOSD `cuosd_draw_segmentmask`. See `test/test_seg_osd_jpeg.cpp` (decode→seg→OSD box+mask→NVJPEG). Convert the seg engine with `resource/models/onnx2engine.sh yolov8n-seg.dynamic.transd.onnx`.

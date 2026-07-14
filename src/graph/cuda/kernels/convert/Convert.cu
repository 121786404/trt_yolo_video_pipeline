#include "Convert.cuh"

#include "graph/cuda/tools/cuda_tools.h"
#include "graph/cuda/kernels/common/NV12ColorConvert.cuh"

#include <cuda_runtime.h>

namespace video_pipeline::cuda {

using namespace video_pipeline::cuda;

static __device__ __forceinline__ int sample_yuv420_chroma_fancy(const uint8_t *plane,
                                                                 int            pitch,
                                                                 int            chroma_width,
                                                                 int            chroma_height,
                                                                 int            x,
                                                                 int            y) {
    int cx = x >> 1;
    int cy = y >> 1;

    int near_y = clamp_int(cy, 0, chroma_height - 1);
    int far_y  = clamp_int((y & 1) ? cy + 1 : cy - 1, 0, chroma_height - 1);

    auto colsum = [&](int xx) {
        xx = clamp_int(xx, 0, chroma_width - 1);
        int near_value = plane[near_y * pitch + xx];
        int far_value  = plane[far_y * pitch + xx];
        return near_value * 3 + far_value;
    };

    int thiscolsum = colsum(cx);
    if ((x & 1) == 0) {
        return (cx == 0) ? ((thiscolsum * 4 + 8) >> 4)
                         : ((thiscolsum * 3 + colsum(cx - 1) + 8) >> 4);
    }
    return (cx >= chroma_width - 1) ? ((thiscolsum * 4 + 7) >> 4)
                                    : ((thiscolsum * 3 + colsum(cx + 1) + 7) >> 4);
}

static __global__ void convert_yuv420p_to_bgr_kernel(const uint8_t *y_plane,
                                                     const uint8_t *u_plane,
                                                     const uint8_t *v_plane,
                                                     int            y_pitch,
                                                     int            uv_pitch,
                                                     int            width,
                                                     int            height,
                                                     uint8_t       *dst,
                                                     int            dst_pitch,
                                                     int            edge) {
    int position = blockDim.x * blockIdx.x + threadIdx.x;
    if (position >= edge) {
        return;
    }

    int x = position % width;
    int y = position / width;
    int chroma_width  = (width + 1) >> 1;
    int chroma_height = (height + 1) >> 1;

    int yy = static_cast<int>(y_plane[y * y_pitch + x]);
    int cb = sample_yuv420_chroma_fancy(u_plane, uv_pitch, chroma_width, chroma_height, x, y);
    int cr = sample_yuv420_chroma_fancy(v_plane, uv_pitch, chroma_width, chroma_height, x, y);

    float bf, gf, rf;
    yuv_to_bgr_libjpeg_full_range(static_cast<float>(yy), static_cast<float>(cb),
                          static_cast<float>(cr), bf, gf, rf);

    uint8_t *out = dst + y * dst_pitch + x * 3;
    out[0] = static_cast<uint8_t>(bf);
    out[1] = static_cast<uint8_t>(gf);
    out[2] = static_cast<uint8_t>(rf);
}

static __global__ void pack_yuv420p_to_nv12_kernel(const uint8_t *y_plane,
                                                   const uint8_t *u_plane,
                                                   const uint8_t *v_plane,
                                                   int            y_pitch,
                                                   int            uv_pitch,
                                                   int            width,
                                                   int            height,
                                                   uint8_t       *dst_nv12,
                                                   int            dst_pitch,
                                                   int            edge) {
    int position = blockIdx.x * blockDim.x + threadIdx.x;
    int y_size = width * height;
    if (position < y_size) {
        int x = position % width;
        int y = position / width;
        dst_nv12[y * dst_pitch + x] = y_plane[y * y_pitch + x];
    }

    int uv_pos = position - y_size;
    int cw = width >> 1;
    int ch = height >> 1;
    int uv_size = cw * ch;
    if (uv_pos >= 0 && uv_pos < uv_size) {
        int x = uv_pos % cw;
        int y = uv_pos / cw;
        uint8_t *uv = dst_nv12 + static_cast<size_t>(dst_pitch) * height +
                      static_cast<size_t>(y) * dst_pitch + x * 2;
        uv[0] = u_plane[y * uv_pitch + x];
        uv[1] = v_plane[y * uv_pitch + x];
    }
}

void convertYUV420PlanarToBGRInvoker(const video_pipeline::graph::GpuImage &source,
                                     video_pipeline::graph::GpuImage &output,
                                     cudaStream_t   stream) {
    if (!source.isYuv420p() || output.format() != video_pipeline::graph::GpuPixelFormat::BGR8 ||
        source.width() != output.width() || source.height() != output.height()) {
        return;
    }
    const auto &y_plane = source.plane(0);
    const auto &u_plane = source.plane(1);
    const auto &v_plane = source.plane(2);
    const auto &dst_plane = output.plane(0);
    const auto *y = y_plane.basePtr;
    const auto *u = u_plane.basePtr;
    const auto *v = v_plane.basePtr;
    int y_pitch = y_plane.rowStride;
    int uv_pitch = u_plane.rowStride;
    auto *dst = dst_plane.basePtr;
    int dst_pitch = dst_plane.rowStride;
    int width = source.width();
    int height = source.height();
    if (!y || !u || !v || !dst || width <= 0 || height <= 0) {
        return;
    }

    int  jobs  = width * height;
    auto grid  = grid_dims(jobs);
    auto block = block_dims(jobs);
    convert_yuv420p_to_bgr_kernel<<<grid, block, 0, stream>>>(
        y, u, v, y_pitch, uv_pitch, width, height, dst, dst_pitch, jobs);
}

void packYUV420PlanarToNV12Invoker(const video_pipeline::graph::GpuImage &source,
                                   video_pipeline::graph::GpuImage &output,
                                   cudaStream_t   stream) {
    if (!source.isYuv420p() || !output.isNv12() || source.width() != output.width() ||
        source.height() != output.height()) {
        return;
    }
    const auto &y_plane = source.plane(0);
    const auto &u_plane = source.plane(1);
    const auto &v_plane = source.plane(2);
    const auto &dst_plane = output.plane(0);
    const auto *y = y_plane.basePtr;
    const auto *u = u_plane.basePtr;
    const auto *v = v_plane.basePtr;
    int y_pitch = y_plane.rowStride;
    int uv_pitch = u_plane.rowStride;
    auto *dst_nv12 = dst_plane.basePtr;
    int dst_pitch = dst_plane.rowStride;
    int width = source.width();
    int height = source.height();
    if (!y || !u || !v || !dst_nv12 || width <= 0 || height <= 0) {
        return;
    }
    int jobs = width * height + (width >> 1) * (height >> 1);
    auto grid = grid_dims(jobs);
    auto block = block_dims(jobs);
    pack_yuv420p_to_nv12_kernel<<<grid, block, 0, stream>>>(
        y, u, v, y_pitch, uv_pitch, width, height, dst_nv12, dst_pitch, jobs);
}

}  // namespace video_pipeline::cuda

#pragma once

namespace video_pipeline::cuda {
namespace perspective_detail {

constexpr int kInterBits          = 5;
constexpr int kInterTabSize       = 1 << kInterBits;
constexpr int kCoefBits           = 15;
constexpr int kCoefScale          = 1 << kCoefBits;
constexpr int kCoefRoundDelta     = 1 << (kCoefBits - 1);
constexpr int kCubicKernelSize    = 4;
constexpr int kCubicTableElements = kInterTabSize * kInterTabSize * 16;

}  // namespace perspective_detail
}  // namespace video_pipeline::cuda

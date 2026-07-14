#pragma once

#include <cstddef>

namespace ImagePreprocess {

enum class NormType : int { None = 0, MeanStd = 1, AlphaBeta = 2 };

enum class ChannelType : int { None = 0, Invert = 1 };

struct Norm {
    float mean[3]{};
    float std[3]{};
    float alpha{}, beta{};
    NormType type = NormType::None;
    ChannelType channel_type = ChannelType::None;

    static Norm mean_std(const float mean[3],
                         const float std[3],
                         float alpha = 1 / 255.0f,
                         ChannelType channel_type = ChannelType::None) {
        Norm out;
        out.type = NormType::MeanStd;
        out.alpha = alpha;
        out.channel_type = channel_type;
        out.mean[0] = mean[0];
        out.mean[1] = mean[1];
        out.mean[2] = mean[2];
        out.std[0] = std[0];
        out.std[1] = std[1];
        out.std[2] = std[2];
        return out;
    }

    static Norm alpha_beta(float alpha,
                           float beta = 0,
                           ChannelType channel_type = ChannelType::None) {
        Norm out;
        out.type = NormType::AlphaBeta;
        out.alpha = alpha;
        out.beta = beta;
        out.channel_type = channel_type;
        return out;
    }

    static Norm None() {
        return {};
    }
};

enum class InterpolationFlags {
    INTER_NEAREST = 0,
    INTER_LINEAR = 1,
    INTER_CUBIC = 2,
    INTER_AREA = 3,
};

enum class BorderTypes {
    BORDER_CONSTANT = 0,
    BORDER_REPLICATE = 1,
};

struct ResizeAreaTableMeta {
    std::size_t x_offsets{};
    std::size_t x_indices{};
    std::size_t x_weights{};
    std::size_t y_offsets{};
    std::size_t y_indices{};
    std::size_t y_weights{};
    std::size_t bytes{};
    int x_entries{};
    int y_entries{};
};

}  // namespace ImagePreprocess

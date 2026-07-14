//
// Created by lijin on 2023/12/19.
//

#ifndef VIDEOPIPELINE_DETECTIONINFO_H
#define VIDEOPIPELINE_DETECTIONINFO_H

#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace video_pipeline::infer {

// Shared detector labels and post-processing thresholds.
class DetectionInfo {
public:
    DetectionInfo()  = default;
    ~DetectionInfo() = default;

    /**
     * 获取最佳类别id
     * @param src            输入地址
     * @param classNums      类别数
     * @param bestClassScore 最大类别得分
     * @param bestClassId    最大类别id
     */
    static void get_best_class_id(const float *src,
                                  const int    classNums,
                                  float       &bestClassScore,
                                  int         &bestClassId) {
        bestClassScore = 0;
        bestClassId    = 0;
        for (int i = 0; i < classNums; ++i) {
            if (src[i] > bestClassScore) {
                bestClassScore = src[i];
                bestClassId    = i;
            }
        }
    }

    /**
     * 加载类别名称, 一行一个类别名称
     * @param class_name_path
     */
    void load_class_names(const std::string &class_name_path) {
        std::ifstream infile(class_name_path);
        if (!infile.good()) {
            throw std::runtime_error("Failed to access class name path: " + class_name_path);
        }

        std::vector<std::string> class_names;
        std::string              line;
        while (std::getline(infile, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            class_names.emplace_back(line);
        }
        set_class_names(class_names);
        set_class_nums(static_cast<int>(class_names.size()));
    }

    void set_class_nums(int class_nums) {
        m_class_nums = class_nums;
    }

    int get_class_nums() const {
        return m_class_nums;
    }

    void set_class_names(const std::vector<std::string> &class_names) {
        m_class_names = class_names;
    }

    std::vector<std::string> get_class_names() const {
        return m_class_names;
    }

    void set_confidence_threshold(float confidence_threshold) {
        m_confidence_threshold = confidence_threshold;
    }

    float get_confidence_threshold() const {
        return m_confidence_threshold;
    }

    void set_nms_threshold(float nms_threshold) {
        m_nms_threshold = nms_threshold;
    }

    float get_nms_threshold() const {
        return m_nms_threshold;
    }

protected:
    int                      m_class_nums           = 0;    // 检测器类别数
    std::vector<std::string> m_class_names;                 // 检测器类别名称
    float                    m_confidence_threshold = 0.0f; // 置信度阈值
    float                    m_nms_threshold        = 0.0f; // nms阈值
};

}  // namespace video_pipeline::infer

#endif  // VIDEOPIPELINE_DETECTIONINFO_H

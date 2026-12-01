#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace prism {

// A lightweight, anonymous appearance signature for short-lived, same-camera
// object tracking. It is deliberately not a face template or a person identity.
struct AppearanceFingerprint {
    static constexpr int kHueBins = 12;
    static constexpr int kSaturationBins = 4;
    static constexpr int kVerticalZones = 2;
    static constexpr std::size_t kColorFeatures =
        kHueBins * kSaturationBins * kVerticalZones;
    static constexpr int kGraySide = 8;
    static constexpr std::size_t kGrayFeatures = kGraySide * kGraySide;
    static constexpr std::size_t kFeatureCount = kColorFeatures + kGrayFeatures;

    std::array<float, kFeatureCount> values{};
    bool valid{};
};

inline void normalizeFingerprint(AppearanceFingerprint& fingerprint) {
    for (int zone = 0; zone < AppearanceFingerprint::kVerticalZones; ++zone) {
        const std::size_t begin = static_cast<std::size_t>(
            zone * AppearanceFingerprint::kHueBins * AppearanceFingerprint::kSaturationBins);
        const std::size_t end = begin + static_cast<std::size_t>(
            AppearanceFingerprint::kHueBins * AppearanceFingerprint::kSaturationBins);
        float sum = 0.0f;
        for (std::size_t i = begin; i < end; ++i) sum += fingerprint.values[i];
        if (sum > 0.0f) {
            for (std::size_t i = begin; i < end; ++i) fingerprint.values[i] /= sum;
        }
    }

    const std::size_t grayBegin = AppearanceFingerprint::kColorFeatures;
    float norm = 0.0f;
    for (std::size_t i = grayBegin; i < fingerprint.values.size(); ++i)
        norm += fingerprint.values[i] * fingerprint.values[i];
    norm = std::sqrt(norm);
    if (norm > 1e-6f) {
        for (std::size_t i = grayBegin; i < fingerprint.values.size(); ++i)
            fingerprint.values[i] /= norm;
    }
}

inline AppearanceFingerprint makeAppearanceFingerprint(const cv::Mat& bgrFrame,
                                                         cv::Rect box) {
    AppearanceFingerprint result;
    if (bgrFrame.empty() || bgrFrame.type() != CV_8UC3) return result;

    box &= cv::Rect(0, 0, bgrFrame.cols, bgrFrame.rows);
    if (box.width < 12 || box.height < 12) return result;

    const cv::Mat crop = bgrFrame(box);
    cv::Mat hsv;
    cv::cvtColor(crop, hsv, cv::COLOR_BGR2HSV);

    constexpr int hueBins = AppearanceFingerprint::kHueBins;
    constexpr int saturationBins = AppearanceFingerprint::kSaturationBins;
    for (int y = 0; y < hsv.rows; ++y) {
        const auto* row = hsv.ptr<cv::Vec3b>(y);
        const int zone = std::min(
            AppearanceFingerprint::kVerticalZones - 1,
            y * AppearanceFingerprint::kVerticalZones / hsv.rows);
        for (int x = 0; x < hsv.cols; ++x) {
            const int hue = std::min(hueBins - 1, row[x][0] * hueBins / 180);
            const int saturation = std::min(saturationBins - 1,
                row[x][1] * saturationBins / 256);
            const std::size_t index =
                static_cast<std::size_t>(zone * hueBins * saturationBins +
                                         hue * saturationBins + saturation);
            result.values[index] += 1.0f;
        }
    }

    cv::Mat gray;
    cv::cvtColor(crop, gray, cv::COLOR_BGR2GRAY);
    cv::Mat small;
    cv::resize(gray, small,
               cv::Size(AppearanceFingerprint::kGraySide,
                        AppearanceFingerprint::kGraySide),
               0.0, 0.0, cv::INTER_AREA);
    cv::Scalar mean, deviation;
    cv::meanStdDev(small, mean, deviation);
    const float scale = deviation[0] > 1.0 ? static_cast<float>(deviation[0]) : 1.0f;
    for (int y = 0; y < AppearanceFingerprint::kGraySide; ++y) {
        const auto* row = small.ptr<unsigned char>(y);
        for (int x = 0; x < AppearanceFingerprint::kGraySide; ++x) {
            const std::size_t index = AppearanceFingerprint::kColorFeatures +
                static_cast<std::size_t>(y * AppearanceFingerprint::kGraySide + x);
            result.values[index] = (static_cast<float>(row[x]) -
                                    static_cast<float>(mean[0])) / scale;
        }
    }

    normalizeFingerprint(result);
    result.valid = true;
    return result;
}

// Returns a distance in [0, 1]. Color histograms provide the main signal;
// normalized low-resolution luminance structure is a weaker tie-breaker.
inline float appearanceDistance(const AppearanceFingerprint& first,
                                const AppearanceFingerprint& second) {
    if (!first.valid || !second.valid) return 1.0f;

    float zoneDistances = 0.0f;
    constexpr std::size_t zoneSize =
        AppearanceFingerprint::kHueBins * AppearanceFingerprint::kSaturationBins;
    for (int zone = 0; zone < AppearanceFingerprint::kVerticalZones; ++zone) {
        const std::size_t begin = static_cast<std::size_t>(zone) * zoneSize;
        float coefficient = 0.0f;
        for (std::size_t i = begin; i < begin + zoneSize; ++i) {
            coefficient += std::sqrt(std::max(0.0f, first.values[i] * second.values[i]));
        }
        zoneDistances += std::sqrt(std::max(0.0f, 1.0f - std::min(1.0f, coefficient)));
    }
    const float colorDistance =
        zoneDistances / static_cast<float>(AppearanceFingerprint::kVerticalZones);

    float dot = 0.0f;
    for (std::size_t i = AppearanceFingerprint::kColorFeatures;
         i < AppearanceFingerprint::kFeatureCount; ++i) {
        dot += first.values[i] * second.values[i];
    }
    const float structureDistance = 0.5f * (1.0f - std::clamp(dot, -1.0f, 1.0f));
    return std::clamp(0.82f * colorDistance + 0.18f * structureDistance, 0.0f, 1.0f);
}

inline void updateAppearanceMemory(AppearanceFingerprint& memory,
                                   const AppearanceFingerprint& observation,
                                   float observationWeight) {
    if (!observation.valid) return;
    if (!memory.valid) {
        memory = observation;
        return;
    }
    const float weight = std::clamp(observationWeight, 0.0f, 1.0f);
    for (std::size_t i = 0; i < memory.values.size(); ++i) {
        memory.values[i] = memory.values[i] * (1.0f - weight) +
                           observation.values[i] * weight;
    }
    normalizeFingerprint(memory);
}

} // namespace prism

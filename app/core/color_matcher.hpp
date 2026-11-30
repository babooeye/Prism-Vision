#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace prism {

struct LabColor { double l{}, a{}, b{}; };

struct ColorMatch {
    std::string name;
    double deltaE{};
    cv::Scalar medianBgr{};
};

class ColorMatcher {
public:
    ColorMatcher() {
        const std::vector<std::pair<std::string, cv::Scalar>> colors{
            {"black", {0, 0, 0}}, {"white", {255, 255, 255}},
            {"red", {0, 0, 255}}, {"green", {0, 128, 0}},
            {"blue", {255, 0, 0}}, {"yellow", {0, 255, 255}},
            {"orange", {0, 165, 255}}, {"purple", {128, 0, 128}},
            {"cyan", {255, 255, 0}}, {"magenta", {255, 0, 255}},
            {"gray", {128, 128, 128}}, {"brown", {42, 42, 165}},
            {"navy", {128, 0, 0}}, {"teal", {128, 128, 0}},
            {"pink", {203, 192, 255}}
        };
        for (const auto& color : colors) palette_.push_back({color.first, toLab(color.second)});
    }

    ColorMatch match(const cv::Mat& bgrImage, cv::Rect region) const {
        if (bgrImage.empty() || bgrImage.type() != CV_8UC3) return {"unknown", 0.0, {}};
        region &= cv::Rect(0, 0, bgrImage.cols, bgrImage.rows);
        if (region.empty()) return {"unknown", 0.0, {}};
        const cv::Mat patch = bgrImage(region);
        std::vector<cv::Mat> channels;
        cv::split(patch, channels);
        cv::Scalar median;
        for (int channel = 0; channel < 3; ++channel) {
            std::vector<unsigned char> values;
            values.reserve(patch.total());
            for (int y = 0; y < channels[channel].rows; ++y) {
                const auto* row = channels[channel].ptr<unsigned char>(y);
                values.insert(values.end(), row, row + channels[channel].cols);
            }
            auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
            std::nth_element(values.begin(), middle, values.end());
            median[channel] = *middle;
        }
        const LabColor sample = toLab(median);
        ColorMatch best{"unknown", std::numeric_limits<double>::infinity(), median};
        for (const auto& entry : palette_) {
            const double distance = deltaE2000(sample, entry.second);
            if (distance < best.deltaE) best = {entry.first, distance, median};
        }
        return best;
    }

    static double deltaE2000(const LabColor& first, const LabColor& second) {
        constexpr double pi = 3.14159265358979323846;
        const auto radians = [pi](double degrees) { return degrees * pi / 180.0; };
        const auto degrees = [pi](double angle) {
            double value = angle * 180.0 / pi;
            return value < 0.0 ? value + 360.0 : value;
        };
        const double c1 = std::hypot(first.a, first.b);
        const double c2 = std::hypot(second.a, second.b);
        const double cbar = (c1 + c2) / 2.0;
        const double cbar7 = std::pow(cbar, 7.0);
        const double twentyFive7 = std::pow(25.0, 7.0);
        const double g = 0.5 * (1.0 - std::sqrt(cbar7 / (cbar7 + twentyFive7)));
        const double a1p = (1.0 + g) * first.a;
        const double a2p = (1.0 + g) * second.a;
        const double c1p = std::hypot(a1p, first.b);
        const double c2p = std::hypot(a2p, second.b);
        const double h1p = (c1p == 0.0) ? 0.0 : degrees(std::atan2(first.b, a1p));
        const double h2p = (c2p == 0.0) ? 0.0 : degrees(std::atan2(second.b, a2p));

        const double deltaLp = second.l - first.l;
        const double deltaCp = c2p - c1p;
        double deltahp = 0.0;
        if (c1p * c2p != 0.0) {
            const double difference = h2p - h1p;
            if (std::abs(difference) <= 180.0) deltahp = difference;
            else if (difference > 180.0) deltahp = difference - 360.0;
            else deltahp = difference + 360.0;
        }
        const double deltaHp = 2.0 * std::sqrt(c1p * c2p) * std::sin(radians(deltahp / 2.0));
        const double lbarp = (first.l + second.l) / 2.0;
        const double cbarp = (c1p + c2p) / 2.0;
        double hbarp = h1p + h2p;
        if (c1p * c2p == 0.0) hbarp = h1p + h2p;
        else if (std::abs(h1p - h2p) <= 180.0) hbarp = (h1p + h2p) / 2.0;
        else if (h1p + h2p < 360.0) hbarp = (h1p + h2p + 360.0) / 2.0;
        else hbarp = (h1p + h2p - 360.0) / 2.0;

        const double t = 1.0 - 0.17 * std::cos(radians(hbarp - 30.0))
            + 0.24 * std::cos(radians(2.0 * hbarp))
            + 0.32 * std::cos(radians(3.0 * hbarp + 6.0))
            - 0.20 * std::cos(radians(4.0 * hbarp - 63.0));
        const double deltaTheta = 30.0 * std::exp(-std::pow((hbarp - 275.0) / 25.0, 2.0));
        const double rc = 2.0 * std::sqrt(std::pow(cbarp, 7.0) /
            (std::pow(cbarp, 7.0) + twentyFive7));
        const double sl = 1.0 + 0.015 * std::pow(lbarp - 50.0, 2.0) /
            std::sqrt(20.0 + std::pow(lbarp - 50.0, 2.0));
        const double sc = 1.0 + 0.045 * cbarp;
        const double sh = 1.0 + 0.015 * cbarp * t;
        const double rt = -std::sin(radians(2.0 * deltaTheta)) * rc;
        const double lTerm = deltaLp / sl;
        const double cTerm = deltaCp / sc;
        const double hTerm = deltaHp / sh;
        return std::sqrt(lTerm * lTerm + cTerm * cTerm + hTerm * hTerm + rt * cTerm * hTerm);
    }

private:
    std::vector<std::pair<std::string, LabColor>> palette_;

    static LabColor toLab(const cv::Scalar& bgr) {
        cv::Mat pixel(1, 1, CV_8UC3, cv::Scalar(
            std::clamp(bgr[0], 0.0, 255.0),
            std::clamp(bgr[1], 0.0, 255.0),
            std::clamp(bgr[2], 0.0, 255.0)));
        cv::Mat lab;
        cv::cvtColor(pixel, lab, cv::COLOR_BGR2Lab);
        const auto value = lab.at<cv::Vec3b>(0, 0);
        return {value[0] * (100.0 / 255.0), static_cast<double>(value[1]) - 128.0,
                static_cast<double>(value[2]) - 128.0};
    }
};

} // namespace prism

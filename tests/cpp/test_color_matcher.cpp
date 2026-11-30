#include "../../app/core/color_matcher.hpp"

#include <cmath>

int main() {
    const double known = prism::ColorMatcher::deltaE2000(
        {50.0, 2.6772, -79.7751}, {50.0, 0.0, -82.7485});
    if (std::abs(known - 2.0425) > 0.001) return 1;

    prism::ColorMatcher matcher;
    cv::Mat red(24, 24, CV_8UC3, cv::Scalar(0, 0, 255));
    // A small number of corrupted pixels must not overturn the median sample.
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x)
            red.at<cv::Vec3b>(y, x) = cv::Vec3b(255, 255, 255);
    const auto result = matcher.match(red, cv::Rect(0, 0, red.cols, red.rows));
    if (result.name != "red") return 2;
    if (result.deltaE > 0.5) return 3;
    return 0;
}

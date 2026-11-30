#include "../../app/core/iou_tracker.hpp"

#include <vector>

int main() {
    prism::IoUTracker tracker;
    const std::vector<prism::TrackView> first{{0, cv::Rect(10, 10, 40, 40), 0.9f, 2}};
    const auto created = tracker.update(first);
    if (created.size() != 1 || created[0].id != 1) return 1;

    const std::vector<prism::TrackView> next{{0, cv::Rect(12, 10, 40, 40), 0.8f, 2}};
    const auto continued = tracker.update(next);
    if (continued.size() != 1 || continued[0].id != 1) return 2;

    const std::vector<prism::TrackView> otherClass{{0, cv::Rect(12, 10, 40, 40), 0.8f, 3}};
    const auto distinct = tracker.update(otherClass);
    if (distinct.size() != 1 || distinct[0].id != 2) return 3;

    for (int frame = 0; frame < 13; ++frame) tracker.update({});
    if (!tracker.update({}).empty()) return 4;
    return 0;
}

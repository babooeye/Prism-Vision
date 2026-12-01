#include "../../app/core/iou_tracker.hpp"

#include <opencv2/imgproc.hpp>
#include <vector>

int main() {
    prism::IoUTracker::Settings settings;
    settings.maximumMissedFrames = 12;
    prism::IoUTracker tracker(settings);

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

    // A recently missing, visually matching object can recover its track ID
    // even when it reappears at a different position.
    tracker.reset();
    cv::Mat frame(100, 120, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::rectangle(frame, cv::Rect(10, 10, 28, 28), cv::Scalar(0, 0, 230), cv::FILLED);
    const std::vector<prism::TrackView> redAtStart{{0, cv::Rect(10, 10, 28, 28), 0.9f, 5}};
    const auto redCreated = tracker.update(redAtStart, frame);
    if (redCreated.size() != 1 || redCreated[0].id != 1) return 5;

    for (int i = 0; i < 3; ++i) tracker.update({}, frame);
    frame.setTo(cv::Scalar(255, 255, 255));
    cv::rectangle(frame, cv::Rect(78, 62, 28, 28), cv::Scalar(0, 0, 230), cv::FILLED);
    const std::vector<prism::TrackView> redReturned{{0, cv::Rect(78, 62, 28, 28), 0.88f, 5}};
    const auto reidentified = tracker.update(redReturned, frame);
    if (reidentified.size() != 1 || reidentified[0].id != 1) return 6;

    // Similar class but clearly different appearance should get a new ID.
    tracker.update({}, frame);
    frame.setTo(cv::Scalar(255, 255, 255));
    cv::rectangle(frame, cv::Rect(10, 62, 28, 28), cv::Scalar(230, 0, 0), cv::FILLED);
    const std::vector<prism::TrackView> blueObject{{0, cv::Rect(10, 62, 28, 28), 0.91f, 5}};
    const auto separate = tracker.update(blueObject, frame);
    if (separate.size() != 1 || separate[0].id != 2) return 7;

    return 0;
}

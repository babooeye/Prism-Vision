#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>
#include <opencv2/core.hpp>

namespace prism {

struct TrackView {
    std::uint64_t id{};
    cv::Rect box;
    float confidence{};
    int classId{};
};

class IoUTracker {
public:
    struct Settings {
        float minimumIoU{0.25f};
        int maximumMissedFrames{12};
        float smoothing{0.65f};
    };

    IoUTracker() = default;\n    explicit IoUTracker(Settings settings) : settings_(settings) {}

    std::vector<TrackView> update(const std::vector<TrackView>& detections) {
        struct Candidate { float overlap; size_t track; size_t detection; };
        std::vector<Candidate> candidates;
        for (size_t t = 0; t < tracks_.size(); ++t) {
            for (size_t d = 0; d < detections.size(); ++d) {
                if (tracks_[t].view.classId != detections[d].classId) continue;
                const float overlap = iou(tracks_[t].view.box, detections[d].box);
                if (overlap >= settings_.minimumIoU) candidates.push_back({overlap, t, d});
            }
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) { return a.overlap > b.overlap; });
        std::vector<bool> trackUsed(tracks_.size(), false);
        std::vector<bool> detectionUsed(detections.size(), false);
        for (const auto& candidate : candidates) {
            if (trackUsed[candidate.track] || detectionUsed[candidate.detection]) continue;
            auto& track = tracks_[candidate.track];
            const auto& detection = detections[candidate.detection];
            track.view.box = blend(track.view.box, detection.box, settings_.smoothing);
            track.view.confidence = detection.confidence;
            track.missed = 0;
            trackUsed[candidate.track] = true;
            detectionUsed[candidate.detection] = true;
        }
        for (size_t i = 0; i < tracks_.size(); ++i) {
            if (!trackUsed[i]) ++tracks_[i].missed;
        }
        tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
            [&](const Track& track) { return track.missed > settings_.maximumMissedFrames; }), tracks_.end());
        for (size_t i = 0; i < detections.size(); ++i) {
            if (detectionUsed[i]) continue;
            Track track;
            track.view = detections[i];
            track.view.id = nextId_++;
            tracks_.push_back(track);
        }
        std::vector<TrackView> visible;
        visible.reserve(tracks_.size());
        for (const auto& track : tracks_) {
            if (track.missed == 0) visible.push_back(track.view);
        }
        return visible;
    }

    void reset() { tracks_.clear(); nextId_ = 1; }

private:
    struct Track { TrackView view; int missed{}; };
    Settings settings_;
    std::vector<Track> tracks_;
    std::uint64_t nextId_{1};

    static float iou(const cv::Rect& a, const cv::Rect& b) {
        const int intersection = (a & b).area();
        const int combined = a.area() + b.area() - intersection;
        return combined > 0 ? static_cast<float>(intersection) / static_cast<float>(combined) : 0.0f;
    }

    cv::Rect blend(const cv::Rect& previous, const cv::Rect& current, float amount) const {
        const float keep = 1.0f - amount;
        return {
            cvRound(previous.x * keep + current.x * amount),
            cvRound(previous.y * keep + current.y * amount),
            std::max(1, cvRound(previous.width * keep + current.width * amount)),
            std::max(1, cvRound(previous.height * keep + current.height * amount))
        };
    }
};

} // namespace prism

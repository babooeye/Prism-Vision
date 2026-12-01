#pragma once

#include "appearance_memory.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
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
        int maximumMissedFrames{60};
        float smoothing{0.65f};
        float maximumAppearanceDistance{0.24f};
        float appearanceTieBreakWeight{0.18f};
        float appearanceUpdateWeight{0.18f};
        float reidentificationAgePenalty{0.0008f};
        float reidentificationUniquenessMargin{0.035f};
    };

    IoUTracker() = default;
    explicit IoUTracker(Settings settings) : settings_(settings) {}

    // Appearance memory is optional. Without a valid frame, the tracker
    // safely falls back to the original class-aware IoU behavior.
    std::vector<TrackView> update(const std::vector<TrackView>& detections,
                                  const cv::Mat& bgrFrame = cv::Mat()) {
        std::vector<AppearanceFingerprint> observations;
        observations.reserve(detections.size());
        for (const auto& detection : detections) {
            observations.push_back(makeAppearanceFingerprint(bgrFrame, detection.box));
        }

        struct Candidate { float cost; std::size_t track; std::size_t detection; };
        std::vector<bool> trackUsed(tracks_.size(), false);
        std::vector<bool> detectionUsed(detections.size(), false);

        // First match visible tracks by overlap. Appearance is a tie-breaker,
        // never a reason to connect two spatially unrelated visible objects.
        std::vector<Candidate> spatialCandidates;
        for (std::size_t t = 0; t < tracks_.size(); ++t) {
            if (tracks_[t].missed != 0) continue;
            for (std::size_t d = 0; d < detections.size(); ++d) {
                if (tracks_[t].view.classId != detections[d].classId) continue;
                const float overlap = iou(tracks_[t].view.box, detections[d].box);
                if (overlap < settings_.minimumIoU) continue;
                float cost = 1.0f - overlap;
                if (tracks_[t].appearance.valid && observations[d].valid) {
                    cost += settings_.appearanceTieBreakWeight *
                            appearanceDistance(tracks_[t].appearance, observations[d]);
                }
                spatialCandidates.push_back({cost, t, d});
            }
        }
        std::sort(spatialCandidates.begin(), spatialCandidates.end(),
                  [](const Candidate& a, const Candidate& b) { return a.cost < b.cost; });
        for (const auto& candidate : spatialCandidates) {
            if (trackUsed[candidate.track] || detectionUsed[candidate.detection]) continue;
            applyObservation(candidate.track, candidate.detection, detections, observations);
            trackUsed[candidate.track] = true;
            detectionUsed[candidate.detection] = true;
        }

        // Reconnect recently missing objects using appearance only when both
        // signatures are strong and the match is unambiguous in both directions.
        struct ReIdCandidate { float cost; std::size_t track; std::size_t detection; };
        std::vector<ReIdCandidate> reIdCandidates;
        std::vector<float> bestTrack(tracks_.size(), std::numeric_limits<float>::infinity());
        std::vector<float> secondTrack(tracks_.size(), std::numeric_limits<float>::infinity());
        std::vector<float> bestDetection(detections.size(), std::numeric_limits<float>::infinity());
        std::vector<float> secondDetection(detections.size(), std::numeric_limits<float>::infinity());

        for (std::size_t t = 0; t < tracks_.size(); ++t) {
            const auto& track = tracks_[t];
            if (trackUsed[t] || track.missed <= 0 ||
                track.missed > settings_.maximumMissedFrames || !track.appearance.valid) continue;
            for (std::size_t d = 0; d < detections.size(); ++d) {
                if (detectionUsed[d] || track.view.classId != detections[d].classId ||
                    !observations[d].valid) continue;
                const float appearance = appearanceDistance(track.appearance, observations[d]);
                if (appearance > settings_.maximumAppearanceDistance) continue;
                const float cost = appearance +
                    settings_.reidentificationAgePenalty * static_cast<float>(track.missed);
                reIdCandidates.push_back({cost, t, d});
                updateBest(cost, bestTrack[t], secondTrack[t]);
                updateBest(cost, bestDetection[d], secondDetection[d]);
            }
        }

        std::sort(reIdCandidates.begin(), reIdCandidates.end(),
                  [](const ReIdCandidate& a, const ReIdCandidate& b) { return a.cost < b.cost; });
        for (const auto& candidate : reIdCandidates) {
            if (trackUsed[candidate.track] || detectionUsed[candidate.detection]) continue;
            if (!isUniqueBest(candidate.cost, bestTrack[candidate.track], secondTrack[candidate.track]) ||
                !isUniqueBest(candidate.cost, bestDetection[candidate.detection],
                              secondDetection[candidate.detection])) continue;
            applyObservation(candidate.track, candidate.detection, detections, observations, true);
            trackUsed[candidate.track] = true;
            detectionUsed[candidate.detection] = true;
        }

        for (std::size_t t = 0; t < tracks_.size(); ++t) {
            if (!trackUsed[t]) ++tracks_[t].missed;
        }
        tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
            [&](const Track& track) {
                return track.missed > settings_.maximumMissedFrames;
            }), tracks_.end());

        for (std::size_t d = 0; d < detections.size(); ++d) {
            if (detectionUsed[d]) continue;
            Track track;
            track.view = detections[d];
            track.view.id = nextId_++;
            track.appearance = observations[d];
            tracks_.push_back(std::move(track));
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
    struct Track {
        TrackView view;
        AppearanceFingerprint appearance;
        int missed{};
    };

    Settings settings_;
    std::vector<Track> tracks_;
    std::uint64_t nextId_{1};

    static void updateBest(float value, float& best, float& second) {
        if (value < best) {
            second = best;
            best = value;
        } else if (value < second) {
            second = value;
        }
    }

    bool isUniqueBest(float value, float best, float second) const {
        return std::abs(value - best) <= 1e-6f &&
            (!std::isfinite(second) ||
             second - best >= settings_.reidentificationUniquenessMargin);
    }

    void applyObservation(std::size_t trackIndex, std::size_t detectionIndex,
                          const std::vector<TrackView>& detections,
                          const std::vector<AppearanceFingerprint>& observations,
                          bool reconnected = false) {
        auto& track = tracks_[trackIndex];
        const auto& detection = detections[detectionIndex];
        track.view.box = reconnected ? detection.box :
            blend(track.view.box, detection.box, settings_.smoothing);
        track.view.confidence = detection.confidence;
        track.missed = 0;
        updateAppearanceMemory(track.appearance, observations[detectionIndex],
                               settings_.appearanceUpdateWeight);
    }

    static float iou(const cv::Rect& a, const cv::Rect& b) {
        const int intersection = (a & b).area();
        const int combined = a.area() + b.area() - intersection;
        return combined > 0 ? static_cast<float>(intersection) /
                              static_cast<float>(combined) : 0.0f;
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

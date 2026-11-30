#include <windows.h>
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include "../core/iou_tracker.hpp"
#include "../core/color_matcher.hpp"

#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <cstdint>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
constexpr int kInputSize = 640;
constexpr UINT_PTR kTimerId = 1;
constexpr int kTimerMs = 33;

struct Detection {
    cv::Rect box;
    float score{};
    int classId{};
};

struct Overlay {\n    std::uint64_t id{};\n    cv::Rect box;\n    std::string label;\n    std::string color;\n    float confidence{};\n};\n\nstruct AppState {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "PrismVision"};
    Ort::SessionOptions options;
    std::unique_ptr<Ort::Session> session;
    Ort::AllocatorWithDefaultOptions allocator;
    std::string inputName;
    std::string outputName;
    std::vector<std::string> classNames;
    cv::VideoCapture camera;
    cv::Mat frame;
    cv::Mat display;
    prism::IoUTracker tracker;
    prism::ColorMatcher colorMatcher;
    std::wstring status{L"Prism Vision | Select a PrismFormer ONNX model"};
    bool ready{false};
};

std::unique_ptr<AppState> g_app;

std::wstring widen(const std::string& value) {
    if (value.empty()) return {};
    const int count = MultiByteToWideChar(CP_UTF8, 0, value.c_str(), -1, nullptr, 0);
    std::wstring result(static_cast<size_t>(count), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, value.c_str(), -1, result.data(), count);
    if (!result.empty() && result.back() == L'\0') result.pop_back();
    return result;
}

std::filesystem::path executableDirectory() {
    std::wstring path(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    path.resize(length);
    return std::filesystem::path(path).parent_path();
}

bool loadModel(AppState& app, const std::filesystem::path& modelPath) {
    try {
        app.options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        app.options.SetIntraOpNumThreads(2);
        app.session = std::make_unique<Ort::Session>(app.env, modelPath.c_str(), app.options);
        if (app.session->GetInputCount() != 1 || app.session->GetOutputCount() != 1) {
            app.status = L"Model contract error: expected one input and one output";
            app.session.reset();
            return false;
        }
        auto input = app.session->GetInputNameAllocated(0, app.allocator);
        auto output = app.session->GetOutputNameAllocated(0, app.allocator);
        app.inputName = input.get();
        app.outputName = output.get();
        const auto inputShape = app.session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (inputShape.size() != 4 || (inputShape[1] > 0 && inputShape[1] != 3)) {
            app.status = L"Model input must be NCHW RGB";
            app.session.reset();
            return false;
        }
        std::ifstream names(modelPath.parent_path() / "classes.txt");
        std::string line;
        while (std::getline(names, line)) if (!line.empty()) app.classNames.push_back(line);
        app.status = L"PrismFormer loaded | waiting for camera";
        return true;
    } catch (const Ort::Exception& error) {
        app.status = L"Model load failed: " + widen(error.what());
        app.session.reset();
        return false;
    }
}

std::vector<Detection> infer(AppState& app, const cv::Mat& bgr) {
    std::vector<Detection> detections;
    if (!app.session || bgr.empty()) return detections;

    cv::Mat resized, rgb, floatImage;
    cv::resize(bgr, resized, cv::Size(kInputSize, kInputSize));
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(floatImage, CV_32FC3, 1.0 / 255.0);

    std::vector<float> input(static_cast<size_t>(3 * kInputSize * kInputSize));
    for (int y = 0; y < kInputSize; ++y) {
        const auto* row = floatImage.ptr<cv::Vec3f>(y);
        for (int x = 0; x < kInputSize; ++x) {
            const size_t pixel = static_cast<size_t>(y * kInputSize + x);
            input[pixel] = row[x][0];
            input[static_cast<size_t>(kInputSize * kInputSize) + pixel] = row[x][1];
            input[static_cast<size_t>(2 * kInputSize * kInputSize) + pixel] = row[x][2];
        }
    }

    const std::array<int64_t, 4> inputShape{1, 3, kInputSize, kInputSize};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(), inputShape.data(), inputShape.size());
    const char* inputNames[] = {app.inputName.c_str()};
    const char* outputNames[] = {app.outputName.c_str()};
    auto outputs = app.session->Run(Ort::RunOptions{nullptr}, inputNames, &tensor, 1, outputNames, 1);
    if (outputs.empty() || !outputs[0].IsTensor()) return detections;

    auto info = outputs[0].GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    if (shape.size() != 3 || shape[0] != 1 || shape[2] < 6) return detections;
    const size_t candidates = static_cast<size_t>(shape[1]);
    const size_t channels = static_cast<size_t>(shape[2]);
    const float* values = outputs[0].GetTensorData<float>();
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> labels;
    std::vector<std::vector<int>> byClass(channels - 5);

    for (size_t i = 0; i < candidates; ++i) {
        const float* p = values + i * channels;
        const auto sigmoid = [](float v) { return 1.0f / (1.0f + std::exp(-std::clamp(v, -30.0f, 30.0f))); };
        const float objectness = sigmoid(p[4]);
        float bestClass = 0.0f;
        int bestLabel = 0;
        for (size_t c = 5; c < channels; ++c) {
            const float score = sigmoid(p[c]);
            if (score > bestClass) { bestClass = score; bestLabel = static_cast<int>(c - 5); }
        }
        const float score = objectness * bestClass;
        if (score < 0.30f) continue;
        const float cx = sigmoid(p[0]) * static_cast<float>(bgr.cols);
        const float cy = sigmoid(p[1]) * static_cast<float>(bgr.rows);
        const float width = sigmoid(p[2]) * static_cast<float>(bgr.cols);
        const float height = sigmoid(p[3]) * static_cast<float>(bgr.rows);
        const int left = std::clamp(static_cast<int>((cx - width * 0.5f)), 0, bgr.cols - 1);
        const int top = std::clamp(static_cast<int>((cy - height * 0.5f)), 0, bgr.rows - 1);
        const int right = std::clamp(static_cast<int>((cx + width * 0.5f)), left + 1, bgr.cols);
        const int bottom = std::clamp(static_cast<int>((cy + height * 0.5f)), top + 1, bgr.rows);
        boxes.emplace_back(left, top, right - left, bottom - top);
        scores.push_back(score);
        labels.push_back(bestLabel);
        byClass[static_cast<size_t>(bestLabel)].push_back(static_cast<int>(boxes.size() - 1));
    }

    // Suppress overlaps independently per class so a different class cannot
    // erase a valid overlapping detection.
    for (size_t classId = 0; classId < byClass.size(); ++classId) {
        std::vector<cv::Rect> classBoxes;
        std::vector<float> classScores;
        for (const int index : byClass[classId]) {
            classBoxes.push_back(boxes[static_cast<size_t>(index)]);
            classScores.push_back(scores[static_cast<size_t>(index)]);
        }
        std::vector<int> localKept;
        cv::dnn::NMSBoxes(classBoxes, classScores, 0.30f, 0.45f, localKept);
        for (const int localIndex : localKept) {
            const int originalIndex = byClass[classId][static_cast<size_t>(localIndex)];
            detections.push_back({boxes[static_cast<size_t>(originalIndex)],
                                  scores[static_cast<size_t>(originalIndex)],
                                  labels[static_cast<size_t>(originalIndex)]});
        }
    }
    return detections;
}

void paint(HWND window, AppState& app) {
    PAINTSTRUCT ps{};
    HDC dc = BeginPaint(window, &ps);
    RECT client{};
    GetClientRect(window, &client);
    if (!app.display.empty()) {
        cv::Mat rgb;
        cv::cvtColor(app.display, rgb, cv::COLOR_BGR2RGB);
        BITMAPINFO info{};
        info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth = rgb.cols;
        info.bmiHeader.biHeight = -rgb.rows;
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 24;
        info.bmiHeader.biCompression = BI_RGB;
        StretchDIBits(dc, 0, 0, client.right, client.bottom, 0, 0, rgb.cols, rgb.rows,
                      rgb.data, &info, DIB_RGB_COLORS, SRCCOPY);
    } else {
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, RGB(220, 230, 245));
        DrawTextW(dc, app.status.c_str(), -1, &client, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    }
    EndPaint(window, &ps);
}

void inferenceLoop(AppState& app) {
    std::uint64_t processedVersion = 0;
    while (app.inferenceRunning.load()) {
        cv::Mat inputFrame;
        std::uint64_t version = 0;
        {
            std::unique_lock lock(app.inferenceMutex);
            app.inferenceCv.wait(lock, [&] {
                return !app.inferenceRunning.load() || app.pendingVersion > processedVersion;
            });
            if (!app.inferenceRunning.load()) break;
            inputFrame = app.pendingFrame.clone();
            version = app.pendingVersion;
        }
        try {
            const auto detections = infer(app, inputFrame);
            std::vector<prism::TrackView> candidates;
            candidates.reserve(detections.size());
            for (const auto& detection : detections)
                candidates.push_back({0, detection.box, detection.score, detection.classId});
            const auto tracks = app.tracker.update(candidates);
            std::vector<Overlay> nextOverlays;
            nextOverlays.reserve(tracks.size());
            for (const auto& track : tracks) {
                const std::string name = track.classId < static_cast<int>(app.classNames.size())
                    ? app.classNames[static_cast<size_t>(track.classId)]
                    : "class " + std::to_string(track.classId);
                const auto color = app.colorMatcher.match(inputFrame, track.box);
                nextOverlays.push_back({track.id, track.box, name, color.name, track.confidence});
            }
            {
                std::lock_guard lock(app.inferenceMutex);
                app.overlays = std::move(nextOverlays);
                processedVersion = version;
            }
        } catch (...) {
            app.inferenceFailed.store(true);
            app.inferenceRunning.store(false);
            std::lock_guard lock(app.inferenceMutex);
            app.overlays.clear();
            break;
        }
    }
}

void startInferenceWorker(AppState& app) {
    if (!app.session) return;
    app.inferenceRunning.store(true);
    app.inferenceThread = std::thread([&app] { inferenceLoop(app); });
}

void stopInferenceWorker(AppState& app) {
    app.inferenceRunning.store(false);
    app.inferenceCv.notify_all();
    if (app.inferenceThread.joinable()) app.inferenceThread.join();
}

void updateFrame(HWND window, AppState& app) {
    if (!app.camera.isOpened()) return;
    if (!app.camera.read(app.frame) || app.frame.empty()) return;
    app.display = app.frame.clone();
    if (!app.session) {
        cv::putText(app.display, "PrismFormer model not loaded", cv::Point(20, 36),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(60, 190, 240), 2, cv::LINE_AA);
    } else if (app.inferenceFailed.load()) {
        cv::putText(app.display, "PrismFormer inference stopped - check model contract",
                    cv::Point(20, 36), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                    cv::Scalar(60, 190, 240), 2, cv::LINE_AA);
    } else {
        {
            std::lock_guard lock(app.inferenceMutex);
            app.pendingFrame = app.frame.clone();
            ++app.pendingVersion;
        }
        app.inferenceCv.notify_one();

        std::vector<Overlay> overlays;
        {
            std::lock_guard lock(app.inferenceMutex);
            overlays = app.overlays;
        }
        for (const auto& item : overlays) {
            cv::rectangle(app.display, item.box, cv::Scalar(70, 220, 150), 2, cv::LINE_AA);
            const std::string label = "#" + std::to_string(item.id) + " " + item.label
                + " | " + item.color + " " + cv::format("%.2f", item.confidence);
            cv::putText(app.display, label, item.box.tl() + cv::Point(0, -6),
                        cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(70, 220, 150), 2, cv::LINE_AA);
        }
    }
    InvalidateRect(window, nullptr, FALSE);
}


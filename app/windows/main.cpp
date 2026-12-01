#include <windows.h>
#include <commdlg.h>
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include "../core/iou_tracker.hpp"
#include "../core/color_matcher.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr int kInputSize = 640;
constexpr UINT_PTR kTimerId = 1;
constexpr int kTimerMs = 33;
constexpr int kMenuLoadModel = 1001;
constexpr int kMenuStartCamera = 1002;
constexpr int kMenuStopCamera = 1003;

struct Detection {
    cv::Rect box;
    float score{};
    int classId{};
};

struct Overlay {
    std::uint64_t id{};
    cv::Rect box;
    std::string label;
    std::string color;
    float confidence{};
};

struct AppState {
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
    std::wstring status{L"Prism Vision | File > Load PrismFormer model"};
    std::mutex inferenceMutex;
    std::condition_variable inferenceCv;
    cv::Mat pendingFrame;
    std::uint64_t pendingVersion{};
    std::vector<Overlay> overlays;
    std::atomic<bool> inferenceRunning{false};
    std::atomic<bool> inferenceFailed{false};
    std::thread inferenceThread;
};

std::unique_ptr<AppState> g_app;

std::wstring widen(const std::string& value) {
    if (value.empty()) return {};
    const int count = MultiByteToWideChar(CP_UTF8, 0, value.c_str(), -1, nullptr, 0);
    if (count <= 1) return {};
    std::wstring result(static_cast<size_t>(count), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, value.c_str(), -1, result.data(), count);
    result.pop_back();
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
        auto candidate = std::make_unique<Ort::Session>(app.env, modelPath.c_str(), app.options);
        if (candidate->GetInputCount() != 1 || candidate->GetOutputCount() != 1) {
            app.status = L"Model contract error: expected one input and one output";
            return false;
        }
        auto input = candidate->GetInputNameAllocated(0, app.allocator);
        auto output = candidate->GetOutputNameAllocated(0, app.allocator);
        const auto inputInfo = candidate->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        const auto outputInfo = candidate->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo();
        const auto inputShape = inputInfo.GetShape();
        const auto outputShape = outputInfo.GetShape();
        const bool inputShapeValid = inputShape.size() == 4 &&
            (inputShape[0] < 0 || inputShape[0] == 1) &&
            (inputShape[1] < 0 || inputShape[1] == 3) &&
            (inputShape[2] < 0 || inputShape[2] == kInputSize) &&
            (inputShape[3] < 0 || inputShape[3] == kInputSize);
        const bool outputShapeValid = outputShape.size() == 3 &&
            (outputShape[0] < 0 || outputShape[0] == 1) &&
            (outputShape[2] < 0 || outputShape[2] >= 6);
        if (!inputShapeValid || !outputShapeValid ||
            inputInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            outputInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            app.status = L"Model contract error: expected float [1,3,640,640] input and float [1,N,5+C] output";
            return false;
        }
        std::vector<std::string> names;
        std::ifstream stream(modelPath.parent_path() / "classes.txt");
        std::string line;
        while (std::getline(stream, line)) if (!line.empty()) names.push_back(line);

        app.session = std::move(candidate);
        app.inputName = input.get();
        app.outputName = output.get();
        app.classNames = std::move(names);
        app.inferenceFailed.store(false);
        app.tracker.reset();
        app.status = L"PrismFormer loaded | start the camera";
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
    auto tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(),
                                                   inputShape.data(), inputShape.size());
    const char* inputNames[] = {app.inputName.c_str()};
    const char* outputNames[] = {app.outputName.c_str()};
    auto outputs = app.session->Run(Ort::RunOptions{nullptr}, inputNames, &tensor, 1, outputNames, 1);
    if (outputs.empty() || !outputs[0].IsTensor()) return detections;

    const auto shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 3 || shape[0] != 1 || shape[2] < 6) return detections;
    const size_t candidates = static_cast<size_t>(shape[1]);
    const size_t channels = static_cast<size_t>(shape[2]);
    const float* values = outputs[0].GetTensorData<float>();
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> labels;
    std::vector<std::vector<int>> byClass(channels - 5);
    const auto sigmoid = [](float v) {
        return 1.0f / (1.0f + std::exp(-std::clamp(v, -30.0f, 30.0f)));
    };

    for (size_t i = 0; i < candidates; ++i) {
        const float* p = values + i * channels;
        const float objectness = sigmoid(p[4]);
        float bestClass = 0.0f;
        int bestLabel = 0;
        for (size_t c = 5; c < channels; ++c) {
            const float score = sigmoid(p[c]);
            if (score > bestClass) {
                bestClass = score;
                bestLabel = static_cast<int>(c - 5);
            }
        }
        const float score = objectness * bestClass;
        if (score < 0.30f) continue;

        const float cx = sigmoid(p[0]) * static_cast<float>(bgr.cols);
        const float cy = sigmoid(p[1]) * static_cast<float>(bgr.rows);
        const float width = sigmoid(p[2]) * static_cast<float>(bgr.cols);
        const float height = sigmoid(p[3]) * static_cast<float>(bgr.rows);
        const int left = std::clamp(static_cast<int>(cx - width * 0.5f), 0, bgr.cols - 1);
        const int top = std::clamp(static_cast<int>(cy - height * 0.5f), 0, bgr.rows - 1);
        const int right = std::clamp(static_cast<int>(cx + width * 0.5f), left + 1, bgr.cols);
        const int bottom = std::clamp(static_cast<int>(cy + height * 0.5f), top + 1, bgr.rows);
        boxes.emplace_back(left, top, right - left, bottom - top);
        scores.push_back(score);
        labels.push_back(bestLabel);
        byClass[static_cast<size_t>(bestLabel)].push_back(static_cast<int>(boxes.size() - 1));
    }

    for (size_t classId = 0; classId < byClass.size(); ++classId) {
        std::vector<cv::Rect> classBoxes;
        std::vector<float> classScores;
        for (const int index : byClass[classId]) {
            classBoxes.push_back(boxes[static_cast<size_t>(index)]);
            classScores.push_back(scores[static_cast<size_t>(index)]);
        }
        std::vector<int> kept;
        cv::dnn::NMSBoxes(classBoxes, classScores, 0.30f, 0.45f, kept);
        for (const int localIndex : kept) {
            const int original = byClass[classId][static_cast<size_t>(localIndex)];
            detections.push_back({boxes[static_cast<size_t>(original)],
                                  scores[static_cast<size_t>(original)],
                                  labels[static_cast<size_t>(original)]});
        }
    }
    return detections;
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
            const auto tracks = app.tracker.update(candidates, inputFrame);
            std::vector<Overlay> next;
            next.reserve(tracks.size());
            for (const auto& track : tracks) {
                const std::string name = track.classId >= 0 &&
                    track.classId < static_cast<int>(app.classNames.size())
                    ? app.classNames[static_cast<size_t>(track.classId)]
                    : "class " + std::to_string(track.classId);
                const auto color = app.colorMatcher.match(inputFrame, track.box);
                next.push_back({track.id, track.box, name, color.name, track.confidence});
            }
            {
                std::lock_guard lock(app.inferenceMutex);
                app.overlays = std::move(next);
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
    if (!app.session || app.inferenceRunning.load()) return;
    // An earlier inference failure can leave a completed but still-joinable thread.
    if (app.inferenceThread.joinable()) app.inferenceThread.join();
    app.inferenceFailed.store(false);
    app.inferenceRunning.store(true);
    app.inferenceThread = std::thread([&app] { inferenceLoop(app); });
}

void stopInferenceWorker(AppState& app) {
    app.inferenceRunning.store(false);
    app.inferenceCv.notify_all();
    if (app.inferenceThread.joinable()) app.inferenceThread.join();
}

void startCamera(AppState& app) {
    if (!app.camera.isOpened()) app.camera.open(0, cv::CAP_ANY);
    if (app.camera.isOpened()) {
        if (app.session) startInferenceWorker(app);
        app.status = app.session ? L"Camera running | PrismFormer inference active"
                                 : L"Camera running | load a PrismFormer model";
    } else {
        app.status = L"Camera unavailable | check permissions or camera connection";
    }
}

void stopCamera(AppState& app) {
    stopInferenceWorker(app);
    if (app.camera.isOpened()) app.camera.release();
    app.tracker.reset(); // Appearance memory is intentionally limited to one camera session.
    app.status = L"Camera stopped";
}

void paint(HWND window, AppState& app) {
    PAINTSTRUCT ps{};
    HDC dc = BeginPaint(window, &ps);
    RECT client{};
    GetClientRect(window, &client);
    if (!app.display.empty()) {
        cv::Mat bgra;
        cv::cvtColor(app.display, bgra, cv::COLOR_BGR2BGRA);
        BITMAPINFO info{};
        info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth = bgra.cols;
        info.bmiHeader.biHeight = -bgra.rows;
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        info.bmiHeader.biCompression = BI_RGB;
        StretchDIBits(dc, 0, 0, client.right, client.bottom, 0, 0, bgra.cols, bgra.rows,
                      bgra.data, &info, DIB_RGB_COLORS, SRCCOPY);
    } else {
        FillRect(dc, &client, static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, RGB(220, 230, 245));
        DrawTextW(dc, app.status.c_str(), -1, &client, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    }
    EndPaint(window, &ps);
}

void updateFrame(HWND window, AppState& app) {
    if (!app.camera.isOpened()) return;
    if (!app.camera.read(app.frame) || app.frame.empty()) return;
    app.display = app.frame.clone();

    if (!app.session) {
        cv::putText(app.display, "Load a PrismFormer ONNX model from the File menu",
                    cv::Point(20, 36), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                    cv::Scalar(60, 190, 240), 2, cv::LINE_AA);
    } else if (app.inferenceFailed.load()) {
        cv::putText(app.display, "Inference stopped - verify the PrismFormer model contract",
                    cv::Point(20, 36), cv::FONT_HERSHEY_SIMPLEX, 0.55,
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
            const std::string label = "#" + std::to_string(item.id) + " " + item.label +
                " | " + item.color + " " + cv::format("%.2f", item.confidence);
            cv::putText(app.display, label, item.box.tl() + cv::Point(0, -6),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(70, 220, 150), 2, cv::LINE_AA);
        }
    }
    InvalidateRect(window, nullptr, FALSE);
}

void chooseModel(HWND window, AppState& app) {
    wchar_t filename[32768]{};
    OPENFILENAMEW dialog{};
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = window;
    dialog.lpstrFilter = L"ONNX model (*.onnx)\0*.onnx\0All files (*.*)\0*.*\0";
    dialog.lpstrFile = filename;
    dialog.nMaxFile = static_cast<DWORD>(std::size(filename));
    dialog.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    dialog.lpstrTitle = L"Select a PrismFormer ONNX model";
    if (GetOpenFileNameW(&dialog)) {
        stopInferenceWorker(app);
        if (loadModel(app, filename)) {
            if (app.camera.isOpened()) startInferenceWorker(app);
        }
    }
}

LRESULT CALLBACK windowProc(HWND window, UINT message, WPARAM wParam, LPARAM lParam) {
    if (message == WM_NCCREATE) {
        auto* create = reinterpret_cast<CREATESTRUCTW*>(lParam);
        SetWindowLongPtrW(window, GWLP_USERDATA,
                          reinterpret_cast<LONG_PTR>(create->lpCreateParams));
    }
    auto* app = reinterpret_cast<AppState*>(GetWindowLongPtrW(window, GWLP_USERDATA));
    switch (message) {
    case WM_CREATE: {
        HMENU menu = CreateMenu();
        HMENU file = CreatePopupMenu();
        AppendMenuW(file, MF_STRING, kMenuLoadModel, L"Load PrismFormer model...");
        AppendMenuW(file, MF_SEPARATOR, 0, nullptr);
        AppendMenuW(file, MF_STRING, kMenuStartCamera, L"Start camera");
        AppendMenuW(file, MF_STRING, kMenuStopCamera, L"Stop camera");
        AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(file), L"File");
        SetMenu(window, menu);
        SetTimer(window, kTimerId, kTimerMs, nullptr);
        return 0;
    }
    case WM_COMMAND:
        if (!app) return 0;
        switch (LOWORD(wParam)) {
        case kMenuLoadModel: chooseModel(window, *app); break;
        case kMenuStartCamera: startCamera(*app); break;
        case kMenuStopCamera: stopCamera(*app); app->display.release(); InvalidateRect(window, nullptr, TRUE); break;
        default: break;
        }
        return 0;
    case WM_TIMER:
        if (app && wParam == kTimerId) updateFrame(window, *app);
        return 0;
    case WM_PAINT:
        if (app) paint(window, *app);
        else { PAINTSTRUCT ps{}; BeginPaint(window, &ps); EndPaint(window, &ps); }
        return 0;
    case WM_DESTROY:
        if (app) {
            KillTimer(window, kTimerId);
            stopCamera(*app);
        }
        PostQuitMessage(0);
        return 0;
    default:
        return DefWindowProcW(window, message, wParam, lParam);
    }
}
} // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int showCommand) {
    g_app = std::make_unique<AppState>();
    const auto bundledModel = executableDirectory() / L"models" / L"prismformer.onnx";
    if (std::filesystem::exists(bundledModel)) loadModel(*g_app, bundledModel);

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = windowProc;
    wc.hInstance = instance;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
    wc.lpszClassName = L"PrismVisionWindow";
    if (!RegisterClassExW(&wc)) return 1;

    HWND window = CreateWindowExW(0, wc.lpszClassName, L"Prism Vision",
        WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 1120, 760,
        nullptr, nullptr, instance, g_app.get());
    if (!window) return 1;
    ShowWindow(window, showCommand);
    UpdateWindow(window);

    MSG message{};
    while (GetMessageW(&message, nullptr, 0, 0) > 0) {
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
    g_app.reset();
    return static_cast<int>(message.wParam);
}

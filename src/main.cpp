#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "ChineseText.h"
#include "GazeTracker.h"
#include "PasswordGate.h"
#include "VoiceGuide.h"

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

constexpr int kGridN = 3;
constexpr int kBarHeight = 88;
constexpr int kDwellFrames = 25;

struct GridUI {
    cv::Rect cells[kGridN][kGridN];
    cv::Rect area;
    int dwellFrames = kDwellFrames;
    int progress[kGridN][kGridN] = {};
};

struct CameraChoice {
    int index = -1;
    int backend = -1;
};

// ---------------------------------------------------------------------------
// 小工具
// ---------------------------------------------------------------------------

void resetGridProgress(GridUI& grid)
{
    for (int r = 0; r < kGridN; ++r)
        for (int c = 0; c < kGridN; ++c)
            grid.progress[r][c] = 0;
}

void layoutGrid(GridUI& grid, const cv::Rect& area)
{
    grid.area = area;
    const int w = area.width / kGridN;
    const int h = area.height / kGridN;
    for (int r = 0; r < kGridN; ++r)
        for (int c = 0; c < kGridN; ++c)
            grid.cells[r][c] = cv::Rect(area.x + c * w, area.y + r * h, w, h);
}

// 控制量 -> 九宫格。返回 false 表示还在中央待机区。
bool gazeToCell(const cv::Point2f& gaze, int& r, int& c,
                float dead = 0.35f, float idle = 0.15f)
{
    if (std::fabs(gaze.x) < idle && std::fabs(gaze.y) < idle)
        return false;
    c = gaze.x < -dead ? 0 : (gaze.x > dead ? 2 : 1);
    r = gaze.y < -dead ? 0 : (gaze.y > dead ? 2 : 1);
    return true;
}

const wchar_t* ctrlNameZh(ControlMode m)
{
    switch (m) {
    case ControlMode::EyeOnly:
        return L"纯眼";
    case ControlMode::HeadOnly:
        return L"纯头";
    case ControlMode::Fused:
    default:
        return L"融合";
    }
}

ControlMode nextCtrl(ControlMode m)
{
    return static_cast<ControlMode>((static_cast<int>(m) + 1) % 3);
}

// ---------------------------------------------------------------------------
// 九宫格绘制
// ---------------------------------------------------------------------------

int drawGrid(cv::Mat& canvas, GridUI& grid, int curR, int curC, bool aiming)
{
    int picked = 0;
    for (int r = 0; r < kGridN; ++r) {
        for (int c = 0; c < kGridN; ++c) {
            const bool hot = aiming && r == curR && c == curC;
            if (hot) {
                ++grid.progress[r][c];
                if (grid.progress[r][c] >= grid.dwellFrames) {
                    picked = r * kGridN + c + 1;
                    resetGridProgress(grid);
                }
            } else {
                grid.progress[r][c] = 0;
            }

            const cv::Rect cr = grid.cells[r][c];
            const cv::Rect clipped =
                cr & cv::Rect(0, 0, canvas.cols, canvas.rows);
            if (clipped.width <= 0 || clipped.height <= 0)
                continue;

            cv::Mat roi = canvas(clipped);
            const cv::Scalar base = hot ? cv::Scalar(0, 150, 0)
                                        : cv::Scalar(50, 50, 50);
            const double alpha = hot ? 0.55 : 0.40;
            cv::Mat layer(roi.size(), CV_8UC3, base);
            cv::addWeighted(layer, alpha, roi, 1.0 - alpha, 0.0, roi);

            cv::rectangle(canvas, cr,
                          hot ? cv::Scalar(0, 220, 0) : cv::Scalar(90, 90, 90),
                          2);

            if (hot) {
                const float p = static_cast<float>(grid.progress[r][c]) /
                                static_cast<float>(grid.dwellFrames);
                const int barW =
                    static_cast<int>((cr.width - 4) * p);
                if (barW > 0) {
                    cv::rectangle(canvas,
                                  cv::Rect(cr.x + 2, cr.y + 2, barW, 6),
                                  cv::Scalar(0, 255, 255), cv::FILLED);
                }
            }

            const std::wstring label = std::to_wstring(r * kGridN + c + 1);
            const int digitFont = std::max(20, std::min(64, cr.height / 3));
            const cv::Size ts = zh::measure(label, digitFont, 700);
            const cv::Point org(cr.x + (cr.width - ts.width) / 2,
                                cr.y + (cr.height - ts.height) / 2);
            zh::draw(canvas, label, org, digitFont,
                     hot ? cv::Scalar(0, 255, 0)
                         : cv::Scalar(230, 230, 230),
                     700, true);
        }
    }
    return picked;
}

void drawOverlay(cv::Mat& frame, const TrackResult& tr)
{
    if (!tr.faceFound) {
        zh::draw(frame, L"未检测到人脸，请面向摄像头", cv::Point(20, 28), 24,
                 cv::Scalar(0, 0, 255), 400, true);
        return;
    }

    cv::rectangle(frame, tr.faceBox, cv::Scalar(0, 255, 255), 2);
    int pupils = 0;
    for (const auto& e : tr.eyes) {
        cv::rectangle(frame, e.box, cv::Scalar(255, 0, 0), 1);
        if (e.hasPupil) {
            cv::circle(frame,
                       cv::Point(cvRound(e.pupil.x), cvRound(e.pupil.y)),
                       3, cv::Scalar(0, 0, 255), cv::FILLED);
            ++pupils;
        }
    }
    std::wstring info = L"眼睛：";
    info += std::to_wstring(static_cast<int>(tr.eyes.size()));
    info += L"  瞳孔：";
    info += std::to_wstring(pupils);
    zh::draw(frame, info, cv::Point(20, 62), 20, cv::Scalar(0, 255, 255), 400,
             true);

    const cv::Point fc(tr.faceBox.x + tr.faceBox.width / 2,
                       tr.faceBox.y + tr.faceBox.height / 2);
    auto arrow = [&](const cv::Point2f& g, const cv::Scalar& color,
                     int thick) {
        const cv::Point tip(
            fc.x + static_cast<int>(g.x * 0.45f * tr.faceBox.width),
            fc.y + static_cast<int>(g.y * 0.45f * tr.faceBox.height));
        cv::line(frame, fc, tip, color, thick, cv::LINE_AA);
        cv::circle(frame, tip, 4, color, cv::FILLED);
    };
    arrow(tr.gazeEye, cv::Scalar(0, 255, 0), 2);    // 绿：眼睛
    arrow(tr.gazeHead, cv::Scalar(0, 165, 255), 2);  // 橙：头部
    arrow(tr.gaze, cv::Scalar(255, 0, 255), 1);      // 品红：融合

    const cv::Point center(frame.cols / 2, frame.rows / 2);
    const cv::Point tip(
        center.x + static_cast<int>(tr.gaze.x * 80.f),
        center.y + static_cast<int>(tr.gaze.y * 80.f));
    cv::line(frame, center, tip, cv::Scalar(0, 255, 0), 2);
    cv::circle(frame, tip, 6, cv::Scalar(0, 255, 0), 2);
}

void drawCalibration(cv::Mat& canvas, const GridUI& grid,
                     const GazeTracker& tracker)
{
    int r = 1;
    int c = 1;
    tracker.calibTargetCell(r, c);
    if (r < 0 || r >= kGridN || c < 0 || c >= kGridN)
        return;

    const cv::Rect cr = grid.cells[r][c];
    const cv::Point center(cr.x + cr.width / 2, cr.y + cr.height / 2);

    cv::rectangle(canvas, cr, cv::Scalar(0, 220, 220), 3);
    const int radius = 16 + (tracker.calibPreparing() ? 4 : 0);
    cv::circle(canvas, center, radius, cv::Scalar(0, 255, 255),
               cv::FILLED, cv::LINE_AA);
    cv::circle(canvas, center, radius + 12, cv::Scalar(0, 200, 200), 2,
               cv::LINE_AA);

    const float p = tracker.calibProgress();
    if (p > 0.001f) {
        cv::ellipse(canvas, center, cv::Size(radius + 24, radius + 24),
                    0.0, -90.0, -90.0 + 360.0 * p, cv::Scalar(0, 255, 0), 5,
                    cv::LINE_AA);
    }

    std::wstring msg = L"标定 ";
    msg += tracker.calibHeadPhase() ? L"头动 " : L"眼动 ";
    msg += std::to_wstring(tracker.calibStep() + 1);
    msg += L"/";
    msg += std::to_wstring(tracker.calibTotal());

    if (tracker.calibPreparing())
        msg += L"  准备，请注视圆点";
    else if (tracker.calibHeadPhase())
        msg += L"  请转头看向圆点";
    else if (tracker.calibSettling())
        msg += L"  保持不动，注视圆点";
    else
        msg += L"  请注视圆点，保持头部不动";

    const int ty = std::max(6, grid.area.y - 30);
    zh::drawFit(canvas, msg,
                cv::Point(std::max(10, grid.area.x), ty),
                std::max(100, canvas.cols - 20), 22,
                cv::Scalar(0, 255, 255), 700, true);
}

void drawStatusBar(cv::Mat& canvas, const TrackResult& tr,
                   const GazeTracker& tracker, const PasswordGate& gate,
                   bool passwordMode, int calibToast, int pupils, double fps)
{
    const int barH = std::min(kBarHeight, canvas.rows);
    const cv::Rect bar(0, canvas.rows - barH, canvas.cols, barH);
    cv::rectangle(canvas, bar, cv::Scalar(24, 24, 24), cv::FILLED);
    cv::line(canvas, cv::Point(0, bar.y), cv::Point(canvas.cols, bar.y),
             cv::Scalar(80, 80, 80), 1);

    auto calibName = [&tracker]() -> std::wstring {
        if (tracker.isCalibrating())
            return L"进行中";
        if (tracker.eyeCalibrated() && tracker.headCalibrated())
            return L"眼+头";
        if (tracker.eyeCalibrated())
            return L"眼动";
        if (tracker.headCalibrated())
            return L"头动";
        return L"自动";
    };

    std::wostringstream os1;
    os1 << L"模式：" << (passwordMode ? L"密码输入" : L"视线演示")
        << L"  控制：" << ctrlNameZh(tracker.controlMode())
        << L"  标定：" << calibName()
        << L"  眼睛/瞳孔：" << static_cast<int>(tr.eyes.size()) << L"/"
        << pupils << L"  帧率：" << std::fixed << std::setprecision(1) << fps;
    const std::wstring line1 = os1.str();

    std::wostringstream os2;
    os2 << L"眼动：(" << std::showpos << std::fixed << std::setprecision(2)
        << tr.gazeEye.x << L"," << tr.gazeEye.y
        << L")  头动：(" << tr.gazeHead.x << L"," << tr.gazeHead.y
        << L")  融合：(" << tr.gaze.x << L"," << tr.gaze.y << L")";
    const std::wstring line2 = os2.str();

    std::wstring line3;
    cv::Scalar color3(210, 210, 210);
    if (calibToast > 0) {
        line3 = L"标定完成：";
        if (tracker.calibEyeOk() && tracker.calibHeadOk())
            line3 += L"眼动+头动成功";
        else if (tracker.calibEyeOk())
            line3 += L"眼动成功，头动失败";
        else if (tracker.calibHeadOk())
            line3 += L"头动成功，眼动失败";
        else
            line3 += L"失败，请按K键重试";
        color3 = cv::Scalar(0, 255, 255);
    } else if (tracker.isCalibrating()) {
        line3 = L"标定中... ESC取消 V语音";
        color3 = cv::Scalar(0, 220, 220);
    } else if (passwordMode) {
        const size_t filled = std::min(
            gate.entered().size(), static_cast<size_t>(PasswordGate::kLen));
        std::wstring mask(filled, L'*');
        mask.append(static_cast<size_t>(PasswordGate::kLen) - filled, L'_');
        line3 = L"密码：";
        line3 += mask;
        if (gate.state() == PasswordGate::kGranted) {
            line3 += L"  [验证通过]";
            color3 = cv::Scalar(0, 255, 0);
        } else if (gate.state() == PasswordGate::kDenied) {
            line3 += L"  [密码错误，按R重置]";
            color3 = cv::Scalar(0, 0, 255);
        } else {
            line3 += L"  | R重置 K标定 M模式 H控制 V语音";
        }
    } else {
        line3 =
            L"凝视约1秒选择 | K标定 M密码 H控制 C归零 X清除 V语音";
    }

    // 三行统一字号；小画面自动缩小，避免中文被裁掉。
    int statusFont = 20;
    const int maxW = std::max(100, canvas.cols - 28);
    while (statusFont > 11 &&
           (zh::measure(line1, statusFont).width > maxW ||
            zh::measure(line2, statusFont).width > maxW ||
            zh::measure(line3, statusFont).width > maxW)) {
        --statusFont;
    }

    const int lineGap = statusFont + 8;
    const int y0 = bar.y + 6;
    const int y1 = y0 + lineGap;
    const int y2 = y1 + lineGap;

    zh::draw(canvas, line1, cv::Point(14, y0), statusFont,
             cv::Scalar(230, 230, 230), 400, false);
    zh::draw(canvas, line2, cv::Point(14, y1), statusFont,
             cv::Scalar(190, 190, 190), 400, false);
    zh::draw(canvas, line3, cv::Point(14, y2), statusFont, color3, 400, false);
}

// ---------------------------------------------------------------------------
// 路径与摄像头
// ---------------------------------------------------------------------------

std::string toUtf8(const std::wstring& w)
{
#ifdef _WIN32
    if (w.empty())
        return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(),
                                      static_cast<int>(w.size()), nullptr, 0,
                                      nullptr, nullptr);
    if (n <= 0)
        return {};
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()),
                        s.data(), n, nullptr, nullptr);
    return s;
#else
    return std::string(w.begin(), w.end());
#endif
}

std::wstring widen(const std::string& s)
{
#ifdef _WIN32
    if (s.empty())
        return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(),
                                      static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0)
        return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()),
                        w.data(), n);
    return w;
#else
    return std::wstring(s.begin(), s.end());
#endif
}

std::string exeDir()
{
#ifdef _WIN32
    std::vector<wchar_t> buf(32768);
    const DWORD n =
        GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0)
        return ".";
    std::wstring w(buf.data(), n);
    const size_t pos = w.find_last_of(L"\\/");
    if (pos != std::wstring::npos)
        w.resize(pos);
    return toUtf8(w);
#else
    return ".";
#endif
}

std::string joinPath(const std::string& dir, const std::string& name)
{
    if (dir.empty())
        return name;
    const char last = dir.back();
    if (last == '/' || last == '\\')
        return dir + name;
    return dir + "/" + name;
}

std::string envValue(const char* name)
{
#ifdef _WIN32
    char buf[1024] = {};
    const DWORD n = GetEnvironmentVariableA(name, buf,
                                            static_cast<DWORD>(sizeof(buf)));
    if (n > 0 && n < sizeof(buf))
        return std::string(buf, n);
    return {};
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
#endif
}

bool fileExists(const std::string& path)
{
    std::error_code ec;
    return std::filesystem::exists(std::filesystem::path(path), ec) && !ec;
}

bool hasCascadeFiles(const std::string& dir)
{
    return fileExists(joinPath(dir, "haarcascade_frontalface_alt2.xml")) &&
           (fileExists(joinPath(dir, "haarcascade_eye_tree_eyeglasses.xml")) ||
            fileExists(joinPath(dir, "haarcascade_eye.xml")));
}

std::string findCascadeDir(const std::string& overrideDir)
{
    if (!overrideDir.empty()) {
        if (hasCascadeFiles(overrideDir))
            return overrideDir;
        std::cout << "[ERROR] --cascades directory does not contain the "
                     "expected Haar xml files: "
                  << overrideDir << "\n";
        return {};
    }

    std::vector<std::string> candidates;
    const std::string exe = exeDir();
    candidates.push_back(joinPath(exe, "data/haarcascades"));
    candidates.push_back(joinPath(exe, "haarcascades"));
    candidates.push_back("data/haarcascades");
    candidates.push_back("../data/haarcascades");
    candidates.push_back("../../data/haarcascades");
    const std::string opencvEnv = envValue("OPENCV_DIR");
    if (!opencvEnv.empty())
        candidates.push_back(joinPath(opencvEnv, "etc/haarcascades"));

    for (const auto& c : candidates) {
        if (hasCascadeFiles(c))
            return c;
    }

    std::cout << "[ERROR] Haar model directory not found. Tried:\n";
    for (const auto& c : candidates)
        std::cout << "  " << c << "\n";
    return {};
}

bool ensureParentDir(const std::string& path)
{
    std::error_code ec;
    const std::filesystem::path p(path);
    if (p.has_parent_path())
        std::filesystem::create_directories(p.parent_path(), ec);
    return !ec;
}

const char* backendName(int b)
{
    switch (b) {
    case cv::CAP_MSMF:
        return "MSMF";
    case cv::CAP_DSHOW:
        return "DSHOW";
    case cv::CAP_ANY:
        return "ANY";
    default:
        return "UNKNOWN";
    }
}

std::vector<int> candidateBackends(int requestedBackend)
{
    if (requestedBackend >= 0)
        return std::vector<int>{requestedBackend};
    std::vector<int> out;
#ifdef _WIN32
    out.push_back(cv::CAP_MSMF);
    out.push_back(cv::CAP_DSHOW);
#endif
    out.push_back(cv::CAP_ANY);
    return out;
}

bool openCamera(cv::VideoCapture& cap, int index, int backend, int& usedBackend)
{
    cap.release();
    usedBackend = -1;
    bool ok = false;

    // MSMF 默认会尝试 D3D11 硬件加速；在某些集成摄像头/显卡组合上，
    // 这会导致“Failed to activate media source”而完全打不开摄像头。
    // 这里显式要求软件处理，避免这个间歇性故障。
    const std::vector<int> params = {
        cv::CAP_PROP_HW_ACCELERATION, cv::VIDEO_ACCELERATION_NONE};

    if (backend == cv::CAP_MSMF || backend == cv::CAP_ANY) {
        ok = cap.open(index, backend, params);
        if (!ok) {
            // 某些驱动/后端不接受该参数，退回默认打开方式。
            cap.release();
            ok = cap.open(index, backend);
        }
    } else {
        ok = cap.open(index, backend);
    }

    if (ok && cap.isOpened())
        usedBackend = backend;
    return usedBackend >= 0;
}

CameraChoice autoPickCamera(int requestedBackend, int width, int height)
{
    CameraChoice fallback;
    const std::vector<int> backends = candidateBackends(requestedBackend);

    for (int idx = 0; idx < 4; ++idx) {
        for (int backend : backends) {
            cv::VideoCapture cap;
            int used = -1;
            if (!openCamera(cap, idx, backend, used)) {
                std::cout << "[CAM] index=" << idx
                          << " backend=" << backendName(backend)
                          << " open failed\n";
                continue;
            }

            cap.set(cv::CAP_PROP_FRAME_WIDTH, width);
            cap.set(cv::CAP_PROP_FRAME_HEIGHT, height);

            cv::Mat frame;
            double mean = 0.0;
            for (int k = 0; k < 10; ++k) {
                cv::Mat tmp;
                cap >> tmp;
                if (!tmp.empty()) {
                    frame = tmp;
                    const cv::Scalar m = cv::mean(tmp);
                    mean = (m[0] + m[1] + m[2]) / 3.0;
                }
            }

            std::cout << "[CAM] index=" << idx
                      << " backend=" << backendName(used) << " open=1";
            if (!frame.empty()) {
                std::cout << " " << frame.cols << "x" << frame.rows
                          << " mean=" << mean;
            }
            std::cout << (mean > 30.0 ? " <- use" : " (dark)") << "\n";

            cap.release();
            if (mean > 30.0)
                return CameraChoice{idx, used};
            if (fallback.index < 0)
                fallback = CameraChoice{idx, used};
            // 这个索引已经能打开，只是画面偏暗；不要再用别的后端
            // 反复打开同一台摄像头，避免 Frame Server 状态来回切换。
            break;
        }
    }
    return fallback;
}

bool openBestCamera(cv::VideoCapture& cap, int camIndex, bool camSpecified,
                    int requestedBackend, int width, int height,
                    int& usedIndex, int& usedBackend)
{
    usedIndex = -1;
    usedBackend = -1;

    // 摄像头刚被别的程序释放、或 Frame Server 还处在恢复中时，
    // 第一次激活可能失败；短暂重试一次通常能成功。
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (camSpecified) {
            const std::vector<int> backends =
                candidateBackends(requestedBackend);
            for (int backend : backends) {
                if (openCamera(cap, camIndex, backend, usedBackend)) {
                    usedIndex = camIndex;
                    cap.set(cv::CAP_PROP_FRAME_WIDTH, width);
                    cap.set(cv::CAP_PROP_FRAME_HEIGHT, height);
                    return true;
                }
                std::cout << "[CAM] index=" << camIndex
                          << " backend=" << backendName(backend)
                          << " open failed\n";
            }
        } else {
            const CameraChoice choice =
                autoPickCamera(requestedBackend, width, height);
            if (choice.index >= 0 &&
                openCamera(cap, choice.index, choice.backend, usedBackend)) {
                usedIndex = choice.index;
                cap.set(cv::CAP_PROP_FRAME_WIDTH, width);
                cap.set(cv::CAP_PROP_FRAME_HEIGHT, height);
                return true;
            }
        }

        if (attempt == 0) {
            std::cout << "[CAM] retrying camera open...\n";
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
        }
    }
    return false;
}

int runCameraTest(int camIndex, bool camSpecified, int requestedBackend,
                  int width, int height, const std::string& snapshotPath)
{
    cv::VideoCapture cap;
    int usedIndex = -1;
    int usedBackend = -1;
    if (!openBestCamera(cap, camIndex, camSpecified, requestedBackend, width,
                        height, usedIndex, usedBackend)) {
        std::cout << "[CAM] camera test FAILED: no usable camera\n";
        std::cout << "[CAM] hints: close apps using the camera; check "
                     "Settings > Privacy & security > Camera; try "
                     "--backend dshow or --backend msmf; run from Visual "
                     "Studio or Explorer (not a low-integrity automation "
                     "shell).\n";
        return 1;
    }

    std::cout << "[CAM] camera test open ok index=" << usedIndex
              << " backend=" << backendName(usedBackend) << "\n";

    cv::Mat last;
    int got = 0;
    for (int i = 0; i < 30; ++i) {
        cv::Mat f;
        cap >> f;
        if (f.empty())
            continue;
        last = f;
        ++got;
    }

    if (got == 0 || last.empty()) {
        cap.release();
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        std::cout << "[CAM] camera test FAILED: opened but no frames\n";
        return 1;
    }

    const cv::Scalar m = cv::mean(last);
    const double avg = (m[0] + m[1] + m[2]) / 3.0;
    std::cout << "[CAM] frames=" << got << " size=" << last.cols << "x"
              << last.rows << " mean=" << avg << "\n";
    if (avg < 5.0) {
        std::cout << "[CAM] WARN: frame is very dark; check lens cover, "
                     "privacy shutter or lighting\n";
    }

    if (!snapshotPath.empty()) {
        ensureParentDir(snapshotPath);
        bool saved = false;
        try {
            saved = cv::imwrite(snapshotPath, last);
        } catch (const cv::Exception&) {
            saved = false;
        }
        if (saved)
            std::cout << "[CAM] snapshot saved: " << snapshotPath << "\n";
        else
            std::cout << "[CAM] WARN: cannot write snapshot: " << snapshotPath
                      << "\n";
    }

    // 给 MSMF / Frame Server 一点时间完成异步释放，避免下一次启动
    // 立刻打开摄像头时遇到“设备仍被占用”的假故障。
    cap.release();
    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    std::cout << "[CAM] camera test PASS\n";
    return 0;
}

// ---------------------------------------------------------------------------
// 语音与帮助
// ---------------------------------------------------------------------------

void speakCalibStep(VoiceGuide& voice, const GazeTracker& tracker)
{
    static const wchar_t* eyeZh[5] = {
        L"眼动标定，第一点。请保持头部不动，注视屏幕中央的圆点。",
        L"眼动标定，第二点。请只转动眼睛，注视左边的圆点。",
        L"眼动标定，第三点。请只转动眼睛，注视右边的圆点。",
        L"眼动标定，第四点。请只转动眼睛，注视上边的圆点。",
        L"眼动标定，第五点。请只转动眼睛，注视下边的圆点。",
    };
    static const wchar_t* eyeEn[5] = {
        L"Eye calibration, point one. Keep your head still and look at the center dot.",
        L"Eye calibration, point two. Look left with your eyes only.",
        L"Eye calibration, point three. Look right with your eyes only.",
        L"Eye calibration, point four. Look up with your eyes only.",
        L"Eye calibration, point five. Look down with your eyes only.",
    };
    static const wchar_t* headZh[5] = {
        L"头动标定，第一点。请把头转向屏幕中央的圆点。",
        L"头动标定，第二点。请把头转向左边的圆点。",
        L"头动标定，第三点。请把头转向右边的圆点。",
        L"头动标定，第四点。请把头转向屏幕上方。",
        L"头动标定，第五点。请把头转向屏幕下方。",
    };
    static const wchar_t* headEn[5] = {
        L"Head calibration, point one. Turn your head toward the center dot.",
        L"Head calibration, point two. Turn your head toward the left dot.",
        L"Head calibration, point three. Turn your head toward the right dot.",
        L"Head calibration, point four. Turn your head toward the top dot.",
        L"Head calibration, point five. Turn your head toward the bottom dot.",
    };

    const int step = tracker.calibStep();
    if (step < 0 || step >= 5)
        return;

    if (!tracker.calibHeadPhase())
        voice.say(eyeZh[step], eyeEn[step]);
    else
        voice.say(headZh[step], headEn[step]);
}

void printHelp(const char* exe)
{
    std::cout
        << "EyeGazePassword (26308022ckzAI)\n"
        << "用法: " << exe << " [选项]\n"
        << "  --camera <n>        摄像头索引，默认自动尝试 0~3\n"
        << "  --backend <name>    auto / msmf / dshow / any，默认 auto\n"
        << "  --video <path>      从视频或图片读取（优先于摄像头）\n"
        << "  --cascades <dir>    Haar xml 目录，默认 exe 同级 data/haarcascades\n"
        << "  --width <n>         摄像头宽度，默认 1280\n"
        << "  --height <n>        摄像头高度，默认 720\n"
        << "  --frames <n>        处理 n 帧后退出\n"
        << "  --loop              视频循环播放\n"
        << "  --calibrate         启动后立即开始标定\n"
        << "  --no-voice          关闭语音\n"
        << "  --no-display        不创建窗口（自动化测试）\n"
        << "  --snapshot <path>   保存标注画面；未给 --frames 时默认 1 帧\n"
        << "  --camera-test       摄像头自检（不加载 Haar、不开窗口）\n"
        << "  --self-test         无摄像头自检\n"
        << "  --help              显示本帮助\n"
        << "\n热键: K 标定  M 密码/演示  H 控制模式  C 重取零位  X 清除标定\n"
        << "      P 头部转角  V 语音  R 清空密码  B 退格  ESC/Q 退出\n";
}

// ---------------------------------------------------------------------------
// 自检
// ---------------------------------------------------------------------------

int runSelfTest(GazeTracker& tracker)
{
    int failures = 0;
    auto check = [&failures](bool ok, const char* name) {
        std::cout << "[SELFTEST] " << (ok ? "PASS " : "FAIL ") << name << "\n";
        if (!ok)
            ++failures;
    };

    const cv::Mat black(480, 640, CV_8UC3, cv::Scalar(0, 0, 0));
    const TrackResult tr = tracker.process(black);
    check(!tr.faceFound, "black frame: no face");
    check(std::fabs(tr.gaze.x) < 1e-6f && std::fabs(tr.gaze.y) < 1e-6f,
          "black frame: gaze is zero");

    PasswordGate gate;
    gate.inputDigit('1');
    gate.inputDigit('2');
    gate.inputDigit('3');
    gate.inputDigit('4');
    check(gate.state() == PasswordGate::kGranted && gate.entered() == "1234",
          "password 1234 granted");

    gate.clear();
    gate.inputDigit('1');
    gate.inputDigit('2');
    gate.inputDigit('3');
    gate.inputDigit('5');
    check(gate.state() == PasswordGate::kDenied, "wrong password denied");

    gate.clear();
    gate.inputDigit('1');
    gate.inputDigit('2');
    gate.backspace();
    check(gate.entered() == "1", "password backspace");

    gate.clear();
    gate.inputDigit('x');
    check(gate.entered().empty(), "reject non-digit input");

    int r = -1;
    int c = -1;
    check(!gazeToCell(cv::Point2f(0.f, 0.f), r, c),
          "idle center maps to no cell");
    check(gazeToCell(cv::Point2f(-0.9f, -0.9f), r, c) && r == 0 && c == 0,
          "top-left cell");
    check(gazeToCell(cv::Point2f(0.9f, 0.9f), r, c) && r == 2 && c == 2,
          "bottom-right cell");
    check(gazeToCell(cv::Point2f(0.5f, 0.f), r, c) && r == 1 && c == 2,
          "right-middle cell");
    check(gazeToCell(cv::Point2f(0.f, -0.5f), r, c) && r == 0 && c == 1,
          "top-middle cell");

    check(nextCtrl(ControlMode::Fused) == ControlMode::EyeOnly,
          "control cycle fused->eye");
    check(nextCtrl(ControlMode::EyeOnly) == ControlMode::HeadOnly,
          "control cycle eye->head");
    check(nextCtrl(ControlMode::HeadOnly) == ControlMode::Fused,
          "control cycle head->fused");
    check(std::wstring(ctrlNameZh(ControlMode::Fused)) == L"融合",
          "control label fused");
    check(std::wstring(ctrlNameZh(ControlMode::EyeOnly)) == L"纯眼",
          "control label eye");
    check(std::wstring(ctrlNameZh(ControlMode::HeadOnly)) == L"纯头",
          "control label head");

    cv::Mat textTest(40, 160, CV_8UC3, cv::Scalar(0, 0, 0));
    zh::draw(textTest, L"中文测试", cv::Point(2, 2), 24,
             cv::Scalar(255, 255, 255), 400, false);
    cv::Mat textGray;
    cv::cvtColor(textTest, textGray, cv::COLOR_BGR2GRAY);
    check(cv::countNonZero(textGray) > 0, "Chinese text rendering");

    if (failures == 0)
        std::cout << "[SELFTEST] ALL PASS\n";
    else
        std::cout << "[SELFTEST] FAILURES=" << failures << "\n";
    return failures == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Win32 菜单
// ---------------------------------------------------------------------------

#ifdef _WIN32
bool g_menuQuit = false;
int g_menuCmd = 0;
WNDPROC g_origWndProc = nullptr;

enum MenuId {
    IDM_EXIT = 1001,
    IDM_CLEAR_PIN = 1002,
    IDM_MODE = 1003,
    IDM_CTRL = 1004,
    IDM_CALIB = 1005,
    IDM_CLEAR_CALIB = 1006,
    IDM_VOICE = 1007,
    IDM_RECENTER = 1008,
    IDM_POSE = 1009,
    IDM_HELP = 1010,
    IDM_ABOUT = 1011,
};

LRESULT CALLBACK MenuWndProc(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
    if (msg == WM_COMMAND) {
        const int id = LOWORD(wParam);
        if (id == IDM_EXIT) {
            g_menuQuit = true;
            return 0;
        }
        if (id == IDM_HELP) {
            MessageBoxW(
                hWnd,
                L"K  开始标定\nM  密码/演示模式\nH  控制模式\nC  重取零位\n"
                L"X  清除标定\nP  头部转角\nV  语音\nR  清空密码\n"
                L"B  退格\nESC/Q  退出\n\n演示密码: 1234",
                L"按键说明", MB_OK | MB_ICONINFORMATION);
            return 0;
        }
        if (id == IDM_ABOUT) {
            MessageBoxW(hWnd,
                        L"眼控密码\n摄像头 + Haar + 九宫格凝视密码\n"
                        L"26308022ckzAI",
                        L"关于", MB_OK | MB_ICONINFORMATION);
            return 0;
        }
        g_menuCmd = id;
        return 0;
    }
    if (g_origWndProc)
        return CallWindowProcW(g_origWndProc, hWnd, msg, wParam, lParam);
    return DefWindowProcW(hWnd, msg, wParam, lParam);
}

bool installMenu(HWND hWnd)
{
    if (!hWnd)
        return false;

    HMENU hBar = CreateMenu();
    HMENU hFile = CreatePopupMenu();
    HMENU hControl = CreatePopupMenu();
    HMENU hVoice = CreatePopupMenu();
    HMENU hHelp = CreatePopupMenu();
    if (!hBar || !hFile || !hControl || !hVoice || !hHelp) {
        if (hFile)
            DestroyMenu(hFile);
        if (hControl)
            DestroyMenu(hControl);
        if (hVoice)
            DestroyMenu(hVoice);
        if (hHelp)
            DestroyMenu(hHelp);
        if (hBar)
            DestroyMenu(hBar);
        return false;
    }

    AppendMenuW(hFile, MF_STRING, IDM_EXIT, L"退出(&X)\tAlt+F4");
    AppendMenuW(hBar, MF_POPUP, reinterpret_cast<UINT_PTR>(hFile), L"文件(&F)");

    AppendMenuW(hControl, MF_STRING, IDM_CALIB, L"开始标定(&K)");
    AppendMenuW(hControl, MF_STRING, IDM_CLEAR_CALIB, L"清除标定(&X)");
    AppendMenuW(hControl, MF_STRING, IDM_RECENTER, L"重取零位(&C)");
    AppendMenuW(hControl, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(hControl, MF_STRING, IDM_MODE, L"密码/演示模式(&M)");
    AppendMenuW(hControl, MF_STRING, IDM_CTRL, L"切换控制模式(&H)");
    AppendMenuW(hControl, MF_STRING, IDM_POSE, L"头部转角项(&P)");
    AppendMenuW(hControl, MF_STRING, IDM_CLEAR_PIN, L"清空密码(&R)");
    AppendMenuW(hBar, MF_POPUP, reinterpret_cast<UINT_PTR>(hControl),
                L"控制(&C)");

    AppendMenuW(hVoice, MF_STRING, IDM_VOICE, L"开关语音(&V)");
    AppendMenuW(hBar, MF_POPUP, reinterpret_cast<UINT_PTR>(hVoice),
                L"语音(&V)");

    AppendMenuW(hHelp, MF_STRING, IDM_HELP, L"按键说明(&K)");
    AppendMenuW(hHelp, MF_STRING, IDM_ABOUT, L"关于(&A)");
    AppendMenuW(hBar, MF_POPUP, reinterpret_cast<UINT_PTR>(hHelp),
                L"帮助(&H)");

    if (!SetMenu(hWnd, hBar)) {
        DestroyMenu(hBar);
        return false;
    }

    g_origWndProc = reinterpret_cast<WNDPROC>(
        SetWindowLongPtrW(hWnd, GWLP_WNDPROC,
                          reinterpret_cast<LONG_PTR>(MenuWndProc)));
    DrawMenuBar(hWnd);
    return true;
}
#endif

}  // namespace

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char** argv)
{
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    std::cout << "============================================================\n"
              << " EyeGazePassword - 眼控九宫格密码 (26308022ckzAI)\n"
              << " OpenCV " << CV_VERSION << "  |  demo password = 1234\n"
              << "============================================================\n";

    int camIndex = 0;
    bool camSpecified = false;
    std::string videoPath;
    std::string cascadeOverride;
    std::string snapshotPath;
    int maxFrames = 0;
    int reqWidth = 1280;
    int reqHeight = 720;
    int requestedBackend = -1;
    bool autoCalib = false;
    bool loopVideo = false;
    bool noVoice = false;
    bool noDisplay = false;
    bool cameraTest = false;
    bool selfTest = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto needValue = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) {
                std::cout << "[WARN] missing value for " << opt << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (a == "--help" || a == "-h") {
            printHelp(argv[0]);
            return 0;
        } else if (a == "--camera") {
            if (const char* v = needValue("--camera")) {
                camIndex = std::atoi(v);
                camSpecified = true;
            }
        } else if (a == "--video") {
            if (const char* v = needValue("--video"))
                videoPath = v;
        } else if (a == "--cascades") {
            if (const char* v = needValue("--cascades"))
                cascadeOverride = v;
        } else if (a == "--width") {
            if (const char* v = needValue("--width")) {
                const int n = std::atoi(v);
                if (n >= 160)
                    reqWidth = n;
            }
        } else if (a == "--height") {
            if (const char* v = needValue("--height")) {
                const int n = std::atoi(v);
                if (n >= 120)
                    reqHeight = n;
            }
        } else if (a == "--frames") {
            if (const char* v = needValue("--frames"))
                maxFrames = std::atoi(v);
        } else if (a == "--backend") {
            if (const char* v = needValue("--backend")) {
                const std::string s = v;
                if (s == "auto") {
                    requestedBackend = -1;
                } else if (s == "msmf") {
                    requestedBackend = cv::CAP_MSMF;
                } else if (s == "dshow") {
                    requestedBackend = cv::CAP_DSHOW;
                } else if (s == "any") {
                    requestedBackend = cv::CAP_ANY;
                } else {
                    std::cout << "[WARN] unknown backend: " << s
                              << " (use auto/msmf/dshow/any)\n";
                }
            }
        } else if (a == "--snapshot") {
            if (const char* v = needValue("--snapshot"))
                snapshotPath = v;
        } else if (a == "--calibrate") {
            autoCalib = true;
        } else if (a == "--loop") {
            loopVideo = true;
        } else if (a == "--no-voice") {
            noVoice = true;
        } else if (a == "--no-display") {
            noDisplay = true;
        } else if (a == "--camera-test") {
            cameraTest = true;
        } else if (a == "--self-test") {
            selfTest = true;
        } else {
            std::cout << "[WARN] unknown option: " << a << "\n";
        }
    }

    if (!snapshotPath.empty() && maxFrames <= 0)
        maxFrames = 1;
    if (!videoPath.empty() && camSpecified)
        std::cout << "[WARN] both --video and --camera given; using --video\n";

    if (cameraTest) {
        const int rc = runCameraTest(camIndex, camSpecified, requestedBackend,
                                     reqWidth, reqHeight, snapshotPath);
        return rc;
    }

    const std::string cascadeDir = findCascadeDir(cascadeOverride);
    if (cascadeDir.empty()) {
        std::cout << "[ERROR] cannot find Haar cascades. Copy the xml files "
                     "to <exe>/data/haarcascades or pass --cascades <dir>.\n";
        return 1;
    }
    std::cout << "[INFO] cascades: " << cascadeDir << "\n";

    GazeTracker tracker;
    if (!tracker.load(cascadeDir)) {
        std::cout << "[ERROR] failed to load Haar cascades from: "
                  << cascadeDir << "\n";
        return 1;
    }
    std::cout << "[INFO] Haar cascades loaded\n";

    if (selfTest)
        return runSelfTest(tracker);

    std::cout << "[CTRL] " << toUtf8(ctrlNameZh(tracker.controlMode()))
              << "\n";

    // 标定文件默认放在 exe 同级 data/calibration.yml。
    const std::string exeDataDir = joinPath(exeDir(), "data");
    std::string calibPath = joinPath(exeDataDir, "calibration.yml");
    bool calibLoaded = false;

    const std::string calibCandidates[] = {
        calibPath,
        "data/calibration.yml",
        "../data/calibration.yml",
        "../../data/calibration.yml",
    };
    for (const auto& p : calibCandidates) {
        if (!fileExists(p))
            continue;
        if (tracker.loadCalibration(p)) {
            calibPath = p;
            calibLoaded = true;
            break;
        }
    }

    if (calibLoaded) {
        std::cout << "[CALIB] loaded " << calibPath
                  << "  eye=" << (tracker.eyeCalibrated() ? 1 : 0)
                  << " head=" << (tracker.headCalibrated() ? 1 : 0) << "\n";
    } else {
        std::cout << "[CALIB] no calibration file; running auto-range mode\n";
    }

    {
        std::error_code ec;
        const std::filesystem::path cp(calibPath);
        if (cp.has_parent_path())
            std::filesystem::create_directories(cp.parent_path(), ec);
        if (ec)
            std::cout << "[WARN] cannot create calibration directory: "
                      << cp.parent_path().string() << "\n";
    }

    // 打开视频或摄像头。
    cv::VideoCapture cap;
    if (!videoPath.empty()) {
        cap.open(videoPath);
        if (!cap.isOpened()) {
            std::cout << "[ERROR] cannot open video/image: " << videoPath
                      << "\n";
            return 1;
        }
        std::cout << "[INFO] video: " << videoPath << "\n";
    } else {
        int usedIndex = -1;
        int usedBackend = -1;
        if (!openBestCamera(cap, camIndex, camSpecified, requestedBackend,
                            reqWidth, reqHeight, usedIndex, usedBackend)) {
            std::cout << "[ERROR] cannot open camera.\n"
                      << "[ERROR] hints:\n"
                      << "  - run: 26308022ckzAI.exe --camera-test\n"
                      << "  - try: --camera 1  or  --backend dshow / --backend "
                         "msmf\n"
                      << "  - close WeChat/DingTalk/Teams/Doubao/OBS if they "
                         "hold the camera\n"
                      << "  - check Settings > Privacy & security > Camera\n"
                      << "  - run from Visual Studio or Explorer, not from a "
                         "low-integrity automation shell\n";
            return 1;
        }
        std::cout << "[INFO] camera index=" << usedIndex
                  << " backend=" << backendName(usedBackend) << "\n";
    }

    const std::string winMain = "EyeGazePassword";
    if (!noDisplay) {
        try {
            cv::namedWindow(winMain, cv::WINDOW_AUTOSIZE);
        } catch (const cv::Exception& e) {
            std::cout << "[ERROR] cannot create OpenCV window: " << e.what()
                      << "\n"
                      << "[INFO] use --no-display for headless mode\n";
            return 1;
        }
    }

    VoiceGuide voice;
    bool voiceInited = false;
    bool voiceOn = !noVoice;
    voice.setEnabled(voiceOn);

    GridUI grid;
    PasswordGate gate;
    bool passwordMode = false;
    int calibCooldown = 0;
    int calibToast = 0;
    int lastCalibStepKey = -1;
    int lastR = -1;
    int lastC = -1;
    int sameCell = 0;
    double fps = 0.0;
    int64_t prevTick = cv::getTickCount();
    bool menuInstalled = false;
    int menuAttempts = 0;
#ifdef _WIN32
    HWND mainWnd = nullptr;
    bool titleSet = false;
#endif

    if (autoCalib)
        tracker.startCalibration();

    auto toggleVoice = [&]() {
        voiceOn = voice.toggle();
        std::cout << "[VOICE] " << (voiceOn ? "ON" : "OFF") << "\n";
        if (voiceOn)
            voice.say(L"语音指导已开启。", L"Voice guide on.");
    };

    auto startCal = [&]() {
        if (tracker.isCalibrating())
            return;
        tracker.startCalibration();
        gate.clear();
        resetGridProgress(grid);
        calibToast = 0;
        lastCalibStepKey = -1;
        std::cout << "[CALIB] start 5 eye + 5 head points\n";
        voice.say(L"开始标定。请坐好，注视屏幕上的圆点。",
                  L"Calibration started. Look at the dot.");
    };

    auto clearCal = [&]() {
        if (tracker.isCalibrating())
            return;
        tracker.clearCalibration();
        std::error_code ec;
        std::filesystem::remove(calibPath, ec);
        calibToast = 0;
        std::cout << "[CALIB] cleared\n";
        voice.say(L"标定已清除。", L"Calibration cleared.");
    };

    auto recenter = [&]() {
        tracker.recenterCalibration();
        std::cout << "[CALIB] recentered\n";
        voice.say(L"已重新取零位。", L"Recentered.");
    };

    cv::Mat frame;
    int frameNo = 0;
    int faceFrames = 0;
    int eyeFrames = 0;
    int pupilFrames = 0;

    while (true) {
        if (maxFrames > 0 && frameNo >= maxFrames)
            break;

        cap >> frame;
        if (frame.empty()) {
            if (loopVideo && !videoPath.empty()) {
                cap.open(videoPath);
                if (!cap.isOpened())
                    break;
                continue;
            }
            break;
        }

        ++frameNo;
        if (frameNo == 1) {
            std::cout << "[INFO] frame " << frame.cols << "x" << frame.rows
                      << "\n";
        }
        cv::flip(frame, frame, 1);

        const TrackResult tr = tracker.process(frame);

        int pupils = 0;
        for (const auto& e : tr.eyes) {
            if (e.hasPupil)
                ++pupils;
        }
        if (tr.faceFound)
            ++faceFrames;
        if (!tr.eyes.empty())
            ++eyeFrames;
        if (pupils > 0)
            ++pupilFrames;

        if (!voiceInited && !noDisplay) {
            voiceInited = true;
            if (!voice.init())
                std::cout << "[WARN] voice guide unavailable; continuing\n";
            voice.setEnabled(voiceOn);
        }

        if (tracker.consumeCalibFinished()) {
            std::cout << "[CALIB] finished"
                      << "  eye=" << (tracker.calibEyeOk() ? "OK" : "FAILED")
                      << "  head=" << (tracker.calibHeadOk() ? "OK" : "FAILED")
                      << "\n";
            if (tracker.saveCalibration(calibPath))
                std::cout << "[CALIB] saved " << calibPath << "\n";
            else
                std::cout << "[CALIB] WARN cannot save " << calibPath << "\n";

            calibCooldown = 40;
            calibToast = 75;

            if (tracker.calibEyeOk() && tracker.calibHeadOk()) {
                voice.say(L"标定完成，眼动和头动都标定成功。",
                          L"Calibration finished. Eye and head calibrated.");
            } else if (tracker.calibEyeOk() || tracker.calibHeadOk()) {
                voice.say(L"标定部分完成。",
                          L"Calibration partially finished.");
            } else {
                voice.say(L"标定失败，请重新标定。",
                          L"Calibration failed. Please try again.");
            }
        }

        if (tracker.isCalibrating()) {
            const int key =
                (tracker.calibHeadPhase() ? 100 : 0) + tracker.calibStep();
            if (key != lastCalibStepKey) {
                lastCalibStepKey = key;
                std::cout << "[CALIB] "
                          << (tracker.calibHeadPhase() ? "HEAD " : "EYE ")
                          << (tracker.calibStep() + 1) << "/"
                          << tracker.calibTotal() << "\n";
                speakCalibStep(voice, tracker);
            }
        } else {
            lastCalibStepKey = -1;
        }

        drawOverlay(frame, tr);

        cv::Mat canvas = frame.clone();
        const int barH = std::min(kBarHeight, canvas.rows);
        const int availH = std::max(1, canvas.rows - barH);
        int gs = std::min(canvas.cols, availH) * 85 / 100;
        gs = std::max(gs, 60);
        gs = std::min(gs, canvas.cols);
        gs = std::min(gs, availH);
        if (gs < 30) {
            gs = std::max(1, std::min(canvas.cols, availH));
            if (gs < 1)
                gs = 1;
        }
        layoutGrid(grid,
                   cv::Rect((canvas.cols - gs) / 2, (availH - gs) / 2, gs, gs));

        if (calibCooldown > 0)
            --calibCooldown;

        int curR = -1;
        int curC = -1;
        const bool aiming =
            !tracker.isCalibrating() && calibCooldown <= 0 && tr.faceFound &&
            gazeToCell(tr.gaze, curR, curC);

        if (aiming && curR == lastR && curC == lastC) {
            ++sameCell;
        } else {
            sameCell = 0;
            lastR = curR;
            lastC = curC;
        }
        const bool stable = aiming && sameCell >= 3;

        const int picked = drawGrid(canvas, grid, curR, curC, stable);
        if (tracker.isCalibrating())
            drawCalibration(canvas, grid, tracker);

        if (picked > 0 && !tracker.isCalibrating() && calibCooldown <= 0) {
            if (passwordMode) {
                const size_t before = gate.entered().size();
                gate.inputDigit(static_cast<char>('0' + picked));
                if (gate.entered().size() != before) {
                    std::cout << "[KEY] " << picked
                              << "  password=" << gate.entered() << "\n";
                    if (gate.state() == PasswordGate::kGranted) {
                        voice.say(L"密码正确，门已打开。",
                                  L"Access granted.");
                    } else if (gate.state() == PasswordGate::kDenied) {
                        voice.say(L"密码错误，请按 R 清空重试。",
                                  L"Wrong password. Press R to reset.");
                    } else {
                        const std::wstring digit = std::to_wstring(picked);
                        voice.say(digit, digit);
                    }
                }
            } else {
                std::cout << "[GAZE] looking at " << picked << "\n";
            }
        }

        drawStatusBar(canvas, tr, tracker, gate, passwordMode, calibToast,
                      pupils, fps);
        if (calibToast > 0)
            --calibToast;

        if (!snapshotPath.empty() &&
            frameNo >= (maxFrames > 0 ? maxFrames : 1)) {
            ensureParentDir(snapshotPath);
            bool saved = false;
            try {
                saved = cv::imwrite(snapshotPath, canvas);
            } catch (const cv::Exception&) {
                saved = false;
            }
            if (saved)
                std::cout << "[INFO] snapshot saved: " << snapshotPath << "\n";
            else
                std::cout << "[WARN] cannot save snapshot: " << snapshotPath
                          << "\n";
            if (noDisplay)
                break;
        }

        if (!noDisplay) {
            cv::imshow(winMain, canvas);

#ifdef _WIN32
            if (!mainWnd)
                mainWnd = FindWindowW(nullptr, widen(winMain).c_str());
            if (mainWnd && !titleSet) {
                if (SetWindowTextW(mainWnd,
                                   L"眼控密码 - 26308022ckzAI")) {
                    titleSet = true;
                    std::cout << "[INFO] window title set to Chinese\n";
                }
            }
            if (!menuInstalled && menuAttempts < 30 && mainWnd) {
                menuInstalled = installMenu(mainWnd);
                if (menuInstalled)
                    std::cout << "[INFO] menu installed\n";
                ++menuAttempts;
            }
#endif

            const int key = cv::waitKey(30);
            if (cv::getWindowProperty(winMain, cv::WND_PROP_VISIBLE) < 1.0)
                break;

#ifdef _WIN32
            if (g_menuQuit)
                break;

            if (g_menuCmd != 0) {
                const int cmd = g_menuCmd;
                g_menuCmd = 0;
                if (cmd == IDM_VOICE) {
                    toggleVoice();
                } else if (!tracker.isCalibrating()) {
                    switch (cmd) {
                    case IDM_CLEAR_PIN:
                        gate.clear();
                        std::cout << "[KEY] PIN cleared\n";
                        break;
                    case IDM_MODE:
                        passwordMode = !passwordMode;
                        gate.clear();
                        resetGridProgress(grid);
                        std::cout << "[MODE] "
                                  << (passwordMode ? "PASSWORD (demo 1234)"
                                                   : "GAZE DEMO")
                                  << "\n";
                        if (passwordMode)
                            voice.say(L"密码输入模式，演示密码是一二三四。",
                                      L"Password mode. Demo password is one two "
                                      L"three four.");
                        else
                            voice.say(L"视线演示模式。", L"Gaze demo mode.");
                        break;
                    case IDM_CTRL:
                        tracker.setControlMode(
                            nextCtrl(tracker.controlMode()));
                        std::cout << "[CTRL] "
                                  << toUtf8(ctrlNameZh(
                                         tracker.controlMode()))
                                  << "\n";
                        break;
                    case IDM_CALIB:
                        startCal();
                        break;
                    case IDM_CLEAR_CALIB:
                        clearCal();
                        break;
                    case IDM_RECENTER:
                        recenter();
                        break;
                    case IDM_POSE:
                        tracker.setPoseEnabled(!tracker.poseEnabled());
                        std::cout << "[POSE] "
                                  << (tracker.poseEnabled() ? "ON" : "OFF")
                                  << "\n";
                        break;
                    default:
                        break;
                    }
                }
            }
#endif

            if (key == 27) {
                if (tracker.isCalibrating()) {
                    tracker.cancelCalibration();
                    calibToast = 0;
                    lastCalibStepKey = -1;
                    std::cout << "[CALIB] cancelled\n";
                    voice.say(L"标定已取消。", L"Calibration cancelled.");
                } else {
                    break;
                }
            } else if (tracker.isCalibrating()) {
                if (key == 'v' || key == 'V')
                    toggleVoice();
            } else {
                if (key == 'q' || key == 'Q') {
                    break;
                } else if (key == 'k' || key == 'K') {
                    startCal();
                } else if (key == 'x' || key == 'X') {
                    clearCal();
                } else if (key == 'c' || key == 'C') {
                    recenter();
                } else if (key == 'p' || key == 'P') {
                    tracker.setPoseEnabled(!tracker.poseEnabled());
                    std::cout << "[POSE] "
                              << (tracker.poseEnabled() ? "ON" : "OFF") << "\n";
                } else if (key == 'v' || key == 'V') {
                    toggleVoice();
                } else if (key == 'r' || key == 'R') {
                    gate.clear();
                    std::cout << "[KEY] PIN cleared\n";
                } else if (key == 'm' || key == 'M') {
                    passwordMode = !passwordMode;
                    gate.clear();
                    resetGridProgress(grid);
                    std::cout << "[MODE] "
                              << (passwordMode ? "PASSWORD (demo 1234)"
                                               : "GAZE DEMO")
                              << "\n";
                    if (passwordMode)
                        voice.say(L"密码输入模式，演示密码是一二三四。",
                                  L"Password mode. Demo password is one two "
                                  L"three four.");
                    else
                        voice.say(L"视线演示模式。", L"Gaze demo mode.");
                } else if (key == 'h' || key == 'H') {
                    tracker.setControlMode(nextCtrl(tracker.controlMode()));
                    std::cout << "[CTRL] "
                              << toUtf8(ctrlNameZh(tracker.controlMode()))
                              << "\n";
                } else if (key == 8 || key == 'b' || key == 'B') {
                    if (passwordMode) {
                        gate.backspace();
                        std::cout << "[KEY] backspace\n";
                    }
                } else if (passwordMode && key >= '1' && key <= '9') {
                    const size_t before = gate.entered().size();
                    gate.inputDigit(static_cast<char>(key));
                    if (gate.entered().size() != before) {
                        std::cout << "[KEY] " << static_cast<char>(key)
                                  << "  password=" << gate.entered() << "\n";
                        if (gate.state() == PasswordGate::kGranted)
                            voice.say(L"密码正确，门已打开。",
                                      L"Access granted.");
                        else if (gate.state() == PasswordGate::kDenied)
                            voice.say(L"密码错误，请按 R 清空重试。",
                                      L"Wrong password. Press R to reset.");
                    }
                }
            }
        }

        const int64_t now = cv::getTickCount();
        const double dt =
            static_cast<double>(now - prevTick) / cv::getTickFrequency();
        if (dt > 1e-6) {
            const double inst = 1.0 / dt;
            fps = (fps <= 0.0) ? inst : fps * 0.9 + inst * 0.1;
        }
        prevTick = now;
    }

    if (!noDisplay)
        cv::destroyAllWindows();

    // 让 MSMF / Frame Server 完成异步释放后再退出，避免下一次启动
    // 立刻打开摄像头时遇到“设备仍被占用”的假故障。
    cap.release();
    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    std::cout << "[INFO] processed " << frameNo << " frames"
              << "  face=" << faceFrames << " eyes=" << eyeFrames
              << " pupil=" << pupilFrames << "\n";
    return 0;
}

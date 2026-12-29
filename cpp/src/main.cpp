/**
 * PCB 电路板缺陷检测 C++17 独立部署程序 (OpenCV + ONNX Runtime C++ API)
 * =====================================================================
 * 设计目标：
 *   1) 完全脱离 Python 与 PyTorch，直接编译为原生二进制可执行文件 (pcb_infer.exe / pcb_infer)；
 *   2) 与 Python 端 (scripts/infer_onnx.py & scripts/infer_sliced_onnx.py) 逐像素 1:1 数学对齐：
 *      - letterbox 等比缩放与 (114, 114, 114) 灰边填充
 *      - BGR -> RGB、0~1 归一化、HWC -> NCHW 连续内存张量排布
 *      - 支持整图直推 (--mode full)、滑窗切片 (--mode tile) 与全图+滑窗融合 (--mode fusion)
 *      - 跨窗口按类别全局 NMS (IoU) + 切缝残框包含抑制 (IoS)
 *
 * 运行示例：
 *   pcb_infer --model weights/best.onnx --image assets/samples/sample_missing_hole.jpg --mode full --save outputs/cpp_full.jpg
 *   pcb_infer --model weights/best.onnx --image assets/samples/sample_missing_hole.jpg --mode fusion --tile-w 2048 --tile-h 1080 --overlap 0.25 --save outputs/cpp_fusion.jpg
 */

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;

static const std::vector<std::string> CLASSES = {
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper"
};

static const std::vector<cv::Scalar> COLORS = {
    cv::Scalar(0, 0, 255),     // 红: missing_hole
    cv::Scalar(0, 165, 255),   // 橙: mouse_bite
    cv::Scalar(0, 255, 255),   // 黄: open_circuit
    cv::Scalar(255, 0, 255),   // 紫: short
    cv::Scalar(255, 255, 0),   // 青: spur
    cv::Scalar(0, 255, 0)      // 绿: spurious_copper
};

struct Detection {
    int class_id;
    std::string label;
    float confidence;
    float x1, y1, x2, y2;

    cv::Rect toRect() const {
        int ix1 = static_cast<int>(std::round(x1));
        int iy1 = static_cast<int>(std::round(y1));
        int ix2 = static_cast<int>(std::round(x2));
        int iy2 = static_cast<int>(std::round(y2));
        return cv::Rect(cv::Point(ix1, iy1), cv::Point(ix2, iy2));
    }
};

struct LetterboxMeta {
    float ratio;
    int pad_left;
    int pad_top;
};

struct CliArgs {
    std::string model = "weights/best.onnx";
    std::string image;
    std::string save = "outputs/cpp_result.jpg";
    std::string mode = "full";  // full | tile | fusion
    int imgsz = 640;
    int tile_w = 2048;
    int tile_h = 1080;
    float overlap = 0.25f;
    float conf_thres = 0.25f;
    float iou_thres = 0.45f;
    float ios_thres = 0.75f;
    int threads = 4;
    int warmup = 5;
    int runs = 20;
};

/**
 * 1. 等比例缩放并填充灰边 (114, 114, 114)，与 Python letterbox() 完全一致
 */
cv::Mat letterbox(const cv::Mat& src, int new_size, LetterboxMeta& meta) {
    int h = src.rows;
    int w = src.cols;
    float ratio = std::min(static_cast<float>(new_size) / static_cast<float>(w),
                           static_cast<float>(new_size) / static_cast<float>(h));
    int new_w = static_cast<int>(std::round(w * ratio));
    int new_h = static_cast<int>(std::round(h * ratio));

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    float dw = (new_size - new_w) / 2.0f;
    float dh = (new_size - new_h) / 2.0f;
    int top = static_cast<int>(std::round(dh - 0.1f));
    int bottom = static_cast<int>(std::round(dh + 0.1f));
    int left = static_cast<int>(std::round(dw - 0.1f));
    int right = static_cast<int>(std::round(dw + 0.1f));

    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, top, bottom, left, right,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    meta.ratio = ratio;
    meta.pad_left = left;
    meta.pad_top = top;
    return padded;
}

/**
 * 2. 图像转 NCHW float32 张量: BGR -> RGB, /255.0, [1, 3, H, W]
 */
void preprocess(const cv::Mat& patch, int imgsz, std::vector<float>& blob, LetterboxMeta& meta) {
    cv::Mat padded = letterbox(patch, imgsz, meta);
    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

    const int area = imgsz * imgsz;
    blob.resize(3 * area);
    float* ch_r = blob.data();
    float* ch_g = blob.data() + area;
    float* ch_b = blob.data() + 2 * area;

    for (int y = 0; y < imgsz; ++y) {
        const cv::Vec3b* row_ptr = rgb.ptr<cv::Vec3b>(y);
        int row_offset = y * imgsz;
        for (int x = 0; x < imgsz; ++x) {
            const cv::Vec3b& px = row_ptr[x];
            ch_r[row_offset + x] = static_cast<float>(px[0]) / 255.0f;
            ch_g[row_offset + x] = static_cast<float>(px[1]) / 255.0f;
            ch_b[row_offset + x] = static_cast<float>(px[2]) / 255.0f;
        }
    }
}

/**
 * 3. 生成覆盖全图的滑动窗口 (x1, y1, w, h)
 */
std::vector<cv::Rect> generateSlidingWindows(int img_w, int img_h, int tile_w, int tile_h, float overlap) {
    int tw = std::min(tile_w, img_w);
    int th = std::min(tile_h, img_h);
    int sx = std::max(1, static_cast<int>(std::round(tw * (1.0f - overlap))));
    int sy = std::max(1, static_cast<int>(std::round(th * (1.0f - overlap))));

    auto buildAxis = [](int limit, int win, int stride) {
        std::vector<int> coords;
        int pos = 0;
        while (true) {
            int val = (pos + win >= limit) ? std::max(0, limit - win) : pos;
            if (std::find(coords.begin(), coords.end(), val) == coords.end()) {
                coords.push_back(val);
            }
            if (pos + win >= limit) break;
            pos += stride;
        }
        return coords;
    };

    std::vector<int> xs = buildAxis(img_w, tw, sx);
    std::vector<int> ys = buildAxis(img_h, th, sy);

    std::vector<cv::Rect> windows;
    for (int vy : ys) {
        for (int vx : xs) {
            windows.emplace_back(vx, vy, tw, th);
        }
    }
    return windows;
}

/**
 * 4. 解码单个窗口的 YOLOv8 ONNX 输出 [1, 4+num_cls, 8400] 并映射回原图全局坐标
 */
void decodePatchOutputs(
    const float* out_ptr,
    int num_channels,
    int num_anchors,
    int patch_w,
    int patch_h,
    const LetterboxMeta& meta,
    int off_x,
    int off_y,
    int full_w,
    int full_h,
    float conf_thres,
    std::vector<Detection>& out_dets
) {
    const int num_classes = num_channels - 4;
    for (int a = 0; a < num_anchors; ++a) {
        int best_cls = 0;
        float best_score = out_ptr[4 * num_anchors + a];
        for (int c = 1; c < num_classes; ++c) {
            float s = out_ptr[(4 + c) * num_anchors + a];
            if (s > best_score) {
                best_score = s;
                best_cls = c;
            }
        }
        if (best_score < conf_thres) continue;

        float cx = out_ptr[0 * num_anchors + a];
        float cy = out_ptr[1 * num_anchors + a];
        float bw = out_ptr[2 * num_anchors + a];
        float bh = out_ptr[3 * num_anchors + a];

        float lx1 = (cx - bw / 2.0f - meta.pad_left) / meta.ratio;
        float ly1 = (cy - bh / 2.0f - meta.pad_top) / meta.ratio;
        float lx2 = (cx + bw / 2.0f - meta.pad_left) / meta.ratio;
        float ly2 = (cy + bh / 2.0f - meta.pad_top) / meta.ratio;

        lx1 = std::clamp(lx1, 0.0f, static_cast<float>(patch_w)) + off_x;
        ly1 = std::clamp(ly1, 0.0f, static_cast<float>(patch_h)) + off_y;
        lx2 = std::clamp(lx2, 0.0f, static_cast<float>(patch_w)) + off_x;
        ly2 = std::clamp(ly2, 0.0f, static_cast<float>(patch_h)) + off_y;

        lx1 = std::clamp(lx1, 0.0f, static_cast<float>(full_w));
        ly1 = std::clamp(ly1, 0.0f, static_cast<float>(full_h));
        lx2 = std::clamp(lx2, 0.0f, static_cast<float>(full_w));
        ly2 = std::clamp(ly2, 0.0f, static_cast<float>(full_h));

        if ((lx2 - lx1) < 2.0f || (ly2 - ly1) < 2.0f) continue;

        Detection det;
        det.class_id = best_cls;
        det.label = (best_cls < static_cast<int>(CLASSES.size())) ? CLASSES[best_cls] : std::to_string(best_cls);
        det.confidence = best_score;
        det.x1 = lx1;
        det.y1 = ly1;
        det.x2 = lx2;
        det.y2 = ly2;
        out_dets.push_back(det);
    }
}

/**
 * 5. 跨窗口全局按类别 NMS (IoU) + 切缝残框包含抑制 (IoS)
 */
std::vector<Detection> globalNmsAndIos(std::vector<Detection> raw_dets, float iou_thres, float ios_thres) {
    std::sort(raw_dets.begin(), raw_dets.end(), [](const Detection& a, const Detection& b) {
        return a.confidence > b.confidence;
    });

    std::vector<Detection> kept;
    for (const auto& cand : raw_dets) {
        float c_area = std::max(0.0f, cand.x2 - cand.x1) * std::max(0.0f, cand.y2 - cand.y1);
        bool suppress = false;

        for (const auto& prev : kept) {
            if (prev.class_id != cand.class_id) continue;
            float p_area = std::max(0.0f, prev.x2 - prev.x1) * std::max(0.0f, prev.y2 - prev.y1);

            float ix1 = std::max(cand.x1, prev.x1);
            float iy1 = std::max(cand.y1, prev.y1);
            float ix2 = std::min(cand.x2, prev.x2);
            float iy2 = std::min(cand.y2, prev.y2);
            float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
            if (inter <= 0.0f) continue;

            float uni = c_area + p_area - inter;
            float iou = (uni > 0.0f) ? (inter / uni) : 0.0f;
            float smaller = std::min(c_area, p_area);
            float ios = (smaller > 0.0f) ? (inter / smaller) : 0.0f;

            if (iou >= iou_thres || ios >= ios_thres) {
                suppress = true;
                break;
            }
        }
        if (!suppress) kept.push_back(cand);
    }
    return kept;
}

/**
 * 6. 绘制检测框与类别置信度标签
 */
cv::Mat drawBoxes(const cv::Mat& image, const std::vector<Detection>& dets) {
    cv::Mat canvas = image.clone();
    for (const auto& d : dets) {
        int ix1 = static_cast<int>(std::round(d.x1));
        int iy1 = static_cast<int>(std::round(d.y1));
        int ix2 = static_cast<int>(std::round(d.x2));
        int iy2 = static_cast<int>(std::round(d.y2));
        cv::Scalar color = COLORS[d.class_id % COLORS.size()];
        cv::rectangle(canvas, cv::Point(ix1, iy1), cv::Point(ix2, iy2), color, 2);

        std::ostringstream oss;
        oss << d.label << " " << std::fixed << std::setprecision(2) << d.confidence;
        std::string text = oss.str();

        int baseline = 0;
        cv::Size ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.55, 1, &baseline);
        int ty = std::max(iy1, ts.height + 6);
        cv::rectangle(canvas,
                      cv::Point(ix1, ty - ts.height - 6),
                      cv::Point(ix1 + ts.width + 4, ty),
                      color, cv::FILLED);
        cv::putText(canvas, text, cv::Point(ix1 + 2, ty - 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }
    return canvas;
}

bool parseArgs(int argc, char** argv, CliArgs& args) {
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto nextVal = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for argument: " + flag);
            }
            return argv[++i];
        };
        if (k == "--model") args.model = nextVal(k);
        else if (k == "--image") args.image = nextVal(k);
        else if (k == "--save") args.save = nextVal(k);
        else if (k == "--mode") args.mode = nextVal(k);
        else if (k == "--imgsz") args.imgsz = std::stoi(nextVal(k));
        else if (k == "--tile-w") args.tile_w = std::stoi(nextVal(k));
        else if (k == "--tile-h") args.tile_h = std::stoi(nextVal(k));
        else if (k == "--overlap") args.overlap = std::stof(nextVal(k));
        else if (k == "--conf") args.conf_thres = std::stof(nextVal(k));
        else if (k == "--iou") args.iou_thres = std::stof(nextVal(k));
        else if (k == "--ios") args.ios_thres = std::stof(nextVal(k));
        else if (k == "--threads") args.threads = std::stoi(nextVal(k));
        else if (k == "--warmup") args.warmup = std::stoi(nextVal(k));
        else if (k == "--runs") args.runs = std::stoi(nextVal(k));
        else if (k == "-h" || k == "--help") return false;
    }
    return !args.image.empty();
}

int main(int argc, char** argv) {
#ifdef _WIN32
    // 让 Windows 终端正常显示 UTF-8 中文输出
    SetConsoleOutputCP(CP_UTF8);
#endif

    CliArgs args;
    try {
        if (!parseArgs(argc, argv, args)) {
            std::cout << "Usage: pcb_infer --model weights/best.onnx --image <path.jpg> "
                         "[--mode full|tile|fusion] [--tile-w 2048 --tile-h 1080 --overlap 0.25] "
                         "[--save outputs/cpp_result.jpg] [--threads 4] [--warmup 5] [--runs 20]\n";
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "Argument error: " << e.what() << "\n";
        return 1;
    }

    cv::Mat image = cv::imread(args.image, cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Error: Failed to read image: " << args.image << "\n";
        return 1;
    }

    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "pcb_defect_infer");
        Ort::SessionOptions sess_opts;
        sess_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
        if (hw_threads <= 0) hw_threads = 4;
        sess_opts.SetIntraOpNumThreads(std::max(1, std::min(args.threads, hw_threads)));
        sess_opts.SetInterOpNumThreads(1);

#ifdef _WIN32
        int wlen = MultiByteToWideChar(CP_UTF8, 0, args.model.c_str(), -1, nullptr, 0);
        std::wstring wmodel(wlen > 0 ? wlen - 1 : 0, L'\0');
        if (wlen > 1) {
            MultiByteToWideChar(CP_UTF8, 0, args.model.c_str(), -1, &wmodel[0], wlen);
        }
        Ort::Session session(env, wmodel.c_str(), sess_opts);
#else
        Ort::Session session(env, args.model.c_str(), sess_opts);
#endif

        Ort::AllocatorWithDefaultOptions allocator;
        auto in_name_alloc = session.GetInputNameAllocated(0, allocator);
        auto out_name_alloc = session.GetOutputNameAllocated(0, allocator);
        const char* input_names[] = {in_name_alloc.get()};
        const char* output_names[] = {out_name_alloc.get()};

        // 构建推理窗口列表
        const int full_w = image.cols;
        const int full_h = image.rows;
        std::vector<cv::Rect> windows;
        if (args.mode == "full" || args.mode == "fusion") {
            windows.emplace_back(0, 0, full_w, full_h);
        }
        if (args.mode == "tile" || args.mode == "fusion") {
            auto tiles = generateSlidingWindows(full_w, full_h, args.tile_w, args.tile_h, args.overlap);
            for (const auto& t : tiles) {
                if (!(t.x == 0 && t.y == 0 && t.width == full_w && t.height == full_h)) {
                    windows.push_back(t);
                }
            }
        }

        std::vector<int64_t> input_shape = {1, 3, args.imgsz, args.imgsz};
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<float> blob;

        auto runOnce = [&]() -> std::vector<Detection> {
            std::vector<Detection> all_raw;
            for (const auto& win : windows) {
                cv::Mat patch = image(win);
                LetterboxMeta meta{};
                preprocess(patch, args.imgsz, blob, meta);

                Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                    mem_info, blob.data(), blob.size(), input_shape.data(), input_shape.size()
                );

                auto out_tensors = session.Run(
                    Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1
                );

                auto shape = out_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
                int num_channels = static_cast<int>(shape[1]);
                int num_anchors = static_cast<int>(shape[2]);
                const float* out_ptr = out_tensors[0].GetTensorData<float>();

                decodePatchOutputs(out_ptr, num_channels, num_anchors,
                                   patch.cols, patch.rows, meta,
                                   win.x, win.y, full_w, full_h,
                                   args.conf_thres, all_raw);
            }
            return globalNmsAndIos(std::move(all_raw), args.iou_thres, args.ios_thres);
        };

        // 预热
        for (int i = 0; i < args.warmup; ++i) {
            (void)runOnce();
        }

        // 正式测速（端到端：包含 C++ 图像预处理 + ONNX 推理 + 后处理 NMS）
        std::vector<double> latencies_ms;
        latencies_ms.reserve(args.runs);
        std::vector<Detection> final_dets;

        for (int i = 0; i < args.runs; ++i) {
            auto t0 = std::chrono::high_resolution_clock::now();
            final_dets = runOnce();
            auto t1 = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            latencies_ms.push_back(ms);
        }

        double avg_ms = std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0) / latencies_ms.size();
        std::vector<double> sorted_ms = latencies_ms;
        std::sort(sorted_ms.begin(), sorted_ms.end());
        double med_ms = sorted_ms[sorted_ms.size() / 2];
        double fps = (avg_ms > 0.0) ? (1000.0 / avg_ms) : 0.0;

        cv::Mat vis = drawBoxes(image, final_dets);
        fs::path save_path(args.save);
        if (save_path.has_parent_path()) {
            fs::create_directories(save_path.parent_path());
        }
        cv::imwrite(save_path.string(), vis);

        std::cout << "============================================================\n";
        std::cout << "[C++17 ONNX Runtime] 推理模式 : " << args.mode
                  << " (windows=" << windows.size() << ", threads=" << args.threads << ")\n";
        std::cout << std::fixed << std::setprecision(2)
                  << "端到端耗时 : 平均 " << avg_ms << " ms (中位数 " << med_ms
                  << " ms | ~" << std::setprecision(1) << fps << " FPS)\n";
        std::cout << "检出缺陷   : " << final_dets.size() << " 处\n";
        for (const auto& d : final_dets) {
            cv::Rect r = d.toRect();
            std::cout << "  - " << std::left << std::setw(16) << d.label
                      << " conf=" << std::fixed << std::setprecision(3) << d.confidence
                      << "  bbox=[" << r.x << ", " << r.y << ", "
                      << (r.x + r.width) << ", " << (r.y + r.height) << "]\n";
        }
        std::cout << "结果已存   : " << fs::absolute(save_path).string() << "\n";
        std::cout << "============================================================\n";
    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "Runtime error: " << e.what() << "\n";
        return 3;
    }

    return 0;
}

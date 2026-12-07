// ============================================================================
// Lab 3 Supplementary: Bare-Bones Pure C++17 Scratch Neural Network (MLP)
// ----------------------------------------------------------------------------
// Zero ML libraries! Manual forward pass, analytic backpropagation, BCE-with-
// logits loss, He/Xavier initialization, and AdamW optimizer in pure C++17.
//
// Purpose:
//   Train a naive bare-bones neural network FROM SCRATCH strictly on the 24
//   chronological Mountain-POV-Road-43 Train frames (6 Val for checkpoint
//   selection, 13 Held-out Test frames, plus 233 CamVid Test frames for
//   cross-domain memorization testing). Demonstrates what happens without
//   pretraining, multi-scale spatial context, or domain-aware inductive bias.
//
// Architecture (4,033 trainable parameters):
//   Input:  3x3 local RGB patch (27) + normalized pixel coords (x, y) (2) = 29D
//   Hidden: Linear(29 -> 64) + ReLU -> Linear(64 -> 32) + ReLU
//   Output: Linear(32 -> 1) + Sigmoid (Road probability)
// ============================================================================

#define STB_IMAGE_IMPLEMENTATION
#include "../../third_party/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../../third_party/stb_image_write.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;

struct ImageRGB {
    std::string name;
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;   // H * W * 3
    std::vector<uint8_t> mask;  // H * W in {0, 1}
};

struct FrameMetrics {
    double iou = 0.0;
    double dice = 0.0;
    double precision = 0.0;
    double recall = 0.0;
};

struct DomainSummary {
    double mIoU = 0.0;
    double std_IoU = 0.0;
    double mDice = 0.0;
    double Precision = 0.0;
    double Recall = 0.0;
    double ms_per_frame = 0.0;
    std::vector<std::pair<std::string, FrameMetrics>> per_frame;
};

struct DenseLayer {
    int in_dim = 0;
    int out_dim = 0;
    bool use_relu = true;

    std::vector<float> W, b;       // parameters
    std::vector<float> gW, gb;     // gradients
    std::vector<float> mW, vW;     // Adam 1st & 2nd moments for W
    std::vector<float> mb, vb;     // Adam 1st & 2nd moments for b
    int step = 0;

    void init(int in_d, int out_d, bool relu, std::mt19937& rng) {
        in_dim = in_d;
        out_dim = out_d;
        use_relu = relu;
        W.resize(static_cast<size_t>(out_dim) * in_dim);
        b.assign(out_dim, 0.0f);
        gW.assign(W.size(), 0.0f);
        gb.assign(out_dim, 0.0f);
        mW.assign(W.size(), 0.0f);
        vW.assign(W.size(), 0.0f);
        mb.assign(out_dim, 0.0f);
        vb.assign(out_dim, 0.0f);
        step = 0;

        float std_dev = use_relu ? std::sqrt(2.0f / static_cast<float>(in_dim))
                                 : std::sqrt(1.0f / static_cast<float>(in_dim));
        std::normal_distribution<float> dist(0.0f, std_dev);
        for (float& w : W) w = dist(rng);
    }

    int param_count() const {
        return in_dim * out_dim + out_dim;
    }

    void forward_batch(const std::vector<float>& X, int B, std::vector<float>& Y) const {
        Y.resize(static_cast<size_t>(B) * out_dim);
        for (int n = 0; n < B; ++n) {
            const float* x = &X[static_cast<size_t>(n) * in_dim];
            float* y = &Y[static_cast<size_t>(n) * out_dim];
            for (int o = 0; o < out_dim; ++o) {
                const float* w_row = &W[static_cast<size_t>(o) * in_dim];
                float acc = b[o];
                for (int i = 0; i < in_dim; ++i) acc += w_row[i] * x[i];
                y[o] = (use_relu && acc < 0.0f) ? 0.0f : acc;
            }
        }
    }

    void backward_batch(const std::vector<float>& X,
                        const std::vector<float>& Y,
                        const std::vector<float>& dY,
                        int B,
                        std::vector<float>& dX) {
        std::fill(gW.begin(), gW.end(), 0.0f);
        std::fill(gb.begin(), gb.end(), 0.0f);
        dX.assign(static_cast<size_t>(B) * in_dim, 0.0f);

        const float inv_B = 1.0f / static_cast<float>(B);
        for (int n = 0; n < B; ++n) {
            const float* x = &X[static_cast<size_t>(n) * in_dim];
            const float* y = &Y[static_cast<size_t>(n) * out_dim];
            const float* dy = &dY[static_cast<size_t>(n) * out_dim];
            float* dx = &dX[static_cast<size_t>(n) * in_dim];

            for (int o = 0; o < out_dim; ++o) {
                float grad = dy[o];
                if (use_relu && y[o] <= 0.0f) grad = 0.0f;
                if (grad == 0.0f) continue;

                gb[o] += grad * inv_B;
                float* gw_row = &gW[static_cast<size_t>(o) * in_dim];
                const float* w_row = &W[static_cast<size_t>(o) * in_dim];
                const float g_scaled = grad * inv_B;
                for (int i = 0; i < in_dim; ++i) {
                    gw_row[i] += g_scaled * x[i];
                    dx[i] += grad * w_row[i];
                }
            }
        }
    }

    void adamw_step(float lr, float wd = 1e-4f, float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f) {
        step += 1;
        const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
        const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
        const float step_size = lr * std::sqrt(bc2) / bc1;

        for (size_t i = 0; i < W.size(); ++i) {
            const float g = gW[i];
            mW[i] = beta1 * mW[i] + (1.0f - beta1) * g;
            vW[i] = beta2 * vW[i] + (1.0f - beta2) * g * g;
            W[i] -= lr * wd * W[i];
            W[i] -= step_size * mW[i] / (std::sqrt(vW[i]) + eps);
        }
        for (int o = 0; o < out_dim; ++o) {
            const float g = gb[o];
            mb[o] = beta1 * mb[o] + (1.0f - beta1) * g;
            vb[o] = beta2 * vb[o] + (1.0f - beta2) * g * g;
            b[o] -= step_size * mb[o] / (std::sqrt(vb[o]) + eps);
        }
    }
};

struct BareBonesMLP {
    static constexpr int IN_DIM = 29;  // 3x3 RGB patch (27) + normalized (x, y) (2)
    static constexpr int H1 = 64;
    static constexpr int H2 = 32;

    DenseLayer fc1, fc2, fc3;

    void init(uint32_t seed = 42) {
        std::mt19937 rng(seed);
        fc1.init(IN_DIM, H1, true, rng);
        fc2.init(H1, H2, true, rng);
        fc3.init(H2, 1, false, rng);
    }

    int param_count() const {
        return fc1.param_count() + fc2.param_count() + fc3.param_count();
    }

    static inline void extract_feature(const ImageRGB& img, int x, int y, float* out) {
        int idx = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            const int ny = std::clamp(y + dy, 0, img.h - 1);
            for (int dx = -1; dx <= 1; ++dx) {
                const int nx = std::clamp(x + dx, 0, img.w - 1);
                const size_t p = (static_cast<size_t>(ny) * img.w + nx) * 3;
                out[idx++] = img.rgb[p + 0] * (1.0f / 255.0f);
                out[idx++] = img.rgb[p + 1] * (1.0f / 255.0f);
                out[idx++] = img.rgb[p + 2] * (1.0f / 255.0f);
            }
        }
        out[idx++] = (img.w > 1) ? static_cast<float>(x) / static_cast<float>(img.w - 1) : 0.0f;
        out[idx++] = (img.h > 1) ? static_cast<float>(y) / static_cast<float>(img.h - 1) : 0.0f;
    }

    // Zero-allocation per-pixel inference for OpenMP speed
    inline float predict_pixel_prob(const ImageRGB& img, int x, int y) const {
        float feat[IN_DIM];
        extract_feature(img, x, y, feat);

        float a1[H1];
        for (int o = 0; o < H1; ++o) {
            const float* w_row = &fc1.W[static_cast<size_t>(o) * IN_DIM];
            float acc = fc1.b[o];
            for (int i = 0; i < IN_DIM; ++i) acc += w_row[i] * feat[i];
            a1[o] = (acc > 0.0f) ? acc : 0.0f;
        }

        float a2[H2];
        for (int o = 0; o < H2; ++o) {
            const float* w_row = &fc2.W[static_cast<size_t>(o) * H1];
            float acc = fc2.b[o];
            for (int i = 0; i < H1; ++i) acc += w_row[i] * a1[i];
            a2[o] = (acc > 0.0f) ? acc : 0.0f;
        }

        float logit = fc3.b[0];
        for (int i = 0; i < H2; ++i) logit += fc3.W[i] * a2[i];
        return 1.0f / (1.0f + std::exp(-std::clamp(logit, -20.0f, 20.0f)));
    }

    void predict_mask(const ImageRGB& img, std::vector<uint8_t>& out_bin) const {
        out_bin.resize(static_cast<size_t>(img.w) * img.h);
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < img.h; ++y) {
            uint8_t* row = &out_bin[static_cast<size_t>(y) * img.w];
            for (int x = 0; x < img.w; ++x) {
                row[x] = (predict_pixel_prob(img, x, y) >= 0.5f) ? 1 : 0;
            }
        }
    }

    // One mini-batch forward + analytic backward + AdamW update; returns mean BCE loss
    float train_step(const std::vector<float>& X, const std::vector<float>& Y_gt, int B, float lr) {
        std::vector<float> A1, A2, Z3;
        fc1.forward_batch(X, B, A1);
        fc2.forward_batch(A1, B, A2);
        fc3.forward_batch(A2, B, Z3);

        std::vector<float> dZ3(B);
        double loss_sum = 0.0;
        for (int n = 0; n < B; ++n) {
            const float z = std::clamp(Z3[n], -20.0f, 20.0f);
            const float y = Y_gt[n];
            // Numerically stable BCE-with-logits: max(z, 0) - z*y + log(1 + exp(-|z|))
            const float abs_z = std::fabs(z);
            loss_sum += std::max(z, 0.0f) - z * y + std::log1p(std::exp(-abs_z));
            const float p = 1.0f / (1.0f + std::exp(-z));
            // Analytic derivative of BCE(sigmoid(z), y) w.r.t. z is simply (p - y)
            dZ3[n] = p - y;
        }

        std::vector<float> dA2, dA1, dX;
        fc3.backward_batch(A2, Z3, dZ3, B, dA2);
        fc2.backward_batch(A1, A2, dA2, B, dA1);
        fc1.backward_batch(X, A1, dA1, B, dX);

        fc1.adamw_step(lr);
        fc2.adamw_step(lr);
        fc3.adamw_step(lr);
        return static_cast<float>(loss_sum / static_cast<double>(B));
    }
};

static int parse_frame_number(const std::string& filename) {
    // e.g., "frame_038.png" -> 38
    auto pos_us = filename.rfind('_');
    auto pos_dot = filename.rfind('.');
    if (pos_us == std::string::npos || pos_dot == std::string::npos || pos_dot <= pos_us) return -1;
    return std::stoi(filename.substr(pos_us + 1, pos_dot - pos_us - 1));
}

static bool load_image_and_mask(const fs::path& img_path, const fs::path& mask_path,
                                bool is_camvid_road_id3, ImageRGB& out) {
    int w = 0, h = 0, c = 0;
    uint8_t* rgb = stbi_load(img_path.string().c_str(), &w, &h, &c, 3);
    if (!rgb) return false;
    int mw = 0, mh = 0, mc = 0;
    uint8_t* m = stbi_load(mask_path.string().c_str(), &mw, &mh, &mc, 1);
    if (!m || mw != w || mh != h) {
        stbi_image_free(rgb);
        if (m) stbi_image_free(m);
        return false;
    }

    out.name = img_path.filename().string();
    out.w = w;
    out.h = h;
    out.rgb.assign(rgb, rgb + static_cast<size_t>(w) * h * 3);
    out.mask.resize(static_cast<size_t>(w) * h);
    for (size_t i = 0; i < out.mask.size(); ++i) {
        out.mask[i] = is_camvid_road_id3 ? (m[i] == 3 ? 1 : 0) : (m[i] >= 128 ? 1 : 0);
    }

    stbi_image_free(rgb);
    stbi_image_free(m);
    return true;
}

static FrameMetrics compute_metrics(const std::vector<uint8_t>& pred, const std::vector<uint8_t>& gt) {
    double tp = 0, fp = 0, fn = 0;
    for (size_t i = 0; i < gt.size(); ++i) {
        const bool p = pred[i] != 0;
        const bool g = gt[i] != 0;
        if (p && g) tp += 1.0;
        else if (p && !g) fp += 1.0;
        else if (!p && g) fn += 1.0;
    }
    FrameMetrics m;
    m.iou = (tp + fp + fn > 0) ? tp / (tp + fp + fn) : 0.0;
    m.dice = (2.0 * tp + fp + fn > 0) ? (2.0 * tp) / (2.0 * tp + fp + fn) : 0.0;
    m.precision = (tp + fp > 0) ? tp / (tp + fp) : 0.0;
    m.recall = (tp + fn > 0) ? tp / (tp + fn) : 0.0;
    return m;
}

static void save_overlay(const ImageRGB& img, const std::vector<uint8_t>& pred,
                         const fs::path& out_path, uint8_t cr = 220, uint8_t cg = 40, uint8_t cb = 180) {
    fs::create_directories(out_path.parent_path());
    std::vector<uint8_t> vis = img.rgb;
    for (size_t i = 0; i < pred.size(); ++i) {
        if (pred[i]) {
            vis[3 * i + 0] = static_cast<uint8_t>(0.55f * vis[3 * i + 0] + 0.45f * cr);
            vis[3 * i + 1] = static_cast<uint8_t>(0.55f * vis[3 * i + 1] + 0.45f * cg);
            vis[3 * i + 2] = static_cast<uint8_t>(0.55f * vis[3 * i + 2] + 0.45f * cb);
        }
    }
    stbi_write_png(out_path.string().c_str(), img.w, img.h, 3, vis.data(), img.w * 3);
}

static DomainSummary evaluate_dataset(const BareBonesMLP& model,
                                      const std::vector<ImageRGB>& data,
                                      const fs::path& overlay_dir = fs::path()) {
    DomainSummary sum;
    if (data.empty()) return sum;

    std::vector<double> ious;
    ious.reserve(data.size());
    double dice_s = 0.0, prec_s = 0.0, rec_s = 0.0;
    double total_ms = 0.0;

    std::vector<uint8_t> pred;
    for (const auto& img : data) {
        auto t0 = std::chrono::steady_clock::now();
        model.predict_mask(img, pred);
        auto t1 = std::chrono::steady_clock::now();
        total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        FrameMetrics fm = compute_metrics(pred, img.mask);
        sum.per_frame.emplace_back(img.name, fm);
        ious.push_back(fm.iou);
        dice_s += fm.dice;
        prec_s += fm.precision;
        rec_s += fm.recall;

        if (!overlay_dir.empty()) {
            save_overlay(img, pred, overlay_dir / img.name);
        }
    }

    const double n = static_cast<double>(data.size());
    sum.mIoU = std::accumulate(ious.begin(), ious.end(), 0.0) / n;
    double var = 0.0;
    for (double v : ious) var += (v - sum.mIoU) * (v - sum.mIoU);
    sum.std_IoU = std::sqrt(var / n);
    sum.mDice = dice_s / n;
    sum.Precision = prec_s / n;
    sum.Recall = rec_s / n;
    sum.ms_per_frame = total_ms / n;
    return sum;
}

static void write_summary_json(std::ostream& os, const DomainSummary& s, bool include_per_frame) {
    os << std::fixed << std::setprecision(5);
    os << "{\n";
    os << "      \"mIoU\": " << s.mIoU << ",\n";
    os << "      \"std_IoU\": " << s.std_IoU << ",\n";
    os << "      \"mDice\": " << s.mDice << ",\n";
    os << "      \"Precision\": " << s.Precision << ",\n";
    os << "      \"Recall\": " << s.Recall << ",\n";
    os << "      \"ms_per_frame\": " << s.ms_per_frame;
    if (include_per_frame) {
        os << ",\n      \"per_frame\": {\n";
        for (size_t i = 0; i < s.per_frame.size(); ++i) {
            const auto& [name, fm] = s.per_frame[i];
            os << "        \"" << name << "\": {\"iou\": " << fm.iou
               << ", \"dice\": " << fm.dice
               << ", \"precision\": " << fm.precision
               << ", \"recall\": " << fm.recall << "}"
               << (i + 1 < s.per_frame.size() ? "," : "") << "\n";
        }
        os << "      }\n";
    } else {
        os << "\n";
    }
    os << "    }";
}

int main(int argc, char** argv) {
    bool video_mode = (argc >= 5 && std::string(argv[1]) == "--video-masks");
    fs::path project_root = video_mode ? fs::path(argv[2])
                                       : ((argc > 1) ? fs::path(argv[1]) : fs::current_path());
    fs::path frames_dir = project_root / "frames";
    fs::path masks_dir = project_root / "masks_gt";
    fs::path lab3_out = project_root / "lab3_neural_cv" / "output";
    fs::path camvid_test_dir = project_root / "lab3_neural_cv" / "data" / "camvid_repo" / "CamVid" / "test";
    fs::path camvid_ann_dir = project_root / "lab3_neural_cv" / "data" / "camvid_repo" / "CamVid" / "testannot";

    // 1. Load Mountain-POV-Road-43 with EXACT chronological 24 Train / 6 Val / 13 Test split
    std::vector<fs::path> all_frames;
    for (const auto& entry : fs::directory_iterator(frames_dir)) {
        if (entry.path().extension() == ".png") all_frames.push_back(entry.path());
    }
    std::sort(all_frames.begin(), all_frames.end());

    std::vector<ImageRGB> pov_dev, pov_train, pov_val, pov_test;
    for (const auto& fp : all_frames) {
        ImageRGB img;
        if (!load_image_and_mask(fp, masks_dir / fp.filename(), false, img)) {
            std::cerr << "Failed to load " << fp << "\n";
            return 1;
        }
        int num = parse_frame_number(img.name);
        if (num < 40) pov_dev.push_back(std::move(img));
        else pov_test.push_back(std::move(img));
    }

    for (size_t i = 0; i < pov_dev.size(); ++i) {
        if (i < 24) pov_train.push_back(pov_dev[i]);
        else pov_val.push_back(pov_dev[i]);
    }

    std::cout << "=== Pure C++17 Bare-Bones Scratch Neural Network (MLP 29->64->32->1) ===\n";
    std::cout << "POV splits: train=" << pov_train.size()
              << ", val=" << pov_val.size()
              << ", test=" << pov_test.size() << "\n";

    // 2. Initialize bare-bones MLP
    BareBonesMLP model;
    model.init(42);
    BareBonesMLP best_model = model;
    std::cout << "Trainable parameters: " << model.param_count() << " ("
              << std::fixed << std::setprecision(5) << (model.param_count() / 1e6) << "M)\n";

    // 3. Train strictly on the 24 POV Train frames (no pretraining, no augmentations)
    const int EPOCHS = 30;
    const int SAMPLES_PER_FRAME = 3072;
    const int BATCH_SIZE = 256;
    const float BASE_LR = 3e-3f;
    const float MIN_LR = 2e-4f;

    struct SampleIdx { int img_idx; int x; int y; };
    std::vector<SampleIdx> samples;
    samples.reserve(pov_train.size() * SAMPLES_PER_FRAME);

    std::vector<double> hist_loss, hist_train_iou, hist_val_iou;
    double best_val_iou = -1.0;
    int best_epoch = 1;

    auto t_train_start = std::chrono::steady_clock::now();
    std::vector<float> batch_X(static_cast<size_t>(BATCH_SIZE) * BareBonesMLP::IN_DIM);
    std::vector<float> batch_Y(BATCH_SIZE);

    for (int ep = 1; ep <= EPOCHS; ++ep) {
        std::mt19937 rng(42 + ep * 1337);
        samples.clear();
        for (int i = 0; i < static_cast<int>(pov_train.size()); ++i) {
            std::uniform_int_distribution<int> rx(0, pov_train[i].w - 1);
            std::uniform_int_distribution<int> ry(0, pov_train[i].h - 1);
            for (int s = 0; s < SAMPLES_PER_FRAME; ++s) {
                samples.push_back({i, rx(rng), ry(rng)});
            }
        }
        std::shuffle(samples.begin(), samples.end(), rng);

        // Cosine annealing LR
        const float progress = static_cast<float>(ep - 1) / static_cast<float>(std::max(1, EPOCHS - 1));
        const float lr = MIN_LR + 0.5f * (BASE_LR - MIN_LR) * (1.0f + std::cos(3.14159265f * progress));

        double loss_acc = 0.0;
        int n_batches = 0;
        const int total_s = static_cast<int>(samples.size());
        for (int start = 0; start + BATCH_SIZE <= total_s; start += BATCH_SIZE) {
            for (int b = 0; b < BATCH_SIZE; ++b) {
                const auto& sp = samples[start + b];
                const ImageRGB& im = pov_train[sp.img_idx];
                BareBonesMLP::extract_feature(im, sp.x, sp.y,
                                              &batch_X[static_cast<size_t>(b) * BareBonesMLP::IN_DIM]);
                batch_Y[b] = static_cast<float>(im.mask[static_cast<size_t>(sp.y) * im.w + sp.x]);
            }
            loss_acc += model.train_step(batch_X, batch_Y, BATCH_SIZE, lr);
            n_batches++;
        }

        const double avg_loss = loss_acc / std::max(1, n_batches);
        DomainSummary va_eval = evaluate_dataset(model, pov_val);
        double tr_iou = 0.0;
        if (!video_mode) {
            tr_iou = evaluate_dataset(model, pov_train).mIoU;
        }

        hist_loss.push_back(avg_loss);
        hist_train_iou.push_back(tr_iou);
        hist_val_iou.push_back(va_eval.mIoU);

        if (va_eval.mIoU > best_val_iou) {
            best_val_iou = va_eval.mIoU;
            best_epoch = ep;
            best_model = model;
        }

        if (ep == 1 || ep % 5 == 0 || ep == EPOCHS) {
            std::cout << "  Epoch " << std::setw(2) << ep << "/" << EPOCHS
                      << " | loss=" << std::fixed << std::setprecision(4) << avg_loss
                      << " | train_mIoU=" << tr_iou
                      << " | val_mIoU=" << va_eval.mIoU
                      << " (best=" << best_val_iou << " @ep" << best_epoch << ")\n";
        }
    }
    auto t_train_end = std::chrono::steady_clock::now();
    const double train_sec = std::chrono::duration<double>(t_train_end - t_train_start).count();
    std::cout << "Training finished in " << std::fixed << std::setprecision(2) << train_sec << " s.\n";

    // Optional fast video-mask dump mode (512x256 raw RGB24 -> bit-packed binary masks)
    if (video_mode) {
        const fs::path in_bin = argv[3];
        const fs::path out_bin = argv[4];
        constexpr int VW = 512;
        constexpr int VH = 256;
        constexpr size_t FRAME_RGB = static_cast<size_t>(VW) * VH * 3;
        constexpr size_t PACKED = (static_cast<size_t>(VW) * VH) / 8;
        constexpr int CHUNK = 32;

        std::ifstream ifs(in_bin, std::ios::binary);
        if (!ifs) { std::cerr << "Failed to open video raw RGB: " << in_bin << "\n"; return 1; }
        std::ofstream ofs(out_bin, std::ios::binary);

        std::vector<ImageRGB> imgs(CHUNK);
        for (auto& im : imgs) { im.w = VW; im.h = VH; im.rgb.resize(FRAME_RGB); }
        std::vector<std::vector<uint8_t>> packed(CHUNK, std::vector<uint8_t>(PACKED, 0));

        auto tv0 = std::chrono::steady_clock::now();
        int total_f = 0;
        while (true) {
            int n_read = 0;
            for (int i = 0; i < CHUNK; ++i) {
                ifs.read(reinterpret_cast<char*>(imgs[i].rgb.data()), FRAME_RGB);
                if (static_cast<size_t>(ifs.gcount()) == FRAME_RGB) ++n_read;
                else break;
            }
            if (n_read == 0) break;

            #pragma omp parallel for schedule(dynamic)
            for (int i = 0; i < n_read; ++i) {
                std::fill(packed[i].begin(), packed[i].end(), 0);
                for (int y = 0; y < VH; ++y) {
                    for (int x = 0; x < VW; ++x) {
                        if (best_model.predict_pixel_prob(imgs[i], x, y) >= 0.5f) {
                            const int p = y * VW + x;
                            packed[i][p >> 3] |= static_cast<uint8_t>(1u << (p & 7));
                        }
                    }
                }
            }
            for (int i = 0; i < n_read; ++i) {
                ofs.write(reinterpret_cast<const char*>(packed[i].data()), PACKED);
            }
            total_f += n_read;
        }
        const double vsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();
        std::cout << "S0 C++17 MLP segmented " << total_f << " video frames (512x256) in "
                  << std::fixed << std::setprecision(2) << vsec << " s ("
                  << (vsec * 1000.0 / std::max(1, total_f)) << " ms/f parallel CPU)\n";
        return 0;
    }

    // 4. Final evaluation with best Val checkpoint
    DomainSummary res_train = evaluate_dataset(best_model, pov_train);
    DomainSummary res_val = evaluate_dataset(best_model, pov_val, lab3_out / "pov_overlays" / "s0_cpp_mlp_scratch_dev");
    DomainSummary res_test = evaluate_dataset(best_model, pov_test, lab3_out / "pov_overlays" / "s0_cpp_mlp_scratch");

    // 5. Cross-domain test on CamVid Test (233 frames) to expose cabin memorization!
    std::vector<ImageRGB> camvid_test;
    if (fs::exists(camvid_test_dir) && fs::exists(camvid_ann_dir)) {
        std::vector<fs::path> cam_files;
        for (const auto& entry : fs::directory_iterator(camvid_test_dir)) {
            if (entry.path().extension() == ".png") cam_files.push_back(entry.path());
        }
        std::sort(cam_files.begin(), cam_files.end());
        for (const auto& fp : cam_files) {
            ImageRGB img;
            if (load_image_and_mask(fp, camvid_ann_dir / fp.filename(), true, img)) {
                camvid_test.push_back(std::move(img));
            }
        }
    }
    DomainSummary res_camvid = evaluate_dataset(best_model, camvid_test);

    double f038_iou = 0.0;
    for (const auto& [name, fm] : res_val.per_frame) {
        if (name == "frame_038.png") f038_iou = fm.iou;
    }

    std::cout << "\n=== FINAL EVALUATION (Best Val Checkpoint @ Epoch " << best_epoch << ") ===\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  POV Train (24f):      mIoU=" << res_train.mIoU << " | mDice=" << res_train.mDice << "\n";
    std::cout << "  POV Val (6f):         mIoU=" << res_val.mIoU << " | frame_038 IoU=" << f038_iou << "\n";
    std::cout << "  POV Held-out Test 13: mIoU=" << res_test.mIoU << " +/- " << res_test.std_IoU
              << " | mDice=" << res_test.mDice << " | P=" << res_test.Precision
              << " | R=" << res_test.Recall << " | " << std::setprecision(2) << res_test.ms_per_frame << " ms/f CPU\n";
    if (!camvid_test.empty()) {
        std::cout << std::setprecision(4);
        std::cout << "  CamVid Test (" << camvid_test.size() << "f):    mIoU=" << res_camvid.mIoU
                  << " +/- " << res_camvid.std_IoU << " | mDice=" << res_camvid.mDice
                  << " (CROSS-DOMAIN MEMORIZATION TEST!)\n";
    }

    // 6. Save JSON report
    fs::create_directories(lab3_out);
    fs::path json_path = lab3_out / "scratch_cpp_metrics.json";
    std::ofstream jf(json_path);
    jf << "{\n";
    jf << "  \"model\": \"S0_Cpp17_BareBones_MLP\",\n";
    jf << "  \"architecture\": \"Bare-Bones C++17 Patch-MLP (29->64->32->1)\",\n";
    jf << "  \"params\": " << model.param_count() << ",\n";
    jf << "  \"epochs\": " << EPOCHS << ",\n";
    jf << "  \"best_epoch\": " << best_epoch << ",\n";
    jf << "  \"train_seconds_cpu\": " << std::fixed << std::setprecision(2) << train_sec << ",\n";
    jf << "  \"frame_038_val_iou\": " << std::setprecision(5) << f038_iou << ",\n";
    jf << "  \"domains\": {\n";
    jf << "    \"POV_Train24\": "; write_summary_json(jf, res_train, false); jf << ",\n";
    jf << "    \"POV_Val6\": "; write_summary_json(jf, res_val, true); jf << ",\n";
    jf << "    \"POV_Test13\": "; write_summary_json(jf, res_test, true); jf << ",\n";
    jf << "    \"CamVid_Test233\": "; write_summary_json(jf, res_camvid, false); jf << "\n";
    jf << "  },\n";
    jf << "  \"history\": {\n";
    auto dump_vec = [&](const char* key, const std::vector<double>& v, bool comma) {
        jf << "    \"" << key << "\": [";
        for (size_t i = 0; i < v.size(); ++i) {
            jf << std::setprecision(5) << v[i] << (i + 1 < v.size() ? ", " : "");
        }
        jf << "]" << (comma ? "," : "") << "\n";
    };
    dump_vec("train_loss", hist_loss, true);
    dump_vec("train_mIoU", hist_train_iou, true);
    dump_vec("val_mIoU", hist_val_iou, false);
    jf << "  }\n";
    jf << "}\n";
    jf.close();
    std::cout << "Saved " << json_path << "\n";
    return 0;
}

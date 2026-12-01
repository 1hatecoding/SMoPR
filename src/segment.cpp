#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

// ============================================================================
// Core Data Structures & Image I/O (Pure C++17 + stb_image)
// ============================================================================

struct ImageRGB {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> data;  // RGBRGB..., size = w * h * 3
    bool empty() const { return w <= 0 || h <= 0 || data.empty(); }
};

struct Mask {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> data;  // 0 or 255, size = w * h
    bool empty() const { return w <= 0 || h <= 0 || data.empty(); }
};

struct LabPixel {
    float L = 0.0f;  // [0, 100]
    float a = 0.0f;  // [-128, 127]
    float b = 0.0f;  // [-128, 127]
};

struct Metrics {
    double iou = 0.0;
    double dice = 0.0;
    double precision = 0.0;
    double recall = 0.0;
};

// Dev-set (frames 001..039, 30 frames) calibrated CIE L*a*b* asphalt prior.
// Captures the greenish-amber chromatic shift introduced by automotive UV windshield glass,
// cleanly separating exterior asphalt from interior matte-gray dashboard plastic (b* ~ 4.7)
// and surrounding foliage (a* < -14, b* > 20).
struct RoadLabPrior {
    double mu_L = 65.90, sig_L = 5.21;
    double mu_a = -7.04, sig_a = 2.39;
    double mu_b = 12.14, sig_b = 2.42;

    double mahalanobis(double L, double a, double b) const {
        const double zL = (L - mu_L) / sig_L;
        const double za = (a - mu_a) / sig_a;
        const double zb = (b - mu_b) / sig_b;
        return std::sqrt(zL * zL + za * za + zb * zb);
    }
};

constexpr RoadLabPrior kDevRoadPrior{};

ImageRGB load_rgb(const fs::path& path) {
    ImageRGB img;
    int ch = 0;
    unsigned char* raw = stbi_load(path.string().c_str(), &img.w, &img.h, &ch, 3);
    if (!raw) return {};
    img.data.assign(raw, raw + static_cast<size_t>(img.w) * img.h * 3);
    stbi_image_free(raw);
    return img;
}

Mask load_mask(const fs::path& path) {
    Mask m;
    int ch = 0;
    unsigned char* raw = stbi_load(path.string().c_str(), &m.w, &m.h, &ch, 1);
    if (!raw) return {};
    m.data.resize(static_cast<size_t>(m.w) * m.h);
    for (size_t i = 0; i < m.data.size(); ++i) {
        m.data[i] = (raw[i] >= 128) ? 255 : 0;
    }
    stbi_image_free(raw);
    return m;
}

bool save_mask(const fs::path& path, const Mask& m) {
    return stbi_write_png(path.string().c_str(), m.w, m.h, 1, m.data.data(), m.w) != 0;
}

bool save_overlay(const fs::path& path, const ImageRGB& img, const Mask& m,
                  std::array<uint8_t, 3> color = {0, 220, 60}) {
    std::vector<uint8_t> out = img.data;
    const size_t n = static_cast<size_t>(img.w) * img.h;
    for (size_t i = 0; i < n; ++i) {
        if (m.data[i] > 0) {
            out[3 * i + 0] = static_cast<uint8_t>(0.58 * out[3 * i + 0] + 0.42 * color[0]);
            out[3 * i + 1] = static_cast<uint8_t>(0.58 * out[3 * i + 1] + 0.42 * color[1]);
            out[3 * i + 2] = static_cast<uint8_t>(0.58 * out[3 * i + 2] + 0.42 * color[2]);
        }
    }
    return stbi_write_png(path.string().c_str(), img.w, img.h, 3, out.data(), img.w * 3) != 0;
}

Metrics compute_metrics(const Mask& pred, const Mask& gt) {
    if (pred.w != gt.w || pred.h != gt.h) return {};
    double tp = 0.0, fp = 0.0, fn = 0.0;
    for (size_t i = 0; i < pred.data.size(); ++i) {
        const bool p = pred.data[i] > 0;
        const bool g = gt.data[i] > 0;
        if (p && g) tp += 1.0;
        else if (p && !g) fp += 1.0;
        else if (!p && g) fn += 1.0;
    }
    Metrics m;
    m.iou = (tp + fp + fn > 0.0) ? (tp / (tp + fp + fn)) : 0.0;
    m.dice = (2.0 * tp + fp + fn > 0.0) ? (2.0 * tp / (2.0 * tp + fp + fn)) : 0.0;
    m.precision = (tp + fp > 0.0) ? (tp / (tp + fp)) : 0.0;
    m.recall = (tp + fn > 0.0) ? (tp / (tp + fn)) : 0.0;
    return m;
}

// ============================================================================
// Feature Extraction: sRGB -> CIE L*a*b* and Local Sobel Texture
// ============================================================================

inline float srgb_to_linear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline float lab_f(float t) {
    constexpr float delta = 6.0f / 29.0f;
    constexpr float delta3 = delta * delta * delta;
    return (t > delta3) ? std::cbrt(t) : (t / (3.0f * delta * delta) + 4.0f / 29.0f);
}

std::vector<LabPixel> rgb_to_lab(const ImageRGB& img) {
    const int n = img.w * img.h;
    std::vector<LabPixel> lab(n);
    for (int i = 0; i < n; ++i) {
        const float r = srgb_to_linear(img.data[3 * i + 0] / 255.0f);
        const float g = srgb_to_linear(img.data[3 * i + 1] / 255.0f);
        const float b = srgb_to_linear(img.data[3 * i + 2] / 255.0f);

        const float X = (0.4124564f * r + 0.3575761f * g + 0.1804375f * b) / 0.95047f;
        const float Y = (0.2126729f * r + 0.7151522f * g + 0.0721750f * b) / 1.00000f;
        const float Z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * b) / 1.08883f;

        const float fx = lab_f(X);
        const float fy = lab_f(Y);
        const float fz = lab_f(Z);

        lab[i].L = 116.0f * fy - 16.0f;
        lab[i].a = 500.0f * (fx - fy);
        lab[i].b = 200.0f * (fy - fz);
    }
    return lab;
}

std::vector<float> compute_texture_map(const std::vector<LabPixel>& lab, int w, int h, int blur_r = 3) {
    std::vector<float> grad(w * h, 0.0f);
    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            const float tl = lab[(y - 1) * w + (x - 1)].L;
            const float tc = lab[(y - 1) * w + x].L;
            const float tr = lab[(y - 1) * w + (x + 1)].L;
            const float ml = lab[y * w + (x - 1)].L;
            const float mr = lab[y * w + (x + 1)].L;
            const float bl = lab[(y + 1) * w + (x - 1)].L;
            const float bc = lab[(y + 1) * w + x].L;
            const float br = lab[(y + 1) * w + (x + 1)].L;

            const float gx = -tl + tr - 2.0f * ml + 2.0f * mr - bl + br;
            const float gy = -tl - 2.0f * tc - tr + bl + 2.0f * bc + br;
            grad[y * w + x] = std::sqrt(gx * gx + gy * gy) * 0.25f;
        }
    }

    std::vector<float> tmp(w * h, 0.0f);
    for (int y = 0; y < h; ++y) {
        float acc = 0.0f;
        int cnt = 0;
        for (int x = 0; x <= std::min(w - 1, blur_r); ++x) {
            acc += grad[y * w + x];
            ++cnt;
        }
        for (int x = 0; x < w; ++x) {
            tmp[y * w + x] = acc / static_cast<float>(cnt);
            if (x - blur_r >= 0) {
                acc -= grad[y * w + (x - blur_r)];
                --cnt;
            }
            if (x + blur_r + 1 < w) {
                acc += grad[y * w + (x + blur_r + 1)];
                ++cnt;
            }
        }
    }

    std::vector<float> smooth(w * h, 0.0f);
    for (int x = 0; x < w; ++x) {
        float acc = 0.0f;
        int cnt = 0;
        for (int y = 0; y <= std::min(h - 1, blur_r); ++y) {
            acc += tmp[y * w + x];
            ++cnt;
        }
        for (int y = 0; y < h; ++y) {
            smooth[y * w + x] = acc / static_cast<float>(cnt);
            if (y - blur_r >= 0) {
                acc -= tmp[(y - blur_r) * w + x];
                --cnt;
            }
            if (y + blur_r + 1 < h) {
                acc += tmp[(y + blur_r + 1) * w + x];
                ++cnt;
            }
        }
    }
    return smooth;
}

// ============================================================================
// Binary Post-Processing (Disk Morphological Closing, Hole Fill, Component Filter)
// ============================================================================

std::vector<std::pair<int, int>> make_disk_offsets(int radius) {
    std::vector<std::pair<int, int>> off;
    const int r2 = radius * radius;
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            if (dx * dx + dy * dy <= r2) off.emplace_back(dx, dy);
        }
    }
    return off;
}

Mask binary_dilate_disk(const Mask& m, int radius) {
    if (radius <= 0) return m;
    const auto off = make_disk_offsets(radius);
    Mask out{m.w, m.h, std::vector<uint8_t>(m.w * m.h, 0)};
    for (int y = 0; y < m.h; ++y) {
        for (int x = 0; x < m.w; ++x) {
            if (m.data[y * m.w + x] == 0) continue;
            for (const auto& [dx, dy] : off) {
                const int nx = x + dx, ny = y + dy;
                if (nx >= 0 && nx < m.w && ny >= 0 && ny < m.h) {
                    out.data[ny * m.w + nx] = 255;
                }
            }
        }
    }
    return out;
}

Mask binary_erode_disk(const Mask& m, int radius) {
    if (radius <= 0) return m;
    const auto off = make_disk_offsets(radius);
    Mask out{m.w, m.h, std::vector<uint8_t>(m.w * m.h, 0)};
    for (int y = 0; y < m.h; ++y) {
        for (int x = 0; x < m.w; ++x) {
            if (m.data[y * m.w + x] == 0) continue;
            bool ok = true;
            for (const auto& [dx, dy] : off) {
                const int nx = x + dx, ny = y + dy;
                if (nx >= 0 && nx < m.w && ny >= 0 && ny < m.h && m.data[ny * m.w + nx] == 0) {
                    ok = false;
                    break;
                }
            }
            if (ok) out.data[y * m.w + x] = 255;
        }
    }
    return out;
}

Mask binary_close_disk(const Mask& m, int radius) {
    return binary_erode_disk(binary_dilate_disk(m, radius), radius);
}

Mask fill_holes(const Mask& m) {
    const int w = m.w, h = m.h;
    std::vector<uint8_t> visited(w * h, 0);
    std::queue<int> q;
    auto push_if_bg = [&](int x, int y) {
        const int idx = y * w + x;
        if (!visited[idx] && m.data[idx] == 0) {
            visited[idx] = 1;
            q.push(idx);
        }
    };
    for (int x = 0; x < w; ++x) {
        push_if_bg(x, 0);
        push_if_bg(x, h - 1);
    }
    for (int y = 0; y < h; ++y) {
        push_if_bg(0, y);
        push_if_bg(w - 1, y);
    }
    constexpr int dx[4] = {1, -1, 0, 0};
    constexpr int dy[4] = {0, 0, 1, -1};
    while (!q.empty()) {
        const int cur = q.front();
        q.pop();
        const int cx = cur % w, cy = cur / w;
        for (int d = 0; d < 4; ++d) {
            const int nx = cx + dx[d], ny = cy + dy[d];
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) push_if_bg(nx, ny);
        }
    }
    Mask out{w, h, std::vector<uint8_t>(w * h, 0)};
    for (int i = 0; i < w * h; ++i) out.data[i] = visited[i] ? 0 : 255;
    return out;
}

Mask remove_small_components(const Mask& m, int min_area) {
    const int w = m.w, h = m.h;
    std::vector<int> comp(w * h, -1);
    std::vector<int> sizes;
    std::queue<int> q;
    constexpr int dx[4] = {1, -1, 0, 0};
    constexpr int dy[4] = {0, 0, 1, -1};

    for (int i = 0; i < w * h; ++i) {
        if (m.data[i] == 0 || comp[i] != -1) continue;
        const int cid = static_cast<int>(sizes.size());
        int sz = 0;
        comp[i] = cid;
        q.push(i);
        while (!q.empty()) {
            const int cur = q.front();
            q.pop();
            ++sz;
            const int cx = cur % w, cy = cur / w;
            for (int d = 0; d < 4; ++d) {
                const int nx = cx + dx[d], ny = cy + dy[d];
                if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                    const int ni = ny * w + nx;
                    if (m.data[ni] > 0 && comp[ni] == -1) {
                        comp[ni] = cid;
                        q.push(ni);
                    }
                }
            }
        }
        sizes.push_back(sz);
    }

    Mask out{w, h, std::vector<uint8_t>(w * h, 0)};
    for (int i = 0; i < w * h; ++i) {
        if (comp[i] >= 0 && sizes[comp[i]] >= min_area) out.data[i] = 255;
    }
    return out;
}

// ============================================================================
// МЕТОД 1 (Дефолт): Naive Lloyd's K-Means in Raw RGB Space
// ============================================================================

Mask segment_m1_rgb_kmeans(const ImageRGB& img, int K = 5, int max_iters = 15) {
    const int n = img.w * img.h;
    std::vector<std::array<double, 3>> centroids(K);
    for (int k = 0; k < K; ++k) {
        const int idx = ((k + 1) * n) / (K + 1);
        centroids[k] = {
            static_cast<double>(img.data[3 * idx + 0]),
            static_cast<double>(img.data[3 * idx + 1]),
            static_cast<double>(img.data[3 * idx + 2]),
        };
    }

    std::vector<int> labels(n, 0);
    for (int iter = 0; iter < max_iters; ++iter) {
        std::vector<std::array<double, 3>> sums(K, {0.0, 0.0, 0.0});
        std::vector<int> counts(K, 0);
        int changed = 0;

        for (int i = 0; i < n; ++i) {
            const double r = img.data[3 * i + 0];
            const double g = img.data[3 * i + 1];
            const double b = img.data[3 * i + 2];

            int best_k = 0;
            double best_d2 = std::numeric_limits<double>::max();
            for (int k = 0; k < K; ++k) {
                const double dr = r - centroids[k][0];
                const double dg = g - centroids[k][1];
                const double db = b - centroids[k][2];
                const double d2 = dr * dr + dg * dg + db * db;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_k = k;
                }
            }
            if (labels[i] != best_k) {
                labels[i] = best_k;
                ++changed;
            }
            sums[best_k][0] += r;
            sums[best_k][1] += g;
            sums[best_k][2] += b;
            counts[best_k] += 1;
        }
        for (int k = 0; k < K; ++k) {
            if (counts[k] > 0) {
                centroids[k][0] = sums[k][0] / counts[k];
                centroids[k][1] = sums[k][1] / counts[k];
                centroids[k][2] = sums[k][2] / counts[k];
            }
        }
        if (changed == 0) break;
    }

    std::vector<int> seed_votes(K, 0);
    const int y0 = static_cast<int>(img.h * 0.65);
    const int y1 = static_cast<int>(img.h * 0.85);
    const int x0 = static_cast<int>(img.w * 0.25);
    const int x1 = static_cast<int>(img.w * 0.55);
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            seed_votes[labels[y * img.w + x]] += 1;
        }
    }
    const int road_cluster = static_cast<int>(
        std::distance(seed_votes.begin(), std::max_element(seed_votes.begin(), seed_votes.end()))
    );

    Mask mask{img.w, img.h, std::vector<uint8_t>(n, 0)};
    for (int i = 0; i < n; ++i) {
        mask.data[i] = (labels[i] == road_cluster) ? 255 : 0;
    }
    return mask;
}

// ============================================================================
// МЕТОД 2: Feature-Engineered K-Means++ (CIE Lab + Spatial XY + Texture)
//           with Dev-Calibrated Asphalt Prior Cluster Selection
// ============================================================================

struct M2Params {
    int K = 12;            // Dev-tuned via ablation (K in {4..12})
    int max_iters = 20;
    float w_L = 0.8f;
    float w_ab = 2.6f;     // Emphasize chromaticity to separate asphalt vs dashboard vs grass
    float w_x = 12.0f;
    float w_y = 28.0f;
    float w_tex = 1.8f;
};

Mask segment_m2_lab_xy_tex_kmeanspp(const ImageRGB& img, const M2Params& cfg = {}) {
    const int w = img.w, h = img.h, n = w * h;
    const auto lab = rgb_to_lab(img);
    const auto tex = compute_texture_map(lab, w, h, 3);

    std::vector<std::array<float, 6>> feat(n);
    const float inv_w = 1.0f / static_cast<float>(w);
    const float inv_h = 1.0f / static_cast<float>(h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int i = y * w + x;
            feat[i] = {
                cfg.w_L * lab[i].L,
                cfg.w_ab * lab[i].a,
                cfg.w_ab * lab[i].b,
                cfg.w_x * (x * inv_w),
                cfg.w_y * (y * inv_h),
                cfg.w_tex * std::min(tex[i], 25.0f),
            };
        }
    }

    auto sq_dist6 = [](const std::array<float, 6>& u, const std::array<float, 6>& v) {
        float s = 0.0f;
        for (int d = 0; d < 6; ++d) {
            const float diff = u[d] - v[d];
            s += diff * diff;
        }
        return s;
    };

    // Deterministic K-Means++ initialization.
    std::mt19937 rng(42);
    const int stride = 8;
    std::vector<int> sample_ids;
    sample_ids.reserve(n / stride + 1);
    for (int i = 0; i < n; i += stride) sample_ids.push_back(i);

    std::vector<std::array<float, 6>> centroids;
    centroids.reserve(cfg.K);
    centroids.push_back(feat[sample_ids[rng() % sample_ids.size()]]);

    std::vector<double> min_d2(sample_ids.size(), std::numeric_limits<double>::max());
    for (int k = 1; k < cfg.K; ++k) {
        double total_d2 = 0.0;
        for (size_t s = 0; s < sample_ids.size(); ++s) {
            const double d2 = sq_dist6(feat[sample_ids[s]], centroids.back());
            if (d2 < min_d2[s]) min_d2[s] = d2;
            total_d2 += min_d2[s];
        }
        std::uniform_real_distribution<double> dist(0.0, total_d2);
        double target = dist(rng);
        size_t chosen = sample_ids.size() - 1;
        for (size_t s = 0; s < sample_ids.size(); ++s) {
            target -= min_d2[s];
            if (target <= 0.0) {
                chosen = s;
                break;
            }
        }
        centroids.push_back(feat[sample_ids[chosen]]);
    }

    std::vector<int> labels(n, 0);
    for (int iter = 0; iter < cfg.max_iters; ++iter) {
        std::vector<std::array<double, 6>> sums(cfg.K, {0, 0, 0, 0, 0, 0});
        std::vector<int> counts(cfg.K, 0);
        int changed = 0;
        for (int i = 0; i < n; ++i) {
            int best_k = 0;
            float best_d2 = std::numeric_limits<float>::max();
            for (int k = 0; k < cfg.K; ++k) {
                const float d2 = sq_dist6(feat[i], centroids[k]);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_k = k;
                }
            }
            if (labels[i] != best_k) {
                labels[i] = best_k;
                ++changed;
            }
            for (int d = 0; d < 6; ++d) sums[best_k][d] += feat[i][d];
            counts[best_k] += 1;
        }
        for (int k = 0; k < cfg.K; ++k) {
            if (counts[k] > 0) {
                for (int d = 0; d < 6; ++d) {
                    centroids[k][d] = static_cast<float>(sums[k][d] / counts[k]);
                }
            }
        }
        if (changed < n / 1000) break;
    }

    // Select cluster closest to Dev-calibrated asphalt Lab prior + low texture + lower-half support.
    struct ClusterStats {
        double sumL = 0, sumA = 0, sumB = 0, sumTex = 0, sumY = 0;
        int count = 0;
    };
    std::vector<ClusterStats> stats(cfg.K);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int i = y * w + x;
            auto& st = stats[labels[i]];
            st.sumL += lab[i].L;
            st.sumA += lab[i].a;
            st.sumB += lab[i].b;
            st.sumTex += tex[i];
            st.sumY += static_cast<double>(y) / h;
            st.count += 1;
        }
    }

    int best_cluster = 0;
    double best_cost = 1e18;
    for (int k = 0; k < cfg.K; ++k) {
        if (stats[k].count < 500) continue;
        const double mL = stats[k].sumL / stats[k].count;
        const double mA = stats[k].sumA / stats[k].count;
        const double mB = stats[k].sumB / stats[k].count;
        const double mT = stats[k].sumTex / stats[k].count;
        const double mY = stats[k].sumY / stats[k].count;

        if (mY < 0.50) continue;  // Reject top visor / sky / rearview mirror clusters
        const double mahal = kDevRoadPrior.mahalanobis(mL, mA, mB);
        const double cost = mahal + 0.15 * mT + 2.0 * std::abs(mY - 0.80);
        if (cost < best_cost) {
            best_cost = cost;
            best_cluster = k;
        }
    }

    Mask mask{w, h, std::vector<uint8_t>(n, 0)};
    for (int i = 0; i < n; ++i) {
        mask.data[i] = (labels[i] == best_cluster) ? 255 : 0;
    }
    return mask;
}

// ============================================================================
// МЕТОД 3: SLIC Superpixels + Dev-Calibrated Seeded Region Growing on RAG
//           (+ Optional Disk Closing, Hole Filling & Small-Noise Removal)
// ============================================================================

struct M3Params {
    int num_superpixels = 600;     // Dev-tuned via ablation (O(1)/pixel SLIC cost, sharpest road edges)
    float compactness = 18.0f;
    int slic_iters = 7;
    double seed_mahal_max = 1.9;   // High-confidence asphalt seed threshold (Dev-calibrated sigma)
    double grow_mahal_max = 2.6;   // Dev-tuned region-growing gate (blocks dashboard & gravel)
    double local_lab_max = 9.5;    // Neighbor-to-neighbor Lab continuity threshold
    float max_tex = 10.0f;         // Reject rough trees / grass / gravel superpixels
    int close_radius = 0;          // Dev ablation showed fill_holes alone avoids boundary dilation loss
    int min_comp_area = 250;       // Discard tiny stray fragments
    bool apply_postproc = true;
};

struct Superpixel {
    float L = 0.0f, a = 0.0f, b = 0.0f;
    float tex = 0.0f;
    float cx = 0.0f, cy = 0.0f;
    int count = 0;
    std::vector<int> neighbors;
};

Mask segment_m3_slic_region_growing(const ImageRGB& img, const M3Params& cfg = {}) {
    const int w = img.w, h = img.h, n = w * h;
    const auto lab = rgb_to_lab(img);
    const auto tex = compute_texture_map(lab, w, h, 3);

    // 1. Initialize SLIC grid seeds (perturbed to lowest-gradient pixel in 3x3 window).
    const int S = std::max(6, static_cast<int>(std::round(std::sqrt(static_cast<double>(n) / cfg.num_superpixels))));
    std::vector<Superpixel> sp;
    for (int y = S / 2; y < h; y += S) {
        for (int x = S / 2; x < w; x += S) {
            int best_x = x, best_y = y;
            float best_g = std::numeric_limits<float>::max();
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = std::clamp(x + dx, 1, w - 2);
                    const int ny = std::clamp(y + dy, 1, h - 2);
                    const float g = tex[ny * w + nx];
                    if (g < best_g) {
                        best_g = g;
                        best_x = nx;
                        best_y = ny;
                    }
                }
            }
            const LabPixel& lp = lab[best_y * w + best_x];
            Superpixel c;
            c.L = lp.L;
            c.a = lp.a;
            c.b = lp.b;
            c.cx = static_cast<float>(best_x);
            c.cy = static_cast<float>(best_y);
            sp.push_back(c);
        }
    }

    const int K = static_cast<int>(sp.size());
    std::vector<int> labels(n, -1);
    std::vector<float> dists(n, std::numeric_limits<float>::max());
    const float inv_S2 = (cfg.compactness * cfg.compactness) / static_cast<float>(S * S);

    // 2. SLIC local assignment & update.
    for (int iter = 0; iter < cfg.slic_iters; ++iter) {
        std::fill(dists.begin(), dists.end(), std::numeric_limits<float>::max());
        for (int k = 0; k < K; ++k) {
            const int x0 = std::max(0, static_cast<int>(sp[k].cx) - S);
            const int x1 = std::min(w - 1, static_cast<int>(sp[k].cx) + S);
            const int y0 = std::max(0, static_cast<int>(sp[k].cy) - S);
            const int y1 = std::min(h - 1, static_cast<int>(sp[k].cy) + S);

            for (int y = y0; y <= y1; ++y) {
                const float dy = static_cast<float>(y) - sp[k].cy;
                const float dy2 = dy * dy;
                for (int x = x0; x <= x1; ++x) {
                    const int idx = y * w + x;
                    const float dL = lab[idx].L - sp[k].L;
                    const float da = lab[idx].a - sp[k].a;
                    const float db = lab[idx].b - sp[k].b;
                    const float dx = static_cast<float>(x) - sp[k].cx;
                    const float D = (dL * dL + da * da + db * db) + inv_S2 * (dx * dx + dy2);
                    if (D < dists[idx]) {
                        dists[idx] = D;
                        labels[idx] = k;
                    }
                }
            }
        }

        std::vector<double> sumL(K, 0), sumA(K, 0), sumB(K, 0), sumX(K, 0), sumY(K, 0), sumT(K, 0);
        std::vector<int> cnt(K, 0);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const int idx = y * w + x;
                const int k = labels[idx];
                if (k >= 0) {
                    sumL[k] += lab[idx].L;
                    sumA[k] += lab[idx].a;
                    sumB[k] += lab[idx].b;
                    sumT[k] += tex[idx];
                    sumX[k] += x;
                    sumY[k] += y;
                    cnt[k] += 1;
                }
            }
        }
        for (int k = 0; k < K; ++k) {
            sp[k].count = cnt[k];
            if (cnt[k] > 0) {
                const double inv = 1.0 / cnt[k];
                sp[k].L = static_cast<float>(sumL[k] * inv);
                sp[k].a = static_cast<float>(sumA[k] * inv);
                sp[k].b = static_cast<float>(sumB[k] * inv);
                sp[k].tex = static_cast<float>(sumT[k] * inv);
                sp[k].cx = static_cast<float>(sumX[k] * inv);
                sp[k].cy = static_cast<float>(sumY[k] * inv);
            }
        }
    }

    // 3. Build Superpixel Region Adjacency Graph (RAG).
    std::vector<std::unordered_set<int>> adj(K);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int k = labels[y * w + x];
            if (k < 0) continue;
            if (x + 1 < w) {
                const int kr = labels[y * w + (x + 1)];
                if (kr >= 0 && kr != k) {
                    adj[k].insert(kr);
                    adj[kr].insert(k);
                }
            }
            if (y + 1 < h) {
                const int kd = labels[(y + 1) * w + x];
                if (kd >= 0 && kd != k) {
                    adj[k].insert(kd);
                    adj[kd].insert(k);
                }
            }
        }
    }
    for (int k = 0; k < K; ++k) {
        sp[k].neighbors.assign(adj[k].begin(), adj[k].end());
    }

    // 4. Multi-seed initialization using Dev-calibrated asphalt Mahalanobis prior.
    // Allows handling A-pillar-split road scenes (e.g. main windshield + side window) while
    // rejecting top-half sky/mirror (cy < 0.50h) and matte-gray interior dashboard (high Mahal).
    std::vector<uint8_t> is_road(K, 0);
    std::queue<int> q;

    int best_fallback = -1;
    double best_fallback_d = 1e18;

    for (int k = 0; k < K; ++k) {
        if (sp[k].count < 30) continue;
        const float yn = sp[k].cy / h;
        if (yn < 0.52f) continue;  // Below horizon (excludes rearview mirror & warning sticker)
        if (sp[k].tex > cfg.max_tex * 0.85f) continue;

        const double d_prior = kDevRoadPrior.mahalanobis(sp[k].L, sp[k].a, sp[k].b);
        if (d_prior < best_fallback_d) {
            best_fallback_d = d_prior;
            best_fallback = k;
        }
        if (d_prior <= cfg.seed_mahal_max) {
            is_road[k] = 1;
            q.push(k);
        }
    }
    if (q.empty() && best_fallback >= 0) {
        is_road[best_fallback] = 1;
        q.push(best_fallback);
    }

    // 5. Seeded Region Growing over RAG: grows smoothly along connected asphalt superpixels.
    while (!q.empty()) {
        const int u = q.front();
        q.pop();
        for (int v : sp[u].neighbors) {
            if (is_road[v] || sp[v].count == 0) continue;
            if (sp[v].cy < 0.42f * h) continue;  // Upper sky/visor safety cutoff
            if (sp[v].tex > cfg.max_tex) continue;

            const double d_prior = kDevRoadPrior.mahalanobis(sp[v].L, sp[v].a, sp[v].b);
            const double dL = sp[v].L - sp[u].L;
            const double da = 1.6 * (sp[v].a - sp[u].a);
            const double db = 1.6 * (sp[v].b - sp[u].b);
            const double d_local = std::sqrt(dL * dL + da * da + db * db);

            if (d_prior <= cfg.grow_mahal_max && d_local <= cfg.local_lab_max) {
                is_road[v] = 1;
                q.push(v);
            }
        }
    }

    Mask raw_mask{w, h, std::vector<uint8_t>(n, 0)};
    for (int i = 0; i < n; ++i) {
        const int k = labels[i];
        if (k >= 0 && is_road[k]) raw_mask.data[i] = 255;
    }

    if (!cfg.apply_postproc) {
        return raw_mask;
    }

    // 6. Post-processing: Disk Morphological Closing + Hole Filling + Small-Component Filtering.
    Mask closed = binary_close_disk(raw_mask, cfg.close_radius);
    Mask filled = fill_holes(closed);
    return remove_small_components(filled, cfg.min_comp_area);
}

// ============================================================================
// Evaluation Harness: Chronological Dev/Test Benchmark & Ablation Runner
// ============================================================================

struct FrameItem {
    fs::path path;
    std::string name;
    int frame_num = 0;
    bool is_test = false;  // Chronological split: frame_001..039 = Dev (30), frame_040..054 = Test (13)
    ImageRGB img;
    Mask gt;
};

struct AggMetrics {
    double iou = 0, dice = 0, prec = 0, rec = 0, ms = 0;
    int n = 0;
    void add(const Metrics& m, double t_ms) {
        iou += m.iou;
        dice += m.dice;
        prec += m.precision;
        rec += m.recall;
        ms += t_ms;
        ++n;
    }
    double avg_iou() const { return n ? iou / n : 0; }
    double avg_dice() const { return n ? dice / n : 0; }
    double avg_prec() const { return n ? prec / n : 0; }
    double avg_rec() const { return n ? rec / n : 0; }
    double avg_ms() const { return n ? ms / n : 0; }
};

int parse_frame_number(const std::string& stem) {
    const auto pos = stem.rfind('_');
    if (pos == std::string::npos) return 0;
    try {
        return std::stoi(stem.substr(pos + 1));
    } catch (...) {
        return 0;
    }
}

std::vector<FrameItem> load_dataset(const fs::path& frames_dir, const fs::path& masks_gt_dir) {
    std::vector<fs::path> paths;
    for (const auto& entry : fs::directory_iterator(frames_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".png") {
            paths.push_back(entry.path());
        }
    }
    std::sort(paths.begin(), paths.end());

    std::vector<FrameItem> items;
    for (const auto& p : paths) {
        FrameItem item;
        item.path = p;
        item.name = p.filename().string();
        item.frame_num = parse_frame_number(p.stem().string());
        item.is_test = (item.frame_num >= 40);
        item.img = load_rgb(p);
        const fs::path gt_p = masks_gt_dir / p.filename();
        if (fs::exists(gt_p)) {
            item.gt = load_mask(gt_p);
        }
        if (!item.img.empty()) items.push_back(std::move(item));
    }
    return items;
}

void print_summary_row(const std::string& label, const AggMetrics& dev, const AggMetrics& test, const AggMetrics& all) {
    std::cout << std::left << std::setw(28) << label
              << " | Dev mIoU: " << std::fixed << std::setprecision(4) << dev.avg_iou()
              << " | Test mIoU: " << test.avg_iou()
              << " | All mIoU: " << all.avg_iou()
              << " | All mDice: " << all.avg_dice()
              << " | Prec: " << all.avg_prec()
              << " | Rec: " << all.avg_rec()
              << " | " << std::setprecision(1) << all.avg_ms() << " ms\n";
}

void run_ablation(const std::vector<FrameItem>& dataset, const fs::path& output_dir) {
    std::ofstream csv(output_dir / "ablation.csv");
    csv << "experiment,param_name,param_value,dev_mIoU,dev_mDice,dev_precision,dev_recall,avg_ms\n";

    std::cout << "\n=== HYPERPARAMETER ABLATION (Dev Set Only: 30 frames) ===\n";

    // 1. M2: vary K
    for (int K : {4, 6, 8, 9, 10, 12}) {
        M2Params cfg;
        cfg.K = K;
        AggMetrics dev;
        for (const auto& item : dataset) {
            if (item.is_test || item.gt.empty()) continue;
            const auto t0 = std::chrono::steady_clock::now();
            const Mask pred = segment_m2_lab_xy_tex_kmeanspp(item.img, cfg);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            dev.add(compute_metrics(pred, item.gt), ms);
        }
        std::cout << "M2_K=" << K << " | Dev mIoU=" << std::fixed << std::setprecision(4) << dev.avg_iou()
                  << " | mDice=" << dev.avg_dice() << " | Prec=" << dev.avg_prec()
                  << " | Rec=" << dev.avg_rec() << " | " << std::setprecision(1) << dev.avg_ms() << " ms\n";
        csv << "M2_KMeansPP,K," << K << "," << dev.avg_iou() << "," << dev.avg_dice() << ","
            << dev.avg_prec() << "," << dev.avg_rec() << "," << dev.avg_ms() << "\n";
    }

    // 2. M3: vary num_superpixels
    for (int nsp : {150, 250, 400, 600}) {
        M3Params cfg;
        cfg.num_superpixels = nsp;
        AggMetrics dev;
        for (const auto& item : dataset) {
            if (item.is_test || item.gt.empty()) continue;
            const auto t0 = std::chrono::steady_clock::now();
            const Mask pred = segment_m3_slic_region_growing(item.img, cfg);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            dev.add(compute_metrics(pred, item.gt), ms);
        }
        std::cout << "M3_Nsp=" << nsp << " | Dev mIoU=" << std::fixed << std::setprecision(4) << dev.avg_iou()
                  << " | mDice=" << dev.avg_dice() << " | Prec=" << dev.avg_prec()
                  << " | Rec=" << dev.avg_rec() << " | " << std::setprecision(1) << dev.avg_ms() << " ms\n";
        csv << "M3_SLIC_RG,num_superpixels," << nsp << "," << dev.avg_iou() << "," << dev.avg_dice() << ","
            << dev.avg_prec() << "," << dev.avg_rec() << "," << dev.avg_ms() << "\n";
    }

    // 3. M3: vary grow_mahal_max
    for (double gm : {2.2, 2.6, 3.1, 3.6, 4.2}) {
        M3Params cfg;
        cfg.grow_mahal_max = gm;
        AggMetrics dev;
        for (const auto& item : dataset) {
            if (item.is_test || item.gt.empty()) continue;
            const auto t0 = std::chrono::steady_clock::now();
            const Mask pred = segment_m3_slic_region_growing(item.img, cfg);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            dev.add(compute_metrics(pred, item.gt), ms);
        }
        std::cout << "M3_GrowMahal=" << gm << " | Dev mIoU=" << std::fixed << std::setprecision(4) << dev.avg_iou()
                  << " | mDice=" << dev.avg_dice() << " | Prec=" << dev.avg_prec()
                  << " | Rec=" << dev.avg_rec() << " | " << std::setprecision(1) << dev.avg_ms() << " ms\n";
        csv << "M3_SLIC_RG,grow_mahal_max," << gm << "," << dev.avg_iou() << "," << dev.avg_dice() << ","
            << dev.avg_prec() << "," << dev.avg_rec() << "," << dev.avg_ms() << "\n";
    }

    // 4. M3: vary disk closing radius
    for (int rad : {0, 2, 4, 6, 9}) {
        M3Params cfg;
        cfg.close_radius = rad;
        AggMetrics dev;
        for (const auto& item : dataset) {
            if (item.is_test || item.gt.empty()) continue;
            const auto t0 = std::chrono::steady_clock::now();
            const Mask pred = segment_m3_slic_region_growing(item.img, cfg);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            dev.add(compute_metrics(pred, item.gt), ms);
        }
        std::cout << "M3_CloseRad=" << rad << " | Dev mIoU=" << std::fixed << std::setprecision(4) << dev.avg_iou()
                  << " | mDice=" << dev.avg_dice() << " | Prec=" << dev.avg_prec()
                  << " | Rec=" << dev.avg_rec() << " | " << std::setprecision(1) << dev.avg_ms() << " ms\n";
        csv << "M3_SLIC_RG,close_radius," << rad << "," << dev.avg_iou() << "," << dev.avg_dice() << ","
            << dev.avg_prec() << "," << dev.avg_rec() << "," << dev.avg_ms() << "\n";
    }

    std::cout << "Saved ablation results to " << (output_dir / "ablation.csv") << "\n";
}

int main(int argc, char** argv) {
    bool do_ablation = false;
    fs::path frames_dir = "frames";
    fs::path output_dir = "output";
    fs::path masks_gt_dir = "masks_gt";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--ablation") {
            do_ablation = true;
        } else if (i == 1) {
            frames_dir = arg;
        } else if (i == 2) {
            output_dir = arg;
        } else if (i == 3) {
            masks_gt_dir = arg;
        }
    }

    if (!fs::exists(frames_dir)) {
        std::cerr << "Error: frames directory not found: " << frames_dir << '\n';
        return 1;
    }
    fs::create_directories(output_dir);

    const auto dataset = load_dataset(frames_dir, masks_gt_dir);
    if (dataset.empty()) {
        std::cerr << "No PNG frames found in " << frames_dir << '\n';
        return 1;
    }

    int n_dev = 0, n_test = 0;
    for (const auto& it : dataset) (it.is_test ? n_test : n_dev) += 1;
    std::cout << "Loaded " << dataset.size() << " frames (Dev: " << n_dev
              << ", Held-out Test: " << n_test << ")\n\n";

    if (do_ablation) {
        run_ablation(dataset, output_dir);
        return 0;
    }

    std::ofstream csv(output_dir / "metrics.csv");
    csv << "frame,split,method,iou,dice,precision,recall,time_ms\n";

    AggMetrics m1_dev, m1_test, m1_all;
    AggMetrics m2_dev, m2_test, m2_all;
    AggMetrics m3a_dev, m3a_test, m3a_all;
    AggMetrics m3b_dev, m3b_test, m3b_all;

    M2Params m2_cfg;
    M3Params m3a_cfg;
    m3a_cfg.apply_postproc = false;
    M3Params m3b_cfg;
    m3b_cfg.apply_postproc = true;

    for (const auto& item : dataset) {
        const std::string stem = item.path.stem().string();
        const std::string split = item.is_test ? "test" : "dev";

        auto eval_and_log = [&](const std::string& mname, const std::string& suffix,
                                const Mask& pred, double ms,
                                AggMetrics& ad, AggMetrics& at, AggMetrics& aa,
                                std::array<uint8_t, 3> color) {
            save_mask(output_dir / (stem + "_" + suffix + "_mask.png"), pred);
            save_overlay(output_dir / (stem + "_" + suffix + "_overlay.png"), item.img, pred, color);
            if (!item.gt.empty()) {
                const Metrics m = compute_metrics(pred, item.gt);
                (item.is_test ? at : ad).add(m, ms);
                aa.add(m, ms);
                csv << item.name << "," << split << "," << mname << ","
                    << std::fixed << std::setprecision(5)
                    << m.iou << "," << m.dice << "," << m.precision << "," << m.recall << ","
                    << std::setprecision(2) << ms << "\n";
            }
        };

        {
            const auto t0 = std::chrono::steady_clock::now();
            const Mask pred = segment_m1_rgb_kmeans(item.img, 5, 15);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            eval_and_log("M1_RGB_KMeans", "m1", pred, ms, m1_dev, m1_test, m1_all, {255, 140, 0});
        }
        {
            const auto t0 = std::chrono::steady_clock::now();
            const Mask pred = segment_m2_lab_xy_tex_kmeanspp(item.img, m2_cfg);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            eval_and_log("M2_LabXYTex_KMeansPP", "m2", pred, ms, m2_dev, m2_test, m2_all, {0, 180, 255});
        }
        {
            const auto t0 = std::chrono::steady_clock::now();
            const Mask pred = segment_m3_slic_region_growing(item.img, m3a_cfg);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            eval_and_log("M3a_SLIC_RG_Raw", "m3a", pred, ms, m3a_dev, m3a_test, m3a_all, {160, 100, 255});
        }
        {
            const auto t0 = std::chrono::steady_clock::now();
            const Mask pred = segment_m3_slic_region_growing(item.img, m3b_cfg);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            eval_and_log("M3b_SLIC_RG_Post", "m3b", pred, ms, m3b_dev, m3b_test, m3b_all, {0, 220, 80});
        }
    }

    std::cout << "=== BENCHMARK SUMMARY ===\n";
    print_summary_row("M1: RGB K-Means (Base)", m1_dev, m1_test, m1_all);
    print_summary_row("M2: Lab+XY+Tex K-Means++", m2_dev, m2_test, m2_all);
    print_summary_row("M3a: SLIC + RG (Raw)", m3a_dev, m3a_test, m3a_all);
    print_summary_row("M3b: SLIC + RG + Post", m3b_dev, m3b_test, m3b_all);
    std::cout << "\nDetailed per-frame metrics saved to " << (output_dir / "metrics.csv") << "\n";
    return 0;
}

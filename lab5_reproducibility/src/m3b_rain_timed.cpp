// Exact Lab 1 M3b (Pure C++17 SLIC N_sp=600 + Mahalanobis RAG + Topological Post-Proc)
// at native 640x320 resolution, timed sequentially per frame for genuine CPU latency & FPS.
// Reads raw 640x320 RGB24 frames from ffmpeg pipe and writes:
//   1. bit-packed masks (640*320/8 = 25,600 bytes/frame)
//   2. float64 per-frame CPU latency in milliseconds (8 bytes/frame)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct LabPixel {
    float L = 0.0f, a = 0.0f, b = 0.0f;
};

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

inline float srgb_to_linear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline float lab_f(float t) {
    constexpr float delta = 6.0f / 29.0f;
    constexpr float delta3 = delta * delta * delta;
    return (t > delta3) ? std::cbrt(t) : (t / (3.0f * delta * delta) + 4.0f / 29.0f);
}

std::vector<LabPixel> rgb_to_lab(const uint8_t* rgb, int w, int h) {
    const int n = w * h;
    std::vector<LabPixel> lab(n);
    for (int i = 0; i < n; ++i) {
        const float r = srgb_to_linear(rgb[3 * i + 0] / 255.0f);
        const float g = srgb_to_linear(rgb[3 * i + 1] / 255.0f);
        const float b = srgb_to_linear(rgb[3 * i + 2] / 255.0f);
        const float X = (0.4124564f * r + 0.3575761f * g + 0.1804375f * b) / 0.95047f;
        const float Y = (0.2126729f * r + 0.7151522f * g + 0.0721750f * b) / 1.00000f;
        const float Z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * b) / 1.08883f;
        const float fx = lab_f(X), fy = lab_f(Y), fz = lab_f(Z);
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
        for (int x = 0; x <= std::min(w - 1, blur_r); ++x) { acc += grad[y * w + x]; ++cnt; }
        for (int x = 0; x < w; ++x) {
            tmp[y * w + x] = acc / static_cast<float>(cnt);
            if (x - blur_r >= 0) { acc -= grad[y * w + (x - blur_r)]; --cnt; }
            if (x + blur_r + 1 < w) { acc += grad[y * w + (x + blur_r + 1)]; ++cnt; }
        }
    }
    std::vector<float> smooth(w * h, 0.0f);
    for (int x = 0; x < w; ++x) {
        float acc = 0.0f;
        int cnt = 0;
        for (int y = 0; y <= std::min(h - 1, blur_r); ++y) { acc += tmp[y * w + x]; ++cnt; }
        for (int y = 0; y < h; ++y) {
            smooth[y * w + x] = acc / static_cast<float>(cnt);
            if (y - blur_r >= 0) { acc -= tmp[(y - blur_r) * w + x]; --cnt; }
            if (y + blur_r + 1 < h) { acc += tmp[(y + blur_r + 1) * w + x]; ++cnt; }
        }
    }
    return smooth;
}

std::vector<uint8_t> fill_holes(const std::vector<uint8_t>& mask, int w, int h) {
    const int n = w * h;
    std::vector<uint8_t> exterior(n, 0);
    std::queue<int> q;
    auto push = [&](int x, int y) {
        const int idx = y * w + x;
        if (!mask[idx] && !exterior[idx]) { exterior[idx] = 1; q.push(idx); }
    };
    for (int x = 0; x < w; ++x) { push(x, 0); push(x, h - 1); }
    for (int y = 0; y < h; ++y) { push(0, y); push(w - 1, y); }
    constexpr int dx[4] = {-1, 1, 0, 0};
    constexpr int dy[4] = {0, 0, -1, 1};
    while (!q.empty()) {
        const int idx = q.front(); q.pop();
        const int cx = idx % w, cy = idx / w;
        for (int d = 0; d < 4; ++d) {
            const int nx = cx + dx[d], ny = cy + dy[d];
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) push(nx, ny);
        }
    }
    std::vector<uint8_t> out(n, 0);
    for (int i = 0; i < n; ++i) out[i] = exterior[i] ? 0 : 1;
    return out;
}

std::vector<uint8_t> remove_small_components(const std::vector<uint8_t>& mask, int w, int h, int min_area) {
    const int n = w * h;
    std::vector<uint8_t> vis(n, 0), out(n, 0);
    constexpr int dx[4] = {-1, 1, 0, 0};
    constexpr int dy[4] = {0, 0, -1, 1};
    std::vector<int> comp;
    std::queue<int> q;
    for (int i = 0; i < n; ++i) {
        if (!mask[i] || vis[i]) continue;
        comp.clear();
        vis[i] = 1; q.push(i);
        while (!q.empty()) {
            const int cur = q.front(); q.pop();
            comp.push_back(cur);
            const int cx = cur % w, cy = cur / w;
            for (int d = 0; d < 4; ++d) {
                const int nx = cx + dx[d], ny = cy + dy[d];
                if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                    const int ni = ny * w + nx;
                    if (mask[ni] && !vis[ni]) { vis[ni] = 1; q.push(ni); }
                }
            }
        }
        if (static_cast<int>(comp.size()) >= min_area) {
            for (int idx : comp) out[idx] = 1;
        }
    }
    return out;
}

struct Superpixel {
    float L = 0, a = 0, b = 0, cx = 0, cy = 0, tex = 0;
    int count = 0;
    std::vector<int> neighbors;
};

// Exact Lab 1 M3b parameters at 640x320 (N_sp = 600, m = 18.0, 7 iters, min_area = 250)
std::vector<uint8_t> segment_road_m3b(const uint8_t* rgb, int w, int h) {
    const auto lab = rgb_to_lab(rgb, w, h);
    const auto tex = compute_texture_map(lab, w, h, 3);
    const int n = w * h;
    const int num_sp = 600;
    const float compactness = 18.0f;
    const int S = std::max(4, static_cast<int>(std::round(std::sqrt(static_cast<double>(n) / num_sp))));

    struct Center { float L, a, b, x, y; };
    std::vector<Center> centers;
    for (int y = S / 2; y < h; y += S) {
        for (int x = S / 2; x < w; x += S) {
            int bx = x, by = y;
            float best_g = std::numeric_limits<float>::max();
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = std::clamp(x + dx, 1, w - 2);
                    const int ny = std::clamp(y + dy, 1, h - 2);
                    const float gx = lab[ny * w + (nx + 1)].L - lab[ny * w + (nx - 1)].L;
                    const float gy = lab[(ny + 1) * w + nx].L - lab[(ny - 1) * w + nx].L;
                    const float g = gx * gx + gy * gy;
                    if (g < best_g) { best_g = g; bx = nx; by = ny; }
                }
            }
            const auto& p = lab[by * w + bx];
            centers.push_back({p.L, p.a, p.b, static_cast<float>(bx), static_cast<float>(by)});
        }
    }

    const int K = static_cast<int>(centers.size());
    std::vector<int> labels(n, -1);
    std::vector<float> dists(n, std::numeric_limits<float>::max());
    const float inv_S2 = 1.0f / static_cast<float>(S * S);
    const float m2 = compactness * compactness;

    for (int iter = 0; iter < 7; ++iter) {
        std::fill(dists.begin(), dists.end(), std::numeric_limits<float>::max());
        for (int k = 0; k < K; ++k) {
            const auto& c = centers[k];
            const int x0 = std::max(0, static_cast<int>(c.x) - S);
            const int x1 = std::min(w - 1, static_cast<int>(c.x) + S);
            const int y0 = std::max(0, static_cast<int>(c.y) - S);
            const int y1 = std::min(h - 1, static_cast<int>(c.y) + S);
            for (int y = y0; y <= y1; ++y) {
                const float dy = static_cast<float>(y) - c.y;
                for (int x = x0; x <= x1; ++x) {
                    const int idx = y * w + x;
                    const float dx = static_cast<float>(x) - c.x;
                    const float dL = lab[idx].L - c.L;
                    const float da = lab[idx].a - c.a;
                    const float db = lab[idx].b - c.b;
                    const float d_lab = dL * dL + da * da + db * db;
                    const float d_xy = dx * dx + dy * dy;
                    const float D = d_lab + m2 * d_xy * inv_S2;
                    if (D < dists[idx]) { dists[idx] = D; labels[idx] = k; }
                }
            }
        }
        std::vector<double> sL(K, 0), sa(K, 0), sb(K, 0), sx(K, 0), sy(K, 0);
        std::vector<int> cnt(K, 0);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const int k = labels[y * w + x];
                if (k >= 0) {
                    sL[k] += lab[y * w + x].L;
                    sa[k] += lab[y * w + x].a;
                    sb[k] += lab[y * w + x].b;
                    sx[k] += x; sy[k] += y; cnt[k]++;
                }
            }
        }
        for (int k = 0; k < K; ++k) {
            if (cnt[k] > 0) {
                centers[k] = {
                    static_cast<float>(sL[k] / cnt[k]), static_cast<float>(sa[k] / cnt[k]),
                    static_cast<float>(sb[k] / cnt[k]), static_cast<float>(sx[k] / cnt[k]),
                    static_cast<float>(sy[k] / cnt[k])
                };
            }
        }
    }

    std::vector<Superpixel> sp(K);
    std::vector<double> sL(K, 0), sa(K, 0), sb(K, 0), sx(K, 0), sy(K, 0), st(K, 0);
    std::vector<std::unordered_set<int>> adj(K);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int idx = y * w + x;
            const int k = labels[idx];
            if (k < 0) continue;
            sL[k] += lab[idx].L; sa[k] += lab[idx].a; sb[k] += lab[idx].b;
            sx[k] += x; sy[k] += y; st[k] += tex[idx]; sp[k].count++;
            if (x + 1 < w && labels[idx + 1] != k && labels[idx + 1] >= 0) {
                adj[k].insert(labels[idx + 1]); adj[labels[idx + 1]].insert(k);
            }
            if (y + 1 < h && labels[idx + w] != k && labels[idx + w] >= 0) {
                adj[k].insert(labels[idx + w]); adj[labels[idx + w]].insert(k);
            }
        }
    }
    for (int k = 0; k < K; ++k) {
        if (sp[k].count > 0) {
            sp[k].L = static_cast<float>(sL[k] / sp[k].count);
            sp[k].a = static_cast<float>(sa[k] / sp[k].count);
            sp[k].b = static_cast<float>(sb[k] / sp[k].count);
            sp[k].cx = static_cast<float>(sx[k] / sp[k].count);
            sp[k].cy = static_cast<float>(sy[k] / sp[k].count);
            sp[k].tex = static_cast<float>(st[k] / sp[k].count);
        }
        sp[k].neighbors.assign(adj[k].begin(), adj[k].end());
    }

    std::vector<uint8_t> is_road(K, 0);
    std::queue<int> q;
    const double seed_mahal_max = 1.9;
    const double grow_mahal_max = 2.6;
    const double local_lab_max = 9.5;
    const float max_tex = 10.0f;

    for (int k = 0; k < K; ++k) {
        if (sp[k].count == 0) continue;
        if (sp[k].cy < 0.48f * h || sp[k].cy > 0.86f * h) continue;
        if (sp[k].cx < 0.14f * w || sp[k].cx > 0.86f * w) continue;
        if (sp[k].tex > max_tex) continue;
        if (kDevRoadPrior.mahalanobis(sp[k].L, sp[k].a, sp[k].b) <= seed_mahal_max) {
            is_road[k] = 1; q.push(k);
        }
    }
    if (q.empty()) {
        int best_k = -1; double best_d = 1e9;
        for (int k = 0; k < K; ++k) {
            if (sp[k].count == 0 || sp[k].cy < 0.45f * h || sp[k].cy > 0.88f * h) continue;
            const double d = kDevRoadPrior.mahalanobis(sp[k].L, sp[k].a, sp[k].b);
            if (d < best_d) { best_d = d; best_k = k; }
        }
        if (best_k >= 0 && best_d <= 3.0) { is_road[best_k] = 1; q.push(best_k); }
    }
    while (!q.empty()) {
        const int u = q.front(); q.pop();
        for (int v : sp[u].neighbors) {
            if (is_road[v] || sp[v].count == 0) continue;
            if (sp[v].cy < 0.42f * h || sp[v].tex > max_tex) continue;
            const double d_prior = kDevRoadPrior.mahalanobis(sp[v].L, sp[v].a, sp[v].b);
            const double dL = sp[v].L - sp[u].L;
            const double da = 1.6 * (sp[v].a - sp[u].a);
            const double db = 1.6 * (sp[v].b - sp[u].b);
            const double d_local = std::sqrt(dL * dL + da * da + db * db);
            if (d_prior <= grow_mahal_max && d_local <= local_lab_max) {
                is_road[v] = 1; q.push(v);
            }
        }
    }

    std::vector<uint8_t> raw(n, 0);
    for (int i = 0; i < n; ++i) {
        const int k = labels[i];
        if (k >= 0 && is_road[k]) raw[i] = 1;
    }
    auto filled = fill_holes(raw, w, h);
    return remove_small_components(filled, w, h, 250);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: m3b_rain_timed <in_raw_640x320_rgb24.bin> <out_masks.bin> <out_times_ms.bin>\n";
        return 1;
    }
    const std::string in_path = argv[1];
    const std::string out_masks = argv[2];
    const std::string out_times = argv[3];

    constexpr int W = 640;
    constexpr int H = 320;
    constexpr size_t FRAME_BYTES = static_cast<size_t>(W) * H * 3;
    constexpr size_t PACKED_BYTES = (static_cast<size_t>(W) * H) / 8;

    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) { std::cerr << "Cannot open input: " << in_path << "\n"; return 1; }
    std::ofstream ofs_m(out_masks, std::ios::binary);
    std::ofstream ofs_t(out_times, std::ios::binary);

    std::vector<uint8_t> rgb(FRAME_BYTES);
    std::vector<uint8_t> packed(PACKED_BYTES, 0);

    int n_frames = 0;
    double sum_ms = 0.0;
    // Warm-up on first frame (peek & rewind)
    if (ifs.read(reinterpret_cast<char*>(rgb.data()), FRAME_BYTES)) {
        for (int w = 0; w < 3; ++w) {
            auto dummy = segment_road_m3b(rgb.data(), W, H);
            (void)dummy;
        }
        ifs.clear();
        ifs.seekg(0, std::ios::beg);
    }

    while (ifs.read(reinterpret_cast<char*>(rgb.data()), FRAME_BYTES)) {
        const auto t0 = std::chrono::steady_clock::now();
        auto mask = segment_road_m3b(rgb.data(), W, H);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        std::fill(packed.begin(), packed.end(), 0);
        for (int p = 0; p < W * H; ++p) {
            if (mask[p]) packed[p >> 3] |= static_cast<uint8_t>(1u << (p & 7));
        }
        ofs_m.write(reinterpret_cast<const char*>(packed.data()), PACKED_BYTES);
        ofs_t.write(reinterpret_cast<const char*>(&ms), sizeof(double));
        sum_ms += ms;
        ++n_frames;
    }

    const double mean_ms = sum_ms / std::max(1, n_frames);
    std::cout << "Lab 1 M3b (640x320 Pure C++17): " << n_frames << " frames | mean = "
              << std::fixed << std::setprecision(2) << mean_ms << " ms/f ("
              << (1000.0 / std::max(0.01, mean_ms)) << " FPS CPU)\n";
    return 0;
}

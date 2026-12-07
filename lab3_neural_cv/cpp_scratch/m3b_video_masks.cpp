// Fast OpenMP-parallel Lab 1 M3b (SLIC + Mahalanobis RAG + Post) video mask dumper.
// Reads raw 320x160 RGB frames from ffmpeg pipe and writes 1-byte/pixel (0 or 1)
// bit-packed masks (320*160/8 = 6400 bytes/frame) for side-by-side demo video.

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
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#define POPEN _popen
#define PCLOSE _pclose
#else
#define POPEN popen
#define PCLOSE pclose
#endif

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

std::vector<float> compute_texture_map(const std::vector<LabPixel>& lab, int w, int h, int blur_r = 2) {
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

std::vector<uint8_t> fill_holes(const std::vector<uint8_t>& m, int w, int h) {
    std::vector<uint8_t> visited(w * h, 0);
    std::queue<int> q;
    auto push_if_bg = [&](int x, int y) {
        const int idx = y * w + x;
        if (!visited[idx] && m[idx] == 0) { visited[idx] = 1; q.push(idx); }
    };
    for (int x = 0; x < w; ++x) { push_if_bg(x, 0); push_if_bg(x, h - 1); }
    for (int y = 0; y < h; ++y) { push_if_bg(0, y); push_if_bg(w - 1, y); }
    constexpr int dx[4] = {1, -1, 0, 0};
    constexpr int dy[4] = {0, 0, 1, -1};
    while (!q.empty()) {
        const int cur = q.front(); q.pop();
        const int cx = cur % w, cy = cur / w;
        for (int d = 0; d < 4; ++d) {
            const int nx = cx + dx[d], ny = cy + dy[d];
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) push_if_bg(nx, ny);
        }
    }
    std::vector<uint8_t> out(w * h, 0);
    for (int i = 0; i < w * h; ++i) out[i] = visited[i] ? 0 : 1;
    return out;
}

std::vector<uint8_t> remove_small_components(const std::vector<uint8_t>& m, int w, int h, int min_area) {
    std::vector<int> comp(w * h, -1);
    std::vector<int> sizes;
    std::queue<int> q;
    constexpr int dx[4] = {1, -1, 0, 0};
    constexpr int dy[4] = {0, 0, 1, -1};
    for (int i = 0; i < w * h; ++i) {
        if (m[i] == 0 || comp[i] != -1) continue;
        const int cid = static_cast<int>(sizes.size());
        int sz = 0;
        comp[i] = cid; q.push(i);
        while (!q.empty()) {
            const int cur = q.front(); q.pop(); ++sz;
            const int cx = cur % w, cy = cur / w;
            for (int d = 0; d < 4; ++d) {
                const int nx = cx + dx[d], ny = cy + dy[d];
                if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                    const int ni = ny * w + nx;
                    if (m[ni] > 0 && comp[ni] == -1) { comp[ni] = cid; q.push(ni); }
                }
            }
        }
        sizes.push_back(sz);
    }
    std::vector<uint8_t> out(w * h, 0);
    for (int i = 0; i < w * h; ++i) {
        if (comp[i] >= 0 && sizes[comp[i]] >= min_area) out[i] = 1;
    }
    return out;
}

struct Superpixel {
    float L = 0, a = 0, b = 0, tex = 0, cx = 0, cy = 0;
    int count = 0;
    std::vector<int> neighbors;
};

std::vector<uint8_t> segment_road_m3b(const uint8_t* rgb, int w, int h) {
    const auto lab = rgb_to_lab(rgb, w, h);
    const auto tex = compute_texture_map(lab, w, h, 2);

    const int n = w * h;
    constexpr int num_superpixels = 250;
    constexpr float compactness = 18.0f;
    constexpr int slic_iters = 6;
    constexpr double seed_mahal_max = 1.9;
    constexpr double grow_mahal_max = 2.6;
    constexpr double local_lab_max = 9.5;
    constexpr float max_tex = 10.5f;

    const int S = std::max(5, static_cast<int>(std::round(std::sqrt(static_cast<double>(n) / num_superpixels))));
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
                    if (g < best_g) { best_g = g; best_x = nx; best_y = ny; }
                }
            }
            const LabPixel& lp = lab[best_y * w + best_x];
            Superpixel c;
            c.L = lp.L; c.a = lp.a; c.b = lp.b;
            c.cx = static_cast<float>(best_x); c.cy = static_cast<float>(best_y);
            sp.push_back(c);
        }
    }

    const int K = static_cast<int>(sp.size());
    std::vector<int> labels(n, -1);
    std::vector<float> dists(n, std::numeric_limits<float>::max());
    const float inv_S2 = (compactness * compactness) / static_cast<float>(S * S);

    for (int iter = 0; iter < slic_iters; ++iter) {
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
                    if (D < dists[idx]) { dists[idx] = D; labels[idx] = k; }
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
                    sumL[k] += lab[idx].L; sumA[k] += lab[idx].a; sumB[k] += lab[idx].b;
                    sumT[k] += tex[idx]; sumX[k] += x; sumY[k] += y; cnt[k] += 1;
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

    std::vector<std::unordered_set<int>> adj(K);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int k = labels[y * w + x];
            if (k < 0) continue;
            if (x + 1 < w) {
                const int kr = labels[y * w + (x + 1)];
                if (kr >= 0 && kr != k) { adj[k].insert(kr); adj[kr].insert(k); }
            }
            if (y + 1 < h) {
                const int kd = labels[(y + 1) * w + x];
                if (kd >= 0 && kd != k) { adj[k].insert(kd); adj[kd].insert(k); }
            }
        }
    }
    for (int k = 0; k < K; ++k) sp[k].neighbors.assign(adj[k].begin(), adj[k].end());

    std::vector<uint8_t> is_road(K, 0);
    std::queue<int> q;
    for (int k = 0; k < K; ++k) {
        if (sp[k].count < 12 || sp[k].cy / h < 0.52f || sp[k].tex > max_tex * 0.85f) continue;
        if (kDevRoadPrior.mahalanobis(sp[k].L, sp[k].a, sp[k].b) <= seed_mahal_max) {
            is_road[k] = 1; q.push(k);
        }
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
    return remove_small_components(filled, w, h, 65);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: m3b_video_masks <in_raw_320x160_rgb24.bin> <out_bitpacked_masks.bin>\n";
        return 1;
    }
    const fs::path in_bin = argv[1];
    const fs::path out_bin = argv[2];

    constexpr int W = 320;
    constexpr int H = 160;
    constexpr size_t FRAME_RGB_BYTES = static_cast<size_t>(W) * H * 3;
    constexpr size_t PACKED_BYTES = (static_cast<size_t>(W) * H) / 8;
    constexpr int CHUNK = 64;

    std::ifstream ifs(in_bin, std::ios::binary);
    if (!ifs) { std::cerr << "Failed to open input raw RGB file: " << in_bin << "\n"; return 1; }

    fs::create_directories(out_bin.parent_path());
    std::ofstream ofs(out_bin, std::ios::binary);

    std::vector<std::vector<uint8_t>> rgb_chunk(CHUNK, std::vector<uint8_t>(FRAME_RGB_BYTES));
    std::vector<std::vector<uint8_t>> packed_chunk(CHUNK, std::vector<uint8_t>(PACKED_BYTES, 0));

    auto t0 = std::chrono::steady_clock::now();
    int total_frames = 0;

    while (true) {
        int n_read = 0;
        for (int i = 0; i < CHUNK; ++i) {
            ifs.read(reinterpret_cast<char*>(rgb_chunk[i].data()), FRAME_RGB_BYTES);
            if (static_cast<size_t>(ifs.gcount()) == FRAME_RGB_BYTES) {
                ++n_read;
            } else {
                break;
            }
        }
        if (n_read == 0) break;

        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < n_read; ++i) {
            auto mask = segment_road_m3b(rgb_chunk[i].data(), W, H);
            std::fill(packed_chunk[i].begin(), packed_chunk[i].end(), 0);
            for (int p = 0; p < W * H; ++p) {
                if (mask[p]) packed_chunk[i][p >> 3] |= static_cast<uint8_t>(1u << (p & 7));
            }
        }

        for (int i = 0; i < n_read; ++i) {
            ofs.write(reinterpret_cast<const char*>(packed_chunk[i].data()), PACKED_BYTES);
        }
        total_frames += n_read;
    }

    ifs.close();
    ofs.close();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Lab 1 M3b segmented " << total_frames << " frames in "
              << std::fixed << std::setprecision(2) << sec
              << " s (" << (sec * 1000.0 / std::max(1, total_frames)) << " ms/f parallel CPU)\n";
    return 0;
}

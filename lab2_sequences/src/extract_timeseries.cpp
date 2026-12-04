#include <algorithm>
#include <array>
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
    float L = 0.0f;
    float a = 0.0f;
    float b = 0.0f;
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

std::vector<LabPixel> rgb_to_lab(const std::vector<uint8_t>& rgb, int w, int h) {
    const int n = w * h;
    std::vector<LabPixel> lab(n);
    for (int i = 0; i < n; ++i) {
        const float r = srgb_to_linear(rgb[3 * i + 0] / 255.0f);
        const float g = srgb_to_linear(rgb[3 * i + 1] / 255.0f);
        const float b = srgb_to_linear(rgb[3 * i + 2] / 255.0f);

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

std::vector<uint8_t> fill_holes(const std::vector<uint8_t>& m, int w, int h) {
    std::vector<uint8_t> visited(w * h, 0);
    std::queue<int> q;
    auto push_if_bg = [&](int x, int y) {
        const int idx = y * w + x;
        if (!visited[idx] && m[idx] == 0) {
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
    std::vector<uint8_t> out(w * h, 0);
    for (int i = 0; i < w * h; ++i) out[i] = visited[i] ? 0 : 255;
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
                    if (m[ni] > 0 && comp[ni] == -1) {
                        comp[ni] = cid;
                        q.push(ni);
                    }
                }
            }
        }
        sizes.push_back(sz);
    }

    std::vector<uint8_t> out(w * h, 0);
    for (int i = 0; i < w * h; ++i) {
        if (comp[i] >= 0 && sizes[comp[i]] >= min_area) out[i] = 255;
    }
    return out;
}

struct Superpixel {
    float L = 0.0f, a = 0.0f, b = 0.0f;
    float tex = 0.0f;
    float cx = 0.0f, cy = 0.0f;
    int count = 0;
    std::vector<int> neighbors;
};

// Reuses Lab 1 Method 3b (SLIC + Mahalanobis RAG Region Growing + Topological Post-Proc)
// tuned for 320x160 video stream (4x faster than 640x320 while preserving exact road geometry).
std::vector<uint8_t> segment_road_m3b(const std::vector<LabPixel>& lab,
                                      const std::vector<float>& tex, int w, int h) {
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

    std::vector<uint8_t> is_road(K, 0);
    std::queue<int> q;
    for (int k = 0; k < K; ++k) {
        if (sp[k].count < 12) continue;
        if (sp[k].cy / h < 0.52f) continue;
        if (sp[k].tex > max_tex * 0.85f) continue;
        const double d_prior = kDevRoadPrior.mahalanobis(sp[k].L, sp[k].a, sp[k].b);
        if (d_prior <= seed_mahal_max) {
            is_road[k] = 1;
            q.push(k);
        }
    }
    // Note: Unlike Lab 1 (curated road-only frames), we do NOT force a fallback seed here so that
    // severe head-turn frames with zero visible road legitimately produce area_ratio ~ 0!

    while (!q.empty()) {
        const int u = q.front();
        q.pop();
        for (int v : sp[u].neighbors) {
            if (is_road[v] || sp[v].count == 0) continue;
            if (sp[v].cy < 0.42f * h) continue;
            if (sp[v].tex > max_tex) continue;

            const double d_prior = kDevRoadPrior.mahalanobis(sp[v].L, sp[v].a, sp[v].b);
            const double dL = sp[v].L - sp[u].L;
            const double da = 1.6 * (sp[v].a - sp[u].a);
            const double db = 1.6 * (sp[v].b - sp[u].b);
            const double d_local = std::sqrt(dL * dL + da * da + db * db);

            if (d_prior <= grow_mahal_max && d_local <= local_lab_max) {
                is_road[v] = 1;
                q.push(v);
            }
        }
    }

    std::vector<uint8_t> raw(n, 0);
    for (int i = 0; i < n; ++i) {
        const int k = labels[i];
        if (k >= 0 && is_road[k]) raw[i] = 255;
    }
    auto filled = fill_holes(raw, w, h);
    return remove_small_components(filled, w, h, 65);
}

}  // namespace

int main(int argc, char** argv) {
    const fs::path video_path = (argc > 1)
        ? fs::path(argv[1])
        : fs::path("../raw_video/video-25070_singular_display.mov");
    const fs::path out_csv = (argc > 2) ? fs::path(argv[2]) : fs::path("data/timeseries.csv");
    const double fps = (argc > 3) ? std::stod(argv[3]) : 5.0;

    if (!fs::exists(video_path)) {
        std::cerr << "Error: video not found: " << video_path << '\n';
        return 1;
    }
    fs::create_directories(out_csv.parent_path());

    constexpr int W = 320;
    constexpr int H = 160;
    constexpr size_t FRAME_BYTES = static_cast<size_t>(W) * H * 3;

    std::ostringstream cmd;
    cmd << "ffmpeg -v error -i \"" << video_path.string() << "\" "
        << "-vf \"fps=" << fps << ",crop=1280:640:300:560,scale=" << W << ":" << H << "\" "
        << "-f rawvideo -pix_fmt rgb24 -";

    FILE* pipe = POPEN(cmd.str().c_str(), "rb");
    if (!pipe) {
        std::cerr << "Error: failed to launch ffmpeg pipe.\n";
        return 1;
    }
#ifdef _WIN32
    _setmode(_fileno(pipe), _O_BINARY);
#endif

    std::ofstream csv(out_csv);
    csv << "frame_idx,time_sec,area_ratio,cx_norm,cy_norm,y_top_norm,road_tilt,"
           "bbox_width,dark_center_ratio,sky_left_ratio,frame_diff,d_area,d_cx,d_tilt\n";

    std::vector<uint8_t> rgb(FRAME_BYTES);
    std::vector<float> prev_L;
    double prev_area = 0.0, prev_cx = 0.5, prev_tilt = 0.0;

    const auto t_start = std::chrono::steady_clock::now();
    int frame_idx = 0;

    while (std::fread(rgb.data(), 1, FRAME_BYTES, pipe) == FRAME_BYTES) {
        const auto lab = rgb_to_lab(rgb, W, H);
        const auto tex = compute_texture_map(lab, W, H, 2);
        const auto mask = segment_road_m3b(lab, tex, W, H);

        // 1. Road geometry features from M3b binary mask.
        int road_px = 0;
        double sum_x = 0.0, sum_y = 0.0;
        int y_min = H, y_max = 0, x_min = W, x_max = 0;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                if (mask[y * W + x] > 0) {
                    ++road_px;
                    sum_x += x;
                    sum_y += y;
                    if (y < y_min) y_min = y;
                    if (y > y_max) y_max = y;
                    if (x < x_min) x_min = x;
                    if (x > x_max) x_max = x;
                }
            }
        }

        const double area_ratio = static_cast<double>(road_px) / static_cast<double>(W * H);
        double cx_norm = 0.5;
        double cy_norm = 1.0;
        double y_top_norm = 1.0;
        double bbox_width = 0.0;
        double road_tilt = 0.0;

        if (road_px > 0) {
            cx_norm = (sum_x / road_px) / W;
            cy_norm = (sum_y / road_px) / H;
            y_top_norm = static_cast<double>(y_min) / H;
            bbox_width = static_cast<double>(x_max - x_min) / W;

            // Road axis tilt: compare horizontal centroid of upper 40% vs lower 40% of road mask.
            // Negative = road curving/pointing left; positive = road curving/pointing right.
            const double y_split_hi = y_min + 0.40 * (y_max - y_min);
            const double y_split_lo = y_min + 0.60 * (y_max - y_min);
            double sum_x_hi = 0.0, sum_x_lo = 0.0;
            int cnt_hi = 0, cnt_lo = 0;
            for (int y = y_min; y <= y_max; ++y) {
                for (int x = x_min; x <= x_max; ++x) {
                    if (mask[y * W + x] == 0) continue;
                    if (y <= y_split_hi) {
                        sum_x_hi += x;
                        ++cnt_hi;
                    } else if (y >= y_split_lo) {
                        sum_x_lo += x;
                        ++cnt_lo;
                    }
                }
            }
            if (cnt_hi > 5 && cnt_lo > 5) {
                road_tilt = ((sum_x_hi / cnt_hi) - (sum_x_lo / cnt_lo)) / W;
            }
        }

        // 2. Cabin / head-turn scene cues:
        //    dark_center_ratio: A-pillar / visor intrusion into middle windshield band.
        //    sky_left_ratio: bright open sky through side window when head turns left.
        int dark_cnt = 0, dark_tot = 0;
        int sky_cnt = 0, sky_tot = 0;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const float L = lab[y * W + x].L;
                if (x >= static_cast<int>(0.20 * W) && x < static_cast<int>(0.65 * W) &&
                    y >= static_cast<int>(0.25 * H) && y < static_cast<int>(0.80 * H)) {
                    ++dark_tot;
                    if (L < 25.0f) ++dark_cnt;
                }
                if (x < static_cast<int>(0.45 * W) && y < static_cast<int>(0.60 * H)) {
                    ++sky_tot;
                    if (L > 72.0f) ++sky_cnt;
                }
            }
        }
        const double dark_center_ratio = dark_tot ? static_cast<double>(dark_cnt) / dark_tot : 0.0;
        const double sky_left_ratio = sky_tot ? static_cast<double>(sky_cnt) / sky_tot : 0.0;

        // 3. Temporal camera motion energy (mean |L_t - L_{t-1}|).
        double frame_diff = 0.0;
        if (!prev_L.empty()) {
            double acc = 0.0;
            for (int i = 0; i < W * H; ++i) {
                acc += std::abs(lab[i].L - prev_L[i]);
            }
            frame_diff = acc / static_cast<double>(W * H);
        }
        prev_L.resize(W * H);
        for (int i = 0; i < W * H; ++i) prev_L[i] = lab[i].L;

        const double d_area = (frame_idx > 0) ? (area_ratio - prev_area) : 0.0;
        const double d_cx = (frame_idx > 0) ? (cx_norm - prev_cx) : 0.0;
        const double d_tilt = (frame_idx > 0) ? (road_tilt - prev_tilt) : 0.0;
        prev_area = area_ratio;
        prev_cx = cx_norm;
        prev_tilt = road_tilt;

        const double time_sec = static_cast<double>(frame_idx) / fps;
        csv << frame_idx << ',' << std::fixed << std::setprecision(2) << time_sec << ','
            << std::setprecision(5)
            << area_ratio << ',' << cx_norm << ',' << cy_norm << ',' << y_top_norm << ','
            << road_tilt << ',' << bbox_width << ',' << dark_center_ratio << ','
            << sky_left_ratio << ',' << frame_diff << ',' << d_area << ',' << d_cx << ','
            << d_tilt << '\n';

        ++frame_idx;
    }

    PCLOSE(pipe);
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cout << "Extracted " << frame_idx << " timesteps at " << fps << " FPS ("
              << std::fixed << std::setprecision(1) << elapsed << " s) -> " << out_csv << '\n';
    return 0;
}

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

inline float srgb_to_linear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline float lab_f(float t) {
    constexpr float delta = 6.0f / 29.0f;
    constexpr float delta3 = delta * delta * delta;
    return (t > delta3) ? std::cbrt(t) : (t / (3.0f * delta * delta) + 4.0f / 29.0f);
}

void rgb_to_lab(uint8_t R, uint8_t G, uint8_t B, float& L, float& a, float& b) {
    const float r = srgb_to_linear(R / 255.0f);
    const float g = srgb_to_linear(G / 255.0f);
    const float bl = srgb_to_linear(B / 255.0f);

    const float X = (0.4124564f * r + 0.3575761f * g + 0.1804375f * bl) / 0.95047f;
    const float Y = (0.2126729f * r + 0.7151522f * g + 0.0721750f * bl) / 1.00000f;
    const float Z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * bl) / 1.08883f;

    const float fx = lab_f(X);
    const float fy = lab_f(Y);
    const float fz = lab_f(Z);

    L = 116.0f * fy - 16.0f;
    a = 500.0f * (fx - fy);
    b = 200.0f * (fy - fz);
}

int parse_frame_number(const std::string& stem) {
    const auto pos = stem.rfind('_');
    if (pos == std::string::npos) return 0;
    try {
        return std::stoi(stem.substr(pos + 1));
    } catch (...) {
        return 0;
    }
}

void print_stats(const std::string& name, std::vector<float>& vals) {
    if (vals.empty()) {
        std::cout << name << ": (empty)\n";
        return;
    }
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    double sum = 0.0;
    for (float v : vals) sum += v;
    const double mean = sum / static_cast<double>(n);

    double sq_sum = 0.0;
    for (float v : vals) {
        const double d = v - mean;
        sq_sum += d * d;
    }
    const double stddev = std::sqrt(sq_sum / static_cast<double>(n));

    const float p10 = vals[static_cast<size_t>(0.10 * n)];
    const float p50 = vals[n / 2];
    const float p90 = vals[static_cast<size_t>(0.90 * n)];

    std::cout << std::left << std::setw(12) << name
              << " | mean=" << std::right << std::fixed << std::setprecision(2) << std::setw(6) << mean
              << ", std=" << std::setw(5) << stddev
              << ", p10=" << std::setw(6) << p10
              << ", p50=" << std::setw(6) << p50
              << ", p90=" << std::setw(6) << p90 << '\n';
}

}  // namespace

// Exploratory Data Analysis (EDA) strictly on the chronological Dev split (frames 001..039).
// Calibrates the CIE L*a*b* asphalt prior used by RoadLabPrior in segment.cpp without touching
// the held-out Test split (frames 040..054).
int main(int argc, char** argv) {
    const fs::path frames_dir = (argc > 1) ? fs::path(argv[1]) : fs::path("frames");
    const fs::path masks_dir = (argc > 2) ? fs::path(argv[2]) : fs::path("masks_gt");

    if (!fs::exists(frames_dir) || !fs::exists(masks_dir)) {
        std::cerr << "Error: frames/ or masks_gt/ directory not found.\n";
        return 1;
    }

    std::vector<fs::path> paths;
    for (const auto& entry : fs::directory_iterator(frames_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".png") {
            paths.push_back(entry.path());
        }
    }
    std::sort(paths.begin(), paths.end());

    std::vector<float> road_L, road_a, road_b, road_y;
    std::vector<float> dash_L, dash_a, dash_b;
    std::vector<float> bg_L, bg_a, bg_b;

    int dev_frames = 0;
    uint64_t total_road_px = 0;
    uint64_t total_px = 0;

    for (const auto& fp : paths) {
        const int num = parse_frame_number(fp.stem().string());
        if (num >= 40) continue;  // Strictly Dev split ONLY (frame_001..frame_039)

        const fs::path gt_path = masks_dir / fp.filename();
        if (!fs::exists(gt_path)) continue;

        int w = 0, h = 0, ch = 0;
        unsigned char* rgb = stbi_load(fp.string().c_str(), &w, &h, &ch, 3);
        int mw = 0, mh = 0, mch = 0;
        unsigned char* gt = stbi_load(gt_path.string().c_str(), &mw, &mh, &mch, 1);

        if (!rgb || !gt || w != mw || h != mh) {
            if (rgb) stbi_image_free(rgb);
            if (gt) stbi_image_free(gt);
            continue;
        }

        ++dev_frames;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const int idx = y * w + x;
                const bool is_road = (gt[idx] >= 128);
                ++total_px;
                if (is_road) ++total_road_px;

                // Subsample 1-in-4 pixels per axis (matches fast EDA sampling)
                if ((x & 3) != 0 || (y & 3) != 0) continue;

                float L = 0.0f, a = 0.0f, b = 0.0f;
                rgb_to_lab(rgb[3 * idx + 0], rgb[3 * idx + 1], rgb[3 * idx + 2], L, a, b);

                if (is_road) {
                    road_L.push_back(L);
                    road_a.push_back(a);
                    road_b.push_back(b);
                    road_y.push_back(static_cast<float>(y) / static_cast<float>(h));
                } else {
                    bg_L.push_back(L);
                    bg_a.push_back(a);
                    bg_b.push_back(b);
                    // Lower cabin interior dashboard region (non-road, y > 0.85H, non-black)
                    if (y > static_cast<int>(0.85f * h) && L > 35.0f) {
                        dash_L.push_back(L);
                        dash_a.push_back(a);
                        dash_b.push_back(b);
                    }
                }
            }
        }

        stbi_image_free(rgb);
        stbi_image_free(gt);
    }

    std::cout << "=== DEV SET CIE L*a*b* EDA (" << dev_frames << " frames, frame_001..frame_039) ===\n";
    std::cout << "Dev road pixel share: " << std::fixed << std::setprecision(2)
              << (100.0 * static_cast<double>(total_road_px) / static_cast<double>(total_px))
              << "%\n\n";

    print_stats("Road L*", road_L);
    print_stats("Road a*", road_a);
    print_stats("Road b*", road_b);
    print_stats("Road y/H", road_y);
    std::cout << "--------------------------------------------------------------------\n";
    print_stats("Dash L*", dash_L);
    print_stats("Dash a*", dash_a);
    print_stats("Dash b*", dash_b);
    std::cout << "--------------------------------------------------------------------\n";
    print_stats("AllBG L*", bg_L);
    print_stats("AllBG a*", bg_a);
    print_stats("AllBG b*", bg_b);
    return 0;
}

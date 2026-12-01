#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>

namespace fs = std::filesystem;

namespace {

bool is_video_extension(const fs::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".mp4" || ext == ".avi" || ext == ".mov" || ext == ".mkv" || ext == ".wmv";
}

fs::path find_first_video(const fs::path& dir) {
    if (!fs::exists(dir) || !fs::is_directory(dir)) {
        return {};
    }
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.is_regular_file() && is_video_extension(entry.path())) {
            return entry.path();
        }
    }
    return {};
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog
              << " [video_path] [output_dir=frames] [interval_sec=2.5]\n"
              << "Extracts windshield-ROI-cropped 640x320 PNG frames via ffmpeg.\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
        print_usage(argv[0]);
        return 0;
    }

    const fs::path video_path = (argc > 1) ? fs::path(argv[1]) : find_first_video("raw_video");
    const fs::path output_dir = (argc > 2) ? fs::path(argv[2]) : fs::path("frames");
    const double interval_sec = (argc > 3) ? std::max(0.2, std::stod(argv[3])) : 2.5;

    if (video_path.empty() || !fs::exists(video_path)) {
        std::cerr << "Error: No input video found in raw_video/ or at given path.\n";
        print_usage(argv[0]);
        return 1;
    }

    fs::create_directories(output_dir);

    // Windshield ROI tuned for 1600x2128 POV footage -> downscaled to 640x320.
    std::ostringstream cmd;
    cmd << "ffmpeg -y -v error -i \"" << video_path.string() << "\" "
        << "-vf \"fps=1/" << interval_sec << ",crop=1280:640:300:560,scale=640:320\" "
        << "-start_number 1 \"" << (output_dir / "frame_%03d.png").string() << "\"";

    std::cout << "Running: " << cmd.str() << '\n';
    const int ret = std::system(cmd.str().c_str());
    if (ret != 0) {
        std::cerr << "Error: ffmpeg exited with code " << ret << '\n';
        return ret;
    }

    int count = 0;
    for (const auto& entry : fs::directory_iterator(output_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".png") {
            ++count;
        }
    }
    std::cout << "Extracted " << count << " frame(s) into " << output_dir << '\n';
    return 0;
}

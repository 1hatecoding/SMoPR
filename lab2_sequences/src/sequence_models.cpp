#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ============================================================================
// Constants & Data Structures (Pure C++17, Zero External Dependencies)
// ============================================================================

constexpr int kNumClasses = 3;
constexpr int kNumFeatures = 12;
constexpr double kPi = 3.14159265358979323846;

// Chronological split boundaries (seconds) — zero future leakage!
// Train: [0.0, 86.0)  -> 430 steps (64.1%)
// Val:   [86.0, 108.0)-> 110 steps (16.4%)
// Test:  [108.0, end] -> 131 steps (19.5%)
constexpr double kTrainEndSec = 86.0;
constexpr double kValEndSec = 108.0;

const std::array<std::string, kNumClasses> kClassNames = {"forward", "side_glance", "off_road"};

struct Sample {
    int frame_idx = 0;
    double time_sec = 0.0;
    std::array<double, kNumFeatures> raw{};
    std::array<double, kNumFeatures> z{};  // Train-calibrated z-score normalized features
    int label = 0;                         // 0=forward, 1=side_glance, 2=off_road
    int split = 0;                         // 0=train, 1=val, 2=test
};

struct Interval {
    double start_sec = 0.0;
    double end_sec = 0.0;
    int label = 0;
};

struct SeqMetrics {
    double accuracy = 0.0;
    double macro_f1 = 0.0;
    std::array<double, kNumClasses> class_f1{};
    std::array<std::array<int, kNumClasses>, kNumClasses> cm{};
    int pred_switches = 0;
    int gt_switches = 0;
    double edit_score = 0.0;  // Segmental Edit Score (Lea et al., CVPR 2017)
};

// ============================================================================
// CSV Loading & Train-Only Standardization
// ============================================================================

int label_from_string(const std::string& s) {
    if (s == "forward") return 0;
    if (s == "side_glance") return 1;
    if (s == "off_road") return 2;
    return -1;
}

std::string trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const auto b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::vector<Interval> load_intervals(const fs::path& path) {
    std::ifstream in(path);
    std::vector<Interval> out;
    std::string line;
    std::getline(in, line);  // header
    while (std::getline(in, line)) {
        if (trim(line).empty()) continue;
        std::stringstream ss(line);
        std::string a, b, c;
        std::getline(ss, a, ',');
        std::getline(ss, b, ',');
        std::getline(ss, c, ',');
        Interval iv;
        iv.start_sec = std::stod(trim(a));
        iv.end_sec = std::stod(trim(b));
        iv.label = label_from_string(trim(c));
        if (iv.label >= 0) out.push_back(iv);
    }
    return out;
}

std::vector<Sample> load_dataset(const fs::path& ts_path, const fs::path& iv_path) {
    const auto intervals = load_intervals(iv_path);
    std::ifstream in(ts_path);
    std::vector<Sample> data;
    std::string line;
    std::getline(in, line);  // header

    while (std::getline(in, line)) {
        if (trim(line).empty()) continue;
        std::stringstream ss(line);
        std::string tok;
        std::vector<std::string> cols;
        while (std::getline(ss, tok, ',')) cols.push_back(trim(tok));
        if (cols.size() < 2 + kNumFeatures) continue;

        Sample s;
        s.frame_idx = std::stoi(cols[0]);
        s.time_sec = std::stod(cols[1]);
        for (int d = 0; d < kNumFeatures; ++d) {
            s.raw[d] = std::stod(cols[2 + d]);
        }
        s.label = 0;
        for (const auto& iv : intervals) {
            if (s.time_sec >= iv.start_sec && s.time_sec < iv.end_sec) {
                s.label = iv.label;
                break;
            }
        }
        s.split = (s.time_sec < kTrainEndSec) ? 0 : ((s.time_sec < kValEndSec) ? 1 : 2);
        data.push_back(s);
    }

    // Standardize features strictly using Train mean & std (no leakage from Val/Test!).
    std::array<double, kNumFeatures> mean{}, sq{};
    int n_train = 0;
    for (const auto& s : data) {
        if (s.split != 0) continue;
        for (int d = 0; d < kNumFeatures; ++d) mean[d] += s.raw[d];
        ++n_train;
    }
    for (int d = 0; d < kNumFeatures; ++d) mean[d] /= std::max(1, n_train);
    for (const auto& s : data) {
        if (s.split != 0) continue;
        for (int d = 0; d < kNumFeatures; ++d) {
            const double diff = s.raw[d] - mean[d];
            sq[d] += diff * diff;
        }
    }
    std::array<double, kNumFeatures> stddev{};
    for (int d = 0; d < kNumFeatures; ++d) {
        stddev[d] = std::sqrt(sq[d] / std::max(1, n_train));
        if (stddev[d] < 1e-6) stddev[d] = 1.0;
    }
    for (auto& s : data) {
        for (int d = 0; d < kNumFeatures; ++d) {
            s.z[d] = (s.raw[d] - mean[d]) / stddev[d];
        }
    }
    return data;
}

// ============================================================================
// Sequence Labeling Evaluation Metrics (Accuracy, Macro-F1, Flicker, Edit Score)
// ============================================================================

std::vector<int> compress_runs(const std::vector<int>& seq) {
    std::vector<int> runs;
    for (int v : seq) {
        if (runs.empty() || runs.back() != v) runs.push_back(v);
    }
    return runs;
}

int levenshtein_distance(const std::vector<int>& a, const std::vector<int>& b) {
    const size_t n = a.size(), m = b.size();
    std::vector<int> prev(m + 1), cur(m + 1);
    std::iota(prev.begin(), prev.end(), 0);
    for (size_t i = 1; i <= n; ++i) {
        cur[0] = static_cast<int>(i);
        for (size_t j = 1; j <= m; ++j) {
            const int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
        }
        prev.swap(cur);
    }
    return prev[m];
}

SeqMetrics evaluate_sequence(const std::vector<int>& pred, const std::vector<int>& gt) {
    SeqMetrics m;
    const size_t n = std::min(pred.size(), gt.size());
    if (n == 0) return m;

    int correct = 0;
    for (size_t i = 0; i < n; ++i) {
        m.cm[gt[i]][pred[i]] += 1;
        if (pred[i] == gt[i]) ++correct;
        if (i > 0) {
            if (pred[i] != pred[i - 1]) ++m.pred_switches;
            if (gt[i] != gt[i - 1]) ++m.gt_switches;
        }
    }
    m.accuracy = static_cast<double>(correct) / static_cast<double>(n);

    double sum_f1 = 0.0;
    for (int c = 0; c < kNumClasses; ++c) {
        const double tp = m.cm[c][c];
        double fp = 0.0, fn = 0.0;
        for (int k = 0; k < kNumClasses; ++k) {
            if (k != c) {
                fp += m.cm[k][c];
                fn += m.cm[c][k];
            }
        }
        m.class_f1[c] = (2.0 * tp + fp + fn > 0.0) ? (2.0 * tp / (2.0 * tp + fp + fn)) : 0.0;
        sum_f1 += m.class_f1[c];
    }
    m.macro_f1 = sum_f1 / kNumClasses;

    const auto p_runs = compress_runs(pred);
    const auto g_runs = compress_runs(gt);
    const int ed = levenshtein_distance(p_runs, g_runs);
    const size_t denom = std::max(p_runs.size(), g_runs.size());
    m.edit_score = (denom > 0) ? std::max(0.0, 1.0 - static_cast<double>(ed) / static_cast<double>(denom)) : 1.0;
    return m;
}

// ============================================================================
// Helper: Linear Algebra (Cholesky Decomposition for Full-Covariance Gaussian)
// ============================================================================

struct FullGaussian {
    int dim = 0;
    std::vector<double> mean;
    std::vector<double> L;  // Lower-triangular Cholesky factor of regularized covariance (dim x dim)
    double log_det = 0.0;

    bool fit(const std::vector<std::vector<double>>& X, double reg_lambda) {
        if (X.empty()) return false;
        dim = static_cast<int>(X[0].size());
        const int n = static_cast<int>(X.size());
        mean.assign(dim, 0.0);
        for (const auto& row : X) {
            for (int d = 0; d < dim; ++d) mean[d] += row[d];
        }
        for (int d = 0; d < dim; ++d) mean[d] /= n;

        std::vector<double> cov(dim * dim, 0.0);
        for (const auto& row : X) {
            for (int i = 0; i < dim; ++i) {
                const double di = row[i] - mean[i];
                for (int j = 0; j <= i; ++j) {
                    cov[i * dim + j] += di * (row[j] - mean[j]);
                }
            }
        }
        const double inv_n = 1.0 / std::max(1, n);
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j <= i; ++j) {
                cov[i * dim + j] *= inv_n;
                cov[j * dim + i] = cov[i * dim + j];
            }
            cov[i * dim + i] += reg_lambda;  // Tikhonov regularization for positive-definiteness
        }

        // Cholesky factorization: cov = L * L^T
        L.assign(dim * dim, 0.0);
        log_det = 0.0;
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j <= i; ++j) {
                double sum = cov[i * dim + j];
                for (int k = 0; k < j; ++k) sum -= L[i * dim + k] * L[j * dim + k];
                if (i == j) {
                    if (sum <= 1e-12) return false;
                    L[i * dim + j] = std::sqrt(sum);
                    log_det += 2.0 * std::log(L[i * dim + j]);
                } else {
                    L[i * dim + j] = sum / L[j * dim + j];
                }
            }
        }
        return true;
    }

    // Exact log N(x | mean, cov) via forward substitution L * y = (x - mean).
    double log_pdf(const std::vector<double>& x) const {
        std::vector<double> y(dim, 0.0);
        double quad = 0.0;
        for (int i = 0; i < dim; ++i) {
            double s = x[i] - mean[i];
            for (int k = 0; k < i; ++k) s -= L[i * dim + k] * y[k];
            y[i] = s / L[i * dim + i];
            quad += y[i] * y[i];
        }
        return -0.5 * (dim * std::log(2.0 * kPi) + log_det + quad);
    }
};

// ============================================================================
// Method 1 (Baseline): Framewise Gaussian Naive Bayes (Memoryless)
// ============================================================================

struct GaussianNB {
    std::array<double, kNumClasses> log_prior{};
    std::array<std::array<double, kNumFeatures>, kNumClasses> mean{};
    std::array<std::array<double, kNumFeatures>, kNumClasses> var{};

    void fit(const std::vector<Sample>& data, double var_smooth = 0.05) {
        std::array<int, kNumClasses> cnt{};
        for (auto& m : mean) m.fill(0.0);
        for (auto& v : var) v.fill(0.0);

        int total = 0;
        for (const auto& s : data) {
            if (s.split != 0) continue;
            cnt[s.label] += 1;
            ++total;
            for (int d = 0; d < kNumFeatures; ++d) mean[s.label][d] += s.z[d];
        }
        for (int c = 0; c < kNumClasses; ++c) {
            log_prior[c] = std::log((cnt[c] + 1.0) / (total + kNumClasses));
            for (int d = 0; d < kNumFeatures; ++d) {
                mean[c][d] /= std::max(1, cnt[c]);
            }
        }
        for (const auto& s : data) {
            if (s.split != 0) continue;
            for (int d = 0; d < kNumFeatures; ++d) {
                const double diff = s.z[d] - mean[s.label][d];
                var[s.label][d] += diff * diff;
            }
        }
        for (int c = 0; c < kNumClasses; ++c) {
            for (int d = 0; d < kNumFeatures; ++d) {
                var[c][d] = var[c][d] / std::max(1, cnt[c]) + var_smooth;
            }
        }
    }

    double log_emission(int c, const Sample& s) const {
        double ll = 0.0;
        for (int d = 0; d < kNumFeatures; ++d) {
            const double diff = s.z[d] - mean[c][d];
            ll += -0.5 * (std::log(2.0 * kPi * var[c][d]) + (diff * diff) / var[c][d]);
        }
        return ll;
    }

    std::vector<int> predict(const std::vector<Sample>& data) const {
        std::vector<int> preds(data.size(), 0);
        for (size_t t = 0; t < data.size(); ++t) {
            int best_c = 0;
            double best_s = -1e18;
            for (int c = 0; c < kNumClasses; ++c) {
                const double sc = log_prior[c] + log_emission(c, data[t]);
                if (sc > best_s) {
                    best_s = sc;
                    best_c = c;
                }
            }
            preds[t] = best_c;
        }
        return preds;
    }
};

// ============================================================================
// Method 2: Causal Sliding-Window Multinomial Logistic Regression (Softmax + L2)
//           + Optional Median Filter Post-Processing
// ============================================================================

struct SlidingWindowSoftmax {
    int win_len = 5;           // Causal window [t - win_len + 1 .. t]
    int median_radius = 2;     // Post-processing median filter half-width (2 -> 5-step = 1.0 s)
    double l2_reg = 0.25;
    double lr = 0.10;
    int epochs = 600;
    bool class_balanced = true;

    int feat_dim = 0;
    std::array<std::vector<double>, kNumClasses> W;
    std::array<double, kNumClasses> b{};

    // Causal moving-average features over window W (12D — compact, avoids overfitting).
    std::vector<std::vector<double>> build_window_features(const std::vector<Sample>& data) const {
        const size_t T = data.size();
        std::vector<std::vector<double>> X(T, std::vector<double>(kNumFeatures, 0.0));
        for (size_t t = 0; t < T; ++t) {
            const size_t t0 = (t + 1 >= static_cast<size_t>(win_len)) ? (t + 1 - win_len) : 0;
            const double inv_n = 1.0 / static_cast<double>(t - t0 + 1);
            for (size_t k = t0; k <= t; ++k) {
                for (int d = 0; d < kNumFeatures; ++d) X[t][d] += data[k].z[d];
            }
            for (int d = 0; d < kNumFeatures; ++d) X[t][d] *= inv_n;
        }
        return X;
    }

    void fit(const std::vector<Sample>& data) {
        const auto X = build_window_features(data);
        feat_dim = static_cast<int>(X[0].size());
        for (int c = 0; c < kNumClasses; ++c) {
            W[c].assign(feat_dim, 0.0);
            b[c] = 0.0;
        }

        std::array<int, kNumClasses> cnt{};
        int n_train = 0;
        for (const auto& s : data) {
            if (s.split == 0) {
                cnt[s.label] += 1;
                ++n_train;
            }
        }
        std::array<double, kNumClasses> cw{};
        for (int c = 0; c < kNumClasses; ++c) {
            cw[c] = class_balanced ? (static_cast<double>(n_train) / (kNumClasses * std::max(1, cnt[c]))) : 1.0;
        }

        for (int ep = 0; ep < epochs; ++ep) {
            std::array<std::vector<double>, kNumClasses> gW;
            for (int c = 0; c < kNumClasses; ++c) gW[c].assign(feat_dim, 0.0);
            std::array<double, kNumClasses> gb{};
            double wsum = 0.0;

            for (size_t t = 0; t < data.size(); ++t) {
                if (data[t].split != 0) continue;
                std::array<double, kNumClasses> logits{};
                double max_l = -1e18;
                for (int c = 0; c < kNumClasses; ++c) {
                    double z = b[c];
                    for (int d = 0; d < feat_dim; ++d) z += W[c][d] * X[t][d];
                    logits[c] = z;
                    if (z > max_l) max_l = z;
                }
                std::array<double, kNumClasses> probs{};
                double denom = 0.0;
                for (int c = 0; c < kNumClasses; ++c) {
                    probs[c] = std::exp(logits[c] - max_l);
                    denom += probs[c];
                }
                for (int c = 0; c < kNumClasses; ++c) probs[c] /= denom;

                const double wt = cw[data[t].label];
                wsum += wt;
                for (int c = 0; c < kNumClasses; ++c) {
                    const double err = wt * (probs[c] - (c == data[t].label ? 1.0 : 0.0));
                    gb[c] += err;
                    for (int d = 0; d < feat_dim; ++d) gW[c][d] += err * X[t][d];
                }
            }

            const double inv_w = 1.0 / std::max(1.0, wsum);
            for (int c = 0; c < kNumClasses; ++c) {
                b[c] -= lr * (gb[c] * inv_w);
                for (int d = 0; d < feat_dim; ++d) {
                    W[c][d] -= lr * (gW[c][d] * inv_w + l2_reg * W[c][d]);
                }
            }
        }
    }

    static std::vector<int> apply_median_filter(const std::vector<int>& seq, int radius) {
        if (radius <= 0) return seq;
        const int n = static_cast<int>(seq.size());
        std::vector<int> out(n);
        for (int i = 0; i < n; ++i) {
            std::array<int, kNumClasses> votes{};
            const int l = std::max(0, i - radius);
            const int r = std::min(n - 1, i + radius);
            for (int j = l; j <= r; ++j) votes[seq[j]] += 1;
            out[i] = static_cast<int>(
                std::distance(votes.begin(), std::max_element(votes.begin(), votes.end()))
            );
        }
        return out;
    }

    std::vector<int> predict(const std::vector<Sample>& data) const {
        const auto X = build_window_features(data);
        std::vector<int> raw(data.size(), 0);
        for (size_t t = 0; t < data.size(); ++t) {
            int best_c = 0;
            double best_z = -1e18;
            for (int c = 0; c < kNumClasses; ++c) {
                double z = b[c];
                for (int d = 0; d < feat_dim; ++d) z += W[c][d] * X[t][d];
                if (z > best_z) {
                    best_z = z;
                    best_c = c;
                }
            }
            raw[t] = best_c;
        }
        return apply_median_filter(raw, median_radius);
    }
};

// ============================================================================
// Method 3 (Core Structural Model): Gaussian Hidden Markov Model (HMM)
//           + Log-Space Viterbi Decoding (and Causal Forward Filtering)
// ============================================================================

struct GaussianHMM {
    bool full_covariance = true;
    double cov_reg = 0.35;          // Tikhonov covariance regularization lambda
    double transition_scale = 3.0;  // Beta weight on log A[i][j] (tuned on Val)
    double trans_laplace = 0.5;     // Laplace smoothing for transition counts
    bool causal_forward = false;    // false = global Viterbi; true = strictly causal Forward filter

    std::array<double, kNumClasses> log_init{};
    std::array<std::array<double, kNumClasses>, kNumClasses> log_A{};
    std::array<FullGaussian, kNumClasses> full_emit{};
    GaussianNB diag_emit{};

    void fit(const std::vector<Sample>& data) {
        // 1. Estimate initial state distribution & Markov transition matrix A[i][j] on Train ONLY.
        std::array<int, kNumClasses> state_cnt{};
        std::array<std::array<double, kNumClasses>, kNumClasses> trans_cnt{};
        for (auto& row : trans_cnt) row.fill(trans_laplace);

        std::array<std::vector<std::vector<double>>, kNumClasses> by_class;
        int prev_lbl = -1;
        int n_train = 0;
        for (const auto& s : data) {
            if (s.split != 0) continue;
            state_cnt[s.label] += 1;
            ++n_train;
            by_class[s.label].emplace_back(s.z.begin(), s.z.end());
            if (prev_lbl >= 0) trans_cnt[prev_lbl][s.label] += 1.0;
            prev_lbl = s.label;
        }

        for (int i = 0; i < kNumClasses; ++i) {
            log_init[i] = std::log((state_cnt[i] + 1.0) / (n_train + kNumClasses));
            double row_sum = 0.0;
            for (int j = 0; j < kNumClasses; ++j) row_sum += trans_cnt[i][j];
            for (int j = 0; j < kNumClasses; ++j) {
                log_A[i][j] = std::log(trans_cnt[i][j] / row_sum);
            }
        }

        // 2. Fit emission distributions P(x_t | s_t = c) on Train ONLY.
        diag_emit.fit(data, cov_reg);
        if (full_covariance) {
            for (int c = 0; c < kNumClasses; ++c) {
                full_emit[c].fit(by_class[c], cov_reg);
            }
        }
    }

    double emission_ll(int c, const Sample& s) const {
        if (!full_covariance) return diag_emit.log_emission(c, s);
        std::vector<double> v(s.z.begin(), s.z.end());
        return full_emit[c].log_pdf(v);
    }

    // Decode a contiguous sequence segment [start_idx .. end_idx) independently per split
    // so Val/Test decoding never leaks boundary state information unfairly across splits.
    std::vector<int> decode_segment(const std::vector<Sample>& data, size_t start_idx, size_t end_idx) const {
        const size_t T = end_idx - start_idx;
        if (T == 0) return {};

        if (causal_forward) {
            // Strictly causal Forward filtering: alpha_t(j) = P(s_t = j | x_{1:t}) in log space.
            std::vector<int> path(T, 0);
            std::array<double, kNumClasses> log_alpha{};
            for (int c = 0; c < kNumClasses; ++c) {
                log_alpha[c] = log_init[c] + emission_ll(c, data[start_idx]);
            }
            path[0] = static_cast<int>(std::distance(log_alpha.begin(), std::max_element(log_alpha.begin(), log_alpha.end())));

            for (size_t t = 1; t < T; ++t) {
                std::array<double, kNumClasses> next_alpha{};
                for (int j = 0; j < kNumClasses; ++j) {
                    // log-sum-exp over previous states i
                    double max_v = -1e18;
                    std::array<double, kNumClasses> terms{};
                    for (int i = 0; i < kNumClasses; ++i) {
                        terms[i] = log_alpha[i] + transition_scale * log_A[i][j];
                        if (terms[i] > max_v) max_v = terms[i];
                    }
                    double sum_exp = 0.0;
                    for (int i = 0; i < kNumClasses; ++i) sum_exp += std::exp(terms[i] - max_v);
                    next_alpha[j] = (max_v + std::log(sum_exp)) + emission_ll(j, data[start_idx + t]);
                }
                // Normalize to keep log probabilities bounded
                const double norm = *std::max_element(next_alpha.begin(), next_alpha.end());
                for (int j = 0; j < kNumClasses; ++j) log_alpha[j] = next_alpha[j] - norm;
                path[t] = static_cast<int>(std::distance(log_alpha.begin(), std::max_element(log_alpha.begin(), log_alpha.end())));
            }
            return path;
        }

        // Exact Log-Space Viterbi Dynamic Programming:
        // delta[t][j] = max_i (delta[t-1][i] + beta * log A[i][j]) + log P(x_t | s_t = j)
        std::vector<std::array<double, kNumClasses>> delta(T);
        std::vector<std::array<int, kNumClasses>> psi(T);

        for (int c = 0; c < kNumClasses; ++c) {
            delta[0][c] = log_init[c] + emission_ll(c, data[start_idx]);
            psi[0][c] = 0;
        }

        for (size_t t = 1; t < T; ++t) {
            for (int j = 0; j < kNumClasses; ++j) {
                int best_i = 0;
                double best_val = -1e18;
                for (int i = 0; i < kNumClasses; ++i) {
                    const double cand = delta[t - 1][i] + transition_scale * log_A[i][j];
                    if (cand > best_val) {
                        best_val = cand;
                        best_i = i;
                    }
                }
                delta[t][j] = best_val + emission_ll(j, data[start_idx + t]);
                psi[t][j] = best_i;
            }
        }

        // Backtracking optimal state sequence.
        std::vector<int> path(T, 0);
        path[T - 1] = static_cast<int>(
            std::distance(delta[T - 1].begin(), std::max_element(delta[T - 1].begin(), delta[T - 1].end()))
        );
        for (size_t t = T - 1; t > 0; --t) {
            path[t - 1] = psi[t][path[t]];
        }
        return path;
    }

    std::vector<int> predict_by_split(const std::vector<Sample>& data) const {
        std::vector<int> out(data.size(), 0);
        size_t i = 0;
        while (i < data.size()) {
            size_t j = i;
            while (j < data.size() && data[j].split == data[i].split) ++j;
            const auto seg = decode_segment(data, i, j);
            for (size_t k = 0; k < seg.size(); ++k) out[i + k] = seg[k];
            i = j;
        }
        return out;
    }
};

// ============================================================================
// Split Helpers & Reporting
// ============================================================================

SeqMetrics eval_split(const std::vector<Sample>& data, const std::vector<int>& preds, int target_split) {
    std::vector<int> p, g;
    for (size_t i = 0; i < data.size(); ++i) {
        if (target_split < 0 || data[i].split == target_split) {
            p.push_back(preds[i]);
            g.push_back(data[i].label);
        }
    }
    return evaluate_sequence(p, g);
}

void print_row(const std::string& name, const SeqMetrics& tr, const SeqMetrics& va,
               const SeqMetrics& te, double ms) {
    std::cout << std::left << std::setw(28) << name
              << " | Val F1: " << std::fixed << std::setprecision(4) << va.macro_f1
              << " | Test F1: " << te.macro_f1
              << " | Test Acc: " << te.accuracy
              << " | Edit: " << te.edit_score
              << " | Sw: " << std::setw(2) << te.pred_switches << "/" << te.gt_switches
              << " | Tr F1: " << tr.macro_f1
              << " | " << std::setprecision(2) << ms << " ms\n";
}

void run_ablation(const std::vector<Sample>& data, const fs::path& out_dir) {
    std::ofstream csv(out_dir / "ablation.csv");
    csv << "experiment,param_name,param_value,val_macro_f1,val_acc,val_edit_score,val_switches,gt_switches\n";
    std::cout << "\n=== HYPERPARAMETER ABLATION (Strictly on Val Split: 86..108s, 110 steps) ===\n";

    // 1. M2: vary causal window length W (with median_radius=2)
    for (int W : {1, 3, 5, 7, 9, 13, 17}) {
        SlidingWindowSoftmax m2;
        m2.win_len = W;
        m2.median_radius = 2;
        m2.fit(data);
        const auto preds = m2.predict(data);
        const auto va = eval_split(data, preds, 1);
        std::cout << "M2_Win=" << std::setw(2) << W << " | Val F1=" << std::fixed << std::setprecision(4)
                  << va.macro_f1 << " | Acc=" << va.accuracy << " | Edit=" << va.edit_score
                  << " | Sw=" << va.pred_switches << "/" << va.gt_switches << "\n";
        csv << "M2_WindowSoftmax,win_len," << W << "," << va.macro_f1 << "," << va.accuracy << ","
            << va.edit_score << "," << va.pred_switches << "," << va.gt_switches << "\n";
    }

    // 2. M2: vary median filter radius (with win_len=5)
    for (int R : {0, 1, 2, 3, 5}) {
        SlidingWindowSoftmax m2;
        m2.win_len = 5;
        m2.median_radius = R;
        m2.fit(data);
        const auto preds = m2.predict(data);
        const auto va = eval_split(data, preds, 1);
        std::cout << "M2_MedR=" << R << " | Val F1=" << std::fixed << std::setprecision(4)
                  << va.macro_f1 << " | Acc=" << va.accuracy << " | Edit=" << va.edit_score
                  << " | Sw=" << va.pred_switches << "/" << va.gt_switches << "\n";
        csv << "M2_WindowSoftmax,median_radius," << R << "," << va.macro_f1 << "," << va.accuracy << ","
            << va.edit_score << "," << va.pred_switches << "," << va.gt_switches << "\n";
    }

    // 3. M3 (Diag-Cov HMM + Viterbi): vary transition_scale beta (beta=0 means NO Markov transitions!)
    for (double beta : {0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0}) {
        GaussianHMM hmm;
        hmm.full_covariance = false;
        hmm.cov_reg = 0.10;
        hmm.transition_scale = beta;
        hmm.fit(data);
        const auto preds = hmm.predict_by_split(data);
        const auto va = eval_split(data, preds, 1);
        std::cout << "M3_Beta=" << std::setw(4) << beta << " | Val F1=" << std::fixed << std::setprecision(4)
                  << va.macro_f1 << " | Acc=" << va.accuracy << " | Edit=" << va.edit_score
                  << " | Sw=" << va.pred_switches << "/" << va.gt_switches << "\n";
        csv << "M3_DiagCovHMM,transition_scale," << beta << "," << va.macro_f1 << "," << va.accuracy << ","
            << va.edit_score << "," << va.pred_switches << "," << va.gt_switches << "\n";
    }

    // 4. M3 (Diag-Cov HMM + Viterbi): vary variance smoothing
    for (double reg : {0.02, 0.05, 0.10, 0.25, 0.50, 1.00}) {
        GaussianHMM hmm;
        hmm.full_covariance = false;
        hmm.cov_reg = reg;
        hmm.transition_scale = 2.0;
        hmm.fit(data);
        const auto preds = hmm.predict_by_split(data);
        const auto va = eval_split(data, preds, 1);
        std::cout << "M3_Reg=" << std::setw(4) << reg << " | Val F1=" << std::fixed << std::setprecision(4)
                  << va.macro_f1 << " | Acc=" << va.accuracy << " | Edit=" << va.edit_score
                  << " | Sw=" << va.pred_switches << "/" << va.gt_switches << "\n";
        csv << "M3_DiagCovHMM,cov_reg," << reg << "," << va.macro_f1 << "," << va.accuracy << ","
            << va.edit_score << "," << va.pred_switches << "," << va.gt_switches << "\n";
    }

    std::cout << "Saved ablation sweep to " << (out_dir / "ablation.csv") << "\n";
}

int main(int argc, char** argv) {
    bool do_ablation = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--ablation") do_ablation = true;
    }

    const fs::path ts_path = "data/timeseries.csv";
    const fs::path iv_path = "data/intervals.csv";
    const fs::path out_dir = "output";
    fs::create_directories(out_dir);

    const auto data = load_dataset(ts_path, iv_path);
    if (data.empty()) {
        std::cerr << "Error: failed to load data/timeseries.csv or data/intervals.csv\n";
        return 1;
    }

    int n_tr = 0, n_va = 0, n_te = 0;
    for (const auto& s : data) (s.split == 0 ? n_tr : (s.split == 1 ? n_va : n_te)) += 1;
    std::cout << "Loaded " << data.size() << " timesteps (Train: " << n_tr
              << ", Val: " << n_va << ", Held-out Test: " << n_te << ")\n\n";

    if (do_ablation) {
        run_ablation(data, out_dir);
        return 0;
    }

    // 1. M1: Framewise Gaussian Naive Bayes (Baseline)
    auto t0 = std::chrono::steady_clock::now();
    GaussianNB m1;
    m1.fit(data, 0.10);
    const auto p_m1 = m1.predict(data);
    const double ms_m1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // 2. M2: Causal Sliding-Window Softmax + Median Filter
    t0 = std::chrono::steady_clock::now();
    SlidingWindowSoftmax m2;
    m2.win_len = 5;
    m2.median_radius = 2;
    m2.fit(data);
    const auto p_m2 = m2.predict(data);
    const double ms_m2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // 3a. M3a: Diagonal-Covariance Gaussian HMM — Strictly Causal Forward Filtering (Online)
    // transition_scale = 3.0 balances 12D correlated log-emission sum against scalar log A[i][j].
    t0 = std::chrono::steady_clock::now();
    GaussianHMM m3a;
    m3a.full_covariance = false;
    m3a.cov_reg = 0.10;
    m3a.transition_scale = 3.0;
    m3a.causal_forward = true;
    m3a.fit(data);
    const auto p_m3a = m3a.predict_by_split(data);
    const double ms_m3a = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // 3b. M3b: Diagonal-Covariance Gaussian HMM + Viterbi Decoding (Proposed Structural Model)
    t0 = std::chrono::steady_clock::now();
    GaussianHMM m3b = m3a;
    m3b.causal_forward = false;
    const auto p_m3b = m3b.predict_by_split(data);
    const double ms_m3b = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // 3c. M3c: Full-Covariance Gaussian HMM + Viterbi (Bias-Variance Ablation)
    t0 = std::chrono::steady_clock::now();
    GaussianHMM m3c;
    m3c.full_covariance = true;
    m3c.cov_reg = 0.35;
    m3c.transition_scale = 3.0;
    m3c.causal_forward = false;
    m3c.fit(data);
    const auto p_m3c = m3c.predict_by_split(data);
    const double ms_m3c = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::cout << "=== SEQUENCE LABELING BENCHMARK (Chronological Train / Val / Held-out Test) ===\n";
    struct ModelResult {
        std::string name;
        const std::vector<int>* preds;
        double ms;
    };
    const std::vector<ModelResult> results = {
        {"M1: Framewise Gaussian NB", &p_m1, ms_m1},
        {"M2: Window Softmax + Med", &p_m2, ms_m2},
        {"M3a: Diag-HMM (Causal Fwd)", &p_m3a, ms_m3a},
        {"M3b: Diag-HMM + Viterbi", &p_m3b, ms_m3b},
        {"M3c: Full-Cov HMM + Viterbi", &p_m3c, ms_m3c},
    };

    std::ofstream mcsv(out_dir / "metrics.csv");
    mcsv << "model,split,accuracy,macro_f1,f1_forward,f1_side_glance,f1_off_road,edit_score,pred_switches,gt_switches,time_ms\n";

    for (const auto& r : results) {
        const auto tr = eval_split(data, *r.preds, 0);
        const auto va = eval_split(data, *r.preds, 1);
        const auto te = eval_split(data, *r.preds, 2);
        print_row(r.name, tr, va, te, r.ms);

        const std::array<std::pair<std::string, SeqMetrics>, 3> sps = {{{"train", tr}, {"val", va}, {"test", te}}};
        for (const auto& [sp_name, sm] : sps) {
            mcsv << r.name << "," << sp_name << "," << std::fixed << std::setprecision(5)
                 << sm.accuracy << "," << sm.macro_f1 << ","
                 << sm.class_f1[0] << "," << sm.class_f1[1] << "," << sm.class_f1[2] << ","
                 << sm.edit_score << "," << sm.pred_switches << "," << sm.gt_switches << ","
                 << std::setprecision(2) << r.ms << "\n";
        }
    }

    // Print learned Markov Transition Matrix A[i][j] (great for Report & Defense!).
    std::cout << "\n=== Learned Markov Transition Matrix A[i][j] (Train Split) ===\n";
    std::cout << std::left << std::setw(14) << "From \\ To";
    for (int j = 0; j < kNumClasses; ++j) std::cout << std::setw(14) << kClassNames[j];
    std::cout << "\n";
    for (int i = 0; i < kNumClasses; ++i) {
        std::cout << std::left << std::setw(14) << kClassNames[i];
        for (int j = 0; j < kNumClasses; ++j) {
            std::cout << std::setw(14) << std::fixed << std::setprecision(4) << std::exp(m3b.log_A[i][j]);
        }
        std::cout << "\n";
    }

    // Print Test Confusion Matrix for best model M3b.
    const auto te_m3b = eval_split(data, p_m3b, 2);
    std::cout << "\n=== Held-out Test Confusion Matrix (M3b: Diag-Cov HMM + Viterbi) ===\n";
    std::cout << std::left << std::setw(14) << "GT \\ Pred";
    for (int j = 0; j < kNumClasses; ++j) std::cout << std::setw(14) << kClassNames[j];
    std::cout << "\n";
    for (int i = 0; i < kNumClasses; ++i) {
        std::cout << std::left << std::setw(14) << kClassNames[i];
        for (int j = 0; j < kNumClasses; ++j) std::cout << std::setw(14) << te_m3b.cm[i][j];
        std::cout << "\n";
    }

    // Save step-by-step predictions for timeline plotting.
    std::ofstream pcsv(out_dir / "predictions.csv");
    pcsv << "frame_idx,time_sec,split,gt,m1_nb,m2_win,m3a_causal_hmm,m3b_diag_hmm,m3c_full_hmm\n";
    for (size_t i = 0; i < data.size(); ++i) {
        pcsv << data[i].frame_idx << "," << std::fixed << std::setprecision(2) << data[i].time_sec << ","
             << (data[i].split == 0 ? "train" : (data[i].split == 1 ? "val" : "test")) << ","
             << data[i].label << "," << p_m1[i] << "," << p_m2[i] << ","
             << p_m3a[i] << "," << p_m3b[i] << "," << p_m3c[i] << "\n";
    }
    std::cout << "\nSaved metrics.csv and predictions.csv to " << out_dir << "/\n";
    return 0;
}

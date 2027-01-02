#include "optical_flow_tracker.hpp"
#include "frame_arena.hpp"
#include <span>
#include "relative_depth.hpp"
#include "lumen_odometry.hpp"
#include "tracker.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

namespace rt {
namespace {

constexpr float kMinSize = 1.0f;
constexpr std::size_t kMinBackgroundPoints = 24;
constexpr float kMaxStableMotion = 8.0f;  // Source pixels, not LK pixels.
constexpr float kMaxResidualRms = 1.5f;
constexpr float kMaxRoundTrip = 3.5f;  // Source pixels.
constexpr std::size_t kMinTargetPoints = 6;
constexpr double kPi = 3.14159265358979323846;

using Vec8 = std::array<double, 8>;
using Mat8 = std::array<double, 64>;

std::uint64_t steady_now_ns() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

double& entry(Mat8& matrix, int row, int col) {
    return matrix[static_cast<std::size_t>(row) * 8 +
                  static_cast<std::size_t>(col)];
}

double entry(const Mat8& matrix, int row, int col) {
    return matrix[static_cast<std::size_t>(row) * 8 +
                  static_cast<std::size_t>(col)];
}

double& entry4(std::array<double, 16>& matrix, int row, int col) {
    return matrix[static_cast<std::size_t>(row) * 4 +
                  static_cast<std::size_t>(col)];
}

double entry4(const std::array<double, 16>& matrix, int row, int col) {
    return matrix[static_cast<std::size_t>(row) * 4 +
                  static_cast<std::size_t>(col)];
}

Mat8 multiply(const Mat8& left, const Mat8& right) {
    Mat8 result{};
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 8; ++col) {
            double total = 0.0;
            for (int k = 0; k < 8; ++k) {
                total += entry(left, row, k) * entry(right, k, col);
            }
            entry(result, row, col) = total;
        }
    }
    return result;
}

bool invert4(const std::array<double, 16>& input, std::array<double, 16>& inverse) {
    std::array<std::array<double, 8>, 4> augmented{};
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            augmented[row][col] = entry4(input, row, col);
        }
        augmented[row][4 + row] = 1.0;
    }
    for (int col = 0; col < 4; ++col) {
        int pivot = col;
        double largest = std::fabs(augmented[pivot][col]);
        for (int row = col + 1; row < 4; ++row) {
            const double candidate = std::fabs(augmented[row][col]);
            if (candidate > largest) {
                largest = candidate;
                pivot = row;
            }
        }
        if (!(largest > 1e-12)) {
            return false;
        }
        if (pivot != col) {
            std::swap(augmented[pivot], augmented[col]);
        }
        const double divisor = augmented[col][col];
        for (int k = 0; k < 8; ++k) {
            augmented[col][k] /= divisor;
        }
        for (int row = 0; row < 4; ++row) {
            if (row == col) {
                continue;
            }
            const double factor = augmented[row][col];
            if (factor == 0.0) {
                continue;
            }
            for (int k = 0; k < 8; ++k) {
                augmented[row][k] -= factor * augmented[col][k];
            }
        }
    }
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            entry4(inverse, row, col) = augmented[row][4 + col];
        }
    }
    return true;
}

struct PositionCovariance {
    double xx = 0.0, xy = 0.0, yy = 0.0;

    PositionCovarianceEllipse ellipse() const {
        if (xx == yy && xy == 0.0) {
            if (!(xx > 0.0) || !std::isfinite(xx)) return {};
            const double radius = std::sqrt(xx);
            return {radius, radius, 0.0f};
        }
        const double half_difference = (xx - yy) * 0.5;
        const double half_trace = (xx + yy) * 0.5;
        const double spread = std::hypot(half_difference, xy);
        const double major = half_trace + spread;
        if (!(major > 0.0) || !std::isfinite(major)) return {};
        return {std::sqrt(major), std::sqrt(std::max(0.0, half_trace - spread)),
                static_cast<float>(0.5 * std::atan2(xy, half_difference))};
    }
};

struct Kalman8 {
    Vec8 state{};
    Mat8 covariance{};
};

Kalman8 initialize_kalman(const BBox& box) {
    Kalman8 filter;
    const double width = std::max(static_cast<double>(box.x2 - box.x1),
                                  static_cast<double>(kMinSize));
    const double height = std::max(static_cast<double>(box.y2 - box.y1),
                                   static_cast<double>(kMinSize));
    filter.state = {
        (static_cast<double>(box.x1) + box.x2) * 0.5,
        (static_cast<double>(box.y1) + box.y2) * 0.5,
        width,
        height,
        0.0,
        0.0,
        0.0,
        0.0,
    };
    const double diagonal[8] = {100.0, 100.0, 400.0, 400.0, 25.0, 25.0, 25.0, 25.0};
    for (int index = 0; index < 8; ++index) {
        entry(filter.covariance, index, index) = diagonal[index];
    }
    return filter;
}

struct FlowResult {
    float dx = 0.0f;
    float dy = 0.0f;
    float angle = 0.0f;
    float scale = 1.0f;
    float a = 1.0f;
    float b = 0.0f;
    float motion = 0.0f;
    bool coherent = false;
    bool stable = false;
    bool reused = false;
    bool can_skip = false;
    ExtrapolationRejection rejection = ExtrapolationRejection::None;
    std::vector<FlowVector> vectors;

    cv::Point2f warp(cv::Point2f p) const {
        return {a * p.x - b * p.y + dx, b * p.x + a * p.y + dy};
    }
};

void predict_kalman(Kalman8& filter, int frame_gap, const FlowResult& flow) {
    // LK spans the whole source gap. Only the residual velocity needs dt.
    Mat8 transition{};
    for (int i : {0, 4}) {
        entry(transition, i, i) = entry(transition, i + 1, i + 1) = flow.a;
        entry(transition, i, i + 1) = -flow.b;
        entry(transition, i + 1, i) = flow.b;
        entry(transition, i + 2, i + 2) = entry(transition, i + 3, i + 3) = flow.scale;
    }
    const double dt = static_cast<double>(std::max(1, frame_gap));
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            entry(transition, row, col + 4) = dt * entry(transition, row, col);
        }
    }

    Vec8 predicted{};
    for (int row = 0; row < 8; ++row) {
        double total = 0.0;
        for (int col = 0; col < 8; ++col) {
            total += entry(transition, row, col) * filter.state[col];
        }
        predicted[row] = total;
    }
    predicted[0] += flow.dx;
    predicted[1] += flow.dy;
    // Size rates estimated during a zoom must not collapse a box across a gap.
    for (int i : {2, 3}) {
        predicted[i] = std::clamp(predicted[i], std::max(1.0, filter.state[i] * 0.75),
                                  filter.state[i] * 1.25);
    }
    filter.state = predicted;

    const Mat8 times = multiply(transition, filter.covariance);
    Mat8 propagated{};
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 8; ++col) {
            double total = 0.0;
            for (int k = 0; k < 8; ++k) {
                total += entry(times, row, k) * entry(transition, col, k);
            }
            entry(propagated, row, col) = total;
        }
    }
    const double process_noise[8] = {9.0, 9.0, 16.0, 16.0, 4.0, 4.0, 4.0, 4.0};
    for (int index = 0; index < 8; ++index) {
        entry(propagated, index, index) += process_noise[index] * dt;
    }
    filter.covariance = propagated;
}

void update_kalman(Kalman8& filter, const BBox& box, bool low_conf, float low_conf_r) {
    const double measurement[4] = {
        (static_cast<double>(box.x1) + box.x2) * 0.5,
        (static_cast<double>(box.y1) + box.y2) * 0.5,
        std::max(static_cast<double>(box.x2 - box.x1), static_cast<double>(kMinSize)),
        std::max(static_cast<double>(box.y2 - box.y1), static_cast<double>(kMinSize)),
    };
    const double r_diagonal[4] = {4.0, 4.0, 16.0, 16.0};
    const double scale = low_conf ? static_cast<double>(low_conf_r) : 1.0;
    std::array<double, 16> innovation{};
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            entry4(innovation, row, col) = entry(filter.covariance, row, col);
        }
        entry4(innovation, row, row) += r_diagonal[row] * scale;
    }
    std::array<double, 16> inverse{};
    if (!invert4(innovation, inverse)) {
        return;
    }

    double gain[8][4]{};
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 4; ++col) {
            double total = 0.0;
            for (int k = 0; k < 4; ++k) {
                total += entry(filter.covariance, row, k) *
                         entry4(inverse, k, col);
            }
            gain[row][col] = total;
        }
    }
    const double residual[4] = {
        measurement[0] - filter.state[0],
        measurement[1] - filter.state[1],
        measurement[2] - filter.state[2],
        measurement[3] - filter.state[3],
    };
    for (int row = 0; row < 8; ++row) {
        double increment = 0.0;
        for (int col = 0; col < 4; ++col) {
            increment += gain[row][col] * residual[col];
        }
        filter.state[row] += increment;
    }
    filter.state[2] = std::max(filter.state[2], static_cast<double>(kMinSize));
    filter.state[3] = std::max(filter.state[3], static_cast<double>(kMinSize));

    Mat8 updated = filter.covariance;
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 8; ++col) {
            double subtraction = 0.0;
            for (int k = 0; k < 4; ++k) {
                subtraction += gain[row][k] * entry(filter.covariance, k, col);
            }
            entry(updated, row, col) -= subtraction;
        }
    }
    for (int row = 0; row < 8; ++row) {
        for (int col = row; col < 8; ++col) {
            const double symmetric =
                0.5 * (entry(updated, row, col) + entry(updated, col, row));
            entry(updated, row, col) = symmetric;
            entry(updated, col, row) = symmetric;
        }
    }
    filter.covariance = updated;
}

BBox clipped_box(float center_x, float center_y, float box_width, float box_height,
                 int width, int height) {
    const float maximum_x = static_cast<float>(width);
    const float maximum_y = static_cast<float>(height);
    const float x1 = std::clamp(center_x - box_width * 0.5f, 0.0f, maximum_x);
    const float y1 = std::clamp(center_y - box_height * 0.5f, 0.0f, maximum_y);
    const float x2 = std::clamp(center_x + box_width * 0.5f, 0.0f, maximum_x);
    const float y2 = std::clamp(center_y + box_height * 0.5f, 0.0f, maximum_y);
    return {x1, y1, std::max(x2, x1), std::max(y2, y1)};
}

BBox box_from_state(const Vec8& state, int width, int height) {
    return clipped_box(static_cast<float>(state[0]), static_cast<float>(state[1]),
                       std::max(static_cast<float>(state[2]), kMinSize),
                       std::max(static_cast<float>(state[3]), kMinSize), width, height);
}

struct CenterTrack {
    explicit CenterTrack(const BBox& box)
        : filter((box.x1 + box.x2) * 0.5, (box.y1 + box.y2) * 0.5),
          w(std::max(kMinSize, box.x2 - box.x1)), h(std::max(kMinSize, box.y2 - box.y1)) {}

    BBox box(int width, int height) const {
        const auto& state = filter.state();
        return clipped_box(static_cast<float>(state[0]), static_cast<float>(state[1]),
                           w, h, width, height);
    }

    // Size is not a velocity: a single abrupt CNN resize must not keep growing
    // or collapsing the box during subsequent prediction-only frames.
    KalmanFilter2D filter;
    float w, h;
    cv::Point2f flow_position;
};

double intersection_area(const BBox& left, const BBox& right) {
    const double inter_x1 = std::max(left.x1, right.x1);
    const double inter_y1 = std::max(left.y1, right.y1);
    const double inter_x2 = std::min(left.x2, right.x2);
    const double inter_y2 = std::min(left.y2, right.y2);
    const double inter_width = std::max(0.0, static_cast<double>(inter_x2 - inter_x1));
    const double inter_height = std::max(0.0, static_cast<double>(inter_y2 - inter_y1));
    return inter_width * inter_height;
}

double box_iou(const BBox& left, const BBox& right) {
    const double intersection = intersection_area(left, right);
    const double left_area =
        std::max(0.0, static_cast<double>(left.x2 - left.x1)) *
        std::max(0.0, static_cast<double>(left.y2 - left.y1));
    const double right_area =
        std::max(0.0, static_cast<double>(right.x2 - right.x1)) *
        std::max(0.0, static_cast<double>(right.y2 - right.y1));
    const double union_area = left_area + right_area - intersection;
    return union_area > 0.0 ? intersection / union_area : 0.0;
}

struct Assignment {
    int row = 0;
    int col = 0;
};

std::vector<Assignment> solve_assignment(
    const std::vector<std::vector<double>>& input) {
    const int input_rows = static_cast<int>(input.size());
    if (input_rows == 0 || input.front().empty()) {
        return {};
    }
    const int input_cols = static_cast<int>(input.front().size());
    const bool transposed = input_rows > input_cols;
    const int rows = transposed ? input_cols : input_rows;
    const int cols = transposed ? input_rows : input_cols;
    std::vector<std::vector<double>> cost(
        static_cast<std::size_t>(rows), std::vector<double>(static_cast<std::size_t>(cols), 0.0));
    for (int row = 0; row < input_rows; ++row) {
        for (int col = 0; col < input_cols; ++col) {
            if (transposed) {
                cost[static_cast<std::size_t>(col)][static_cast<std::size_t>(row)] =
                    input[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)];
            } else {
                cost[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] =
                    input[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)];
            }
        }
    }

    const double infinity = std::numeric_limits<double>::infinity();
    std::vector<double> u(static_cast<std::size_t>(rows + 1), 0.0);
    std::vector<double> v(static_cast<std::size_t>(cols + 1), 0.0);
    std::vector<int> p(static_cast<std::size_t>(cols + 1), 0);
    std::vector<int> way(static_cast<std::size_t>(cols + 1), 0);
    for (int row = 1; row <= rows; ++row) {
        p[0] = row;
        int column0 = 0;
        std::vector<double> minimum(static_cast<std::size_t>(cols + 1), infinity);
        std::vector<char> used(static_cast<std::size_t>(cols + 1), 0);
        do {
            used[static_cast<std::size_t>(column0)] = 1;
            const int row0 = p[static_cast<std::size_t>(column0)];
            double delta = infinity;
            int column1 = 0;
            for (int column = 1; column <= cols; ++column) {
                if (used[static_cast<std::size_t>(column)]) {
                    continue;
                }
                const double current =
                    cost[static_cast<std::size_t>(row0 - 1)]
                        [static_cast<std::size_t>(column - 1)] -
                    u[static_cast<std::size_t>(row0)] -
                    v[static_cast<std::size_t>(column)];
                if (current < minimum[static_cast<std::size_t>(column)]) {
                    minimum[static_cast<std::size_t>(column)] = current;
                    way[static_cast<std::size_t>(column)] = column0;
                }
                if (minimum[static_cast<std::size_t>(column)] < delta) {
                    delta = minimum[static_cast<std::size_t>(column)];
                    column1 = column;
                }
            }
            for (int column = 0; column <= cols; ++column) {
                if (used[static_cast<std::size_t>(column)]) {
                    u[static_cast<std::size_t>(p[static_cast<std::size_t>(column)])] += delta;
                    v[static_cast<std::size_t>(column)] -= delta;
                } else if (column > 0) {
                    minimum[static_cast<std::size_t>(column)] -= delta;
                }
            }
            column0 = column1;
        } while (p[static_cast<std::size_t>(column0)] != 0);
        do {
            const int column1 = way[static_cast<std::size_t>(column0)];
            p[static_cast<std::size_t>(column0)] = p[static_cast<std::size_t>(column1)];
            column0 = column1;
        } while (column0 != 0);
    }

    std::vector<Assignment> result;
    for (int column = 1; column <= cols; ++column) {
        if (p[static_cast<std::size_t>(column)] == 0) {
            continue;
        }
        const int row = p[static_cast<std::size_t>(column)] - 1;
        const int col = column - 1;
        if (transposed) {
            result.push_back({col, row});
        } else {
            result.push_back({row, col});
        }
    }
    return result;
}

float median_of(std::span<float> values) {
    if (values.empty()) return 0.0f;
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

}  // namespace

struct OpticalFlowTracker::Impl {
    struct Track {
        using Filter = std::variant<CenterTrack, Kalman8>;
        Track(int track_id, const BBox& initial, bool kalman_track)
            : id(track_id), filter(kalman_track ? Filter(std::in_place_type<CenterTrack>, initial)
                                                : Filter(initialize_kalman(initial))) {}

        int id;
        Filter filter;
        bool confirmed = false;
        int hits = 0;
        int missed = 0;
        int start_frame = 0;
        int last_observed_frame = 0;
        bool observed = false;
        bool low_conf = false;
        float confidence = 0.0f;
        bool bright_candidate = false;
        BBox box;
        BBox predicted_box;
        PositionCovariance predicted_covariance;
        float raw_area_px = 0.0f;
        float smooth_area_px = 0.0f;
        float smooth_aspect = 1.0f;
        float velocity_px_s = 0.0f;
        cv::Point2f previous_center;
        BBox last_detection;
        cv::Mat appearance;
        double last_obs_timestamp_s = 0.0;
        std::deque<cv::Point2f> trail;
    };

    struct LostTrack {
        int id;
        int expired_at;
        BBox box;
        cv::Mat appearance;
    };

    Impl(int width, int height, TrackerOptions options)
        : width_(width), height_(height), options_(options), depth_(options.depth_model) {
        if (width <= 0 || height <= 0) {
            throw std::invalid_argument("tracker frame size must be positive");
        }
        if (!(options_.fps > 0.0f)) {
            options_.fps = 25.0f;
        }
        if (options_.min_hits < 1) {
            options_.min_hits = 1;
        }
        if (options_.trajectory_length < 1) {
            options_.trajectory_length = 30;
        }
        if (options_.trajectory_length > 30) {
            options_.trajectory_length = 30;
        }
        if (options_.max_age < 0) {
            options_.max_age = 0;
        }
        options_.max_flow_points = std::clamp(options_.max_flow_points, 0, 80);
        if (!(options_.flow_scale > 0.0f && options_.flow_scale <= 1.0f)) {
            throw std::invalid_argument("flow scale must be in (0, 1]");
        }
        options_.hsv_stride = std::clamp(options_.hsv_stride, 1, 48);
        const cv::Size size(cvRound(width * static_cast<double>(options_.flow_scale)),
                            cvRound(height * static_cast<double>(options_.flow_scale)));
        const auto pixels = static_cast<std::size_t>(size.width) * size.height;
        flow_storage_ = std::make_unique<FrameArenaAllocator>(pixels * 2 + 128);
        if (pixels) {
            mask_ = cv::Mat(size, CV_8UC1, flow_storage_->take<uchar>(pixels));
            history_ = cv::Mat(size, CV_8UC1, flow_storage_->take<uchar>(pixels));
        }
        cached_points_.reserve(80);
        points_.reserve(80);
        next_points_.reserve(80);
        back_points_.reserve(80);
        status_.reserve(80);
        errors_.reserve(80);
        options_.ema_alpha = std::clamp(options_.ema_alpha, 0.0f, 1.0f);
    }

    void initialize_fov(const cv::Mat& gray) {
        const int width = gray.cols;
        const int height = gray.rows;
        fov_rect_ = cv::Rect2f(0.0f, 0.0f, static_cast<float>(width),
                               static_cast<float>(height));
        cv::Mat bright;
        cv::compare(gray, cv::Scalar(16), bright, cv::CMP_GT);
        const int bright_total = cv::countNonZero(bright);
        if (bright_total >= 64 && width > 8 && height > 8) {
            cv::Mat column_sum;
            cv::Mat row_sum;
            cv::reduce(bright, column_sum, 0, cv::REDUCE_SUM, CV_32S);
            cv::reduce(bright, row_sum, 1, cv::REDUCE_SUM, CV_32S);
            const int minimum_column = std::max(1, height / 50);
            const int minimum_row = std::max(1, width / 50);
            int left = -1;
            int right = -1;
            int top = -1;
            int bottom = -1;
            for (int x = 0; x < width; ++x) {
                const int sum = column_sum.at<int>(x);
                if (sum >= minimum_column * 255) {
                    if (left < 0) {
                        left = x;
                    }
                    right = x;
                }
            }
            for (int y = 0; y < height; ++y) {
                const int sum = row_sum.at<int>(y);
                if (sum >= minimum_row * 255) {
                    if (top < 0) {
                        top = y;
                    }
                    bottom = y;
                }
            }
            if (left >= 0 && right > left && top >= 0 && bottom > top) {
                fov_rect_ = cv::Rect2f(static_cast<float>(left), static_cast<float>(top),
                                       static_cast<float>(right - left + 1),
                                       static_cast<float>(bottom - top + 1));
            }
        }
        fov_area_ = fov_rect_.width * fov_rect_.height;
        fov_diagonal_ = static_cast<float>(
            std::sqrt(static_cast<double>(fov_rect_.width) * fov_rect_.width +
                      static_cast<double>(fov_rect_.height) * fov_rect_.height));
        fov_ready_ = true;
    }

    bool select_background(const cv::Mat& previous, bool adjacent) {
        const float s = options_.flow_scale;
        const cv::Rect bounds({}, previous.size());
        const cv::Rect roi = cv::Rect(cv::Rect2f(fov_rect_.x * s, fov_rect_.y * s,
            fov_rect_.width * s, fov_rect_.height * s)) & bounds;
        exclusions_.clear();
        for (const Track& track : tracks_) {
            const auto& b = track.box;
            const cv::Point tl(cvFloor((b.x1 - 8) * s), cvFloor((b.y1 - 8) * s));
            const cv::Point br(cvCeil((b.x2 + 8) * s) + 1, cvCeil((b.y2 + 8) * s) + 1);
            exclusions_.push_back(cv::Rect(tl, br) & bounds);
        }
        points_.clear();
        if (adjacent && cached_points_.size() >= kMinBackgroundPoints &&
            options_.max_flow_points >= static_cast<int>(kMinBackgroundPoints)) {
            // A lesion may have appeared over a previously valid background point.
            for (const auto& point : cached_points_) {
                const cv::Point pixel(cvRound(point.x), cvRound(point.y));
                if (!roi.contains(pixel)) continue;
                const auto luma = previous.at<uchar>(pixel);
                if (luma < 17 || luma > 239 || std::any_of(exclusions_.begin(), exclusions_.end(),
                        [&](const cv::Rect& rect) { return rect.contains(pixel); })) continue;
                points_.push_back(point);
                if (points_.size() == static_cast<std::size_t>(options_.max_flow_points)) break;
            }
        }
        if (points_.size() >= kMinBackgroundPoints) return true;
        points_.clear();
        if (roi.empty()) return false;
        mask_.create(previous.size(), CV_8UC1);
        if (roi != bounds) mask_.setTo(0);
        cv::inRange(previous(roi), cv::Scalar(17), cv::Scalar(239), mask_(roi));
        for (const auto& rect : exclusions_) {
            if (!rect.empty()) mask_(rect).setTo(0);
        }
        cv::goodFeaturesToTrack(previous, points_, options_.max_flow_points,
                                0.01, 8.0 * s, mask_, 3, false, 0.04);
        return false;
    }

    FlowResult estimate_flow(bool adjacent) {
        const bool reuse = select_background(previous_gray_, adjacent);
        if (adjacent && !reset_lcc_) {
            const auto start = steady_now_ns();
            const float scale = options_.flow_scale;
            lcc_gain_ = LumenConstrainedOdometry::calibrate(previous_gray_, current_gray_,
                {fov_rect_.x * scale, fov_rect_.y * scale, fov_rect_.width * scale, fov_rect_.height * scale},
                calibrated_gray_);
            lcc_ns_ = steady_now_ns() - start;
        }
        if (points_.empty()) return {};
        const auto count = points_.size();
        // Only global LK sees the adjusted plane. History and detector input stay unmodified.
        const auto& next = lcc_gain_ == 1 ? current_gray_ : calibrated_gray_;
        cv::calcOpticalFlowPyrLK(previous_gray_, next, points_, next_points_,
                                 status_, errors_, cv::Size(21, 21), 3);
        // Compact LK successes in-place. Fit and all downstream gates use source pixels.
        const float restore = 1.0f / options_.flow_scale;
        float error_sum = 0.0f;
        std::size_t valid = 0;
        for (std::size_t i = 0; i < count; ++i) {
            if (!status_[i]) continue;
            const auto to = next_points_[i] * restore;
            if (!fov_rect_.contains(to)) continue;
            points_[valid] = points_[i] * restore;
            next_points_[valid] = to;
            error_sum += errors_[i];
            ++valid;
        }
        points_.resize(valid);
        next_points_.resize(valid);
        FlowResult result = fit_motion();
        result.reused = reuse;
        float residual_sq = 0.0f;
        for (const auto& v : result.vectors) {
            result.motion += std::hypot(v.dx, v.dy);
            const auto fitted = result.warp({v.x, v.y});
            const float ex = fitted.x - (v.x + v.dx), ey = fitted.y - (v.y + v.dy);
            residual_sq += ex * ex + ey * ey;
        }
        const auto n = result.vectors.size();
        if (n) result.motion /= static_cast<float>(n);
        // Residual alone can look excellent on a tiny consensus after a scene cut.
        // A camera warp can still be useful during a fast sweep that vetoes skipping.
        result.coherent = n >= 6 && n * 3 >= count && error_sum <= 30.0f * static_cast<float>(valid) &&
                          residual_sq <= 9.0f * static_cast<float>(n);
        result.stable = n >= kMinBackgroundPoints && n * 5 >= count * 3 &&
            error_sum <= 18.0f * static_cast<float>(valid) &&
            residual_sq <= kMaxResidualRms * kMaxResidualRms * static_cast<float>(n) &&
            result.motion < kMaxStableMotion && result.motion * options_.fps < 300.0f;
        return result;
    }

    FlowResult fit_motion() {
        FlowResult result;
        result.vectors.reserve(points_.size());
        const auto vector_at = [&](std::size_t i) {
            const auto delta = next_points_[i] - points_[i];
            return FlowVector{points_[i].x, points_[i].y, delta.x, delta.y};
        };
        if (options_.similarity_flow && points_.size() >= 6) {
            cv::Mat inliers;
            const cv::Mat fit = cv::estimateAffinePartial2D(points_, next_points_, inliers, cv::RANSAC);
            if (!fit.empty() && cv::checkRange(fit) && cv::countNonZero(inliers) >= 6) {
                const double a = fit.at<double>(0, 0), b = fit.at<double>(1, 0);
                const double scale = std::hypot(a, b);
                if (scale > 1e-6) {
                    result.scale = static_cast<float>(std::clamp(scale, 0.85, 1.18));
                    result.angle = static_cast<float>(std::atan2(b, a));
                    result.a = static_cast<float>(a * result.scale / scale);
                    result.b = static_cast<float>(b * result.scale / scale);
                    // Preserve the motion of the image center when limiting zoom.
                    const double da = a - result.a, db = b - result.b;
                    result.dx = static_cast<float>(fit.at<double>(0, 2) +
                                                   (da * width_ - db * height_) * 0.5);
                    result.dy = static_cast<float>(fit.at<double>(1, 2) +
                                                   (db * width_ + da * height_) * 0.5);
                    for (std::size_t i = 0; i < points_.size(); ++i) {
                        if (inliers.ptr<uchar>()[i]) result.vectors.push_back(vector_at(i));
                    }
                    return result;
                }
            }
        }

        median_scratch_.reset();
        const auto n = points_.size();
        std::span<float> dx(median_scratch_.take<float>(n), n);
        std::span<float> dy(median_scratch_.take<float>(n), n);
        for (std::size_t i = 0; i < n; ++i) {
            const auto v = vector_at(i);
            dx[i] = v.dx;
            dy[i] = v.dy;
        }
        const float mx = median_of(dx), my = median_of(dy);
        const auto residual = [&](const FlowVector& v) { return std::hypot(v.dx - mx, v.dy - my); };
        for (std::size_t i = 0; i < n; ++i) dx[i] = residual(vector_at(i));
        const float limit = std::max(1.5f, median_of(dx) * 3.0f);
        std::size_t accepted = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto v = vector_at(i);
            if (residual(v) > limit) continue;
            dx[accepted] = v.dx;
            dy[accepted++] = v.dy;
            result.vectors.push_back(v);
        }
        result.dx = median_of(dx.first(accepted));
        result.dy = median_of(dy.first(accepted));
        return result;
    }

    void monitor_sweep(const FlowResult& flow, TrackerFrame& frame) {
        const float speed = flow.motion * options_.fps / static_cast<float>(frame.frame_gap);
        constexpr float alpha = 0.3f;
        sweep_ema_ += alpha * (speed - sweep_ema_);
        const bool valid_blur = std::isfinite(frame.blur_score);
        if (valid_blur) {
            blur_ema_ = has_frame_ ? blur_ema_ + alpha * (frame.blur_score - blur_ema_)
                                   : frame.blur_score;
        }
        const bool blurred = valid_blur && blur_ema_ < options_.blur_threshold;
        const bool reliable_blur = frame.frame_gap == 1 && flow.vectors.size() >= 4 &&
                                   blurred && frame.blur_score < options_.blur_threshold;
        const auto classify = [&](float instantaneous, float filtered, int& streak) {
            streak = reliable_blur && instantaneous >= 300 && filtered >= 300 ? streak + 1 : 0;
            return streak >= 3 ? 2 : (filtered >= 150 || blurred ? 1 : 0);
        };
        frame.camera_sweep_px_s = sweep_ema_;
        frame.calibrated_sweep_speed = sweep_ema_ * frame.relative_depth;
        frame.raw_withdrawal_status = classify(speed, sweep_ema_, raw_rapid_streak_);
        frame.withdrawal_status = classify(speed * frame.relative_depth,
                                           frame.calibrated_sweep_speed, rapid_streak_);
    }

    void update_mucosal_radar(const FlowResult& flow, TrackerFrame& frame) {
        const float cx = lumen_active_ ? lumen_.x * width_ : fov_rect_.x + fov_rect_.width * 0.5f;
        const float cy = lumen_active_ ? lumen_.y * height_ : fov_rect_.y + fov_rect_.height * 0.5f;
        const float clarity = std::clamp((frame.blur_score - 20.0f) / 140.0f, 0.2f, 1.0f) *
                              (1.0f - 0.7f * std::clamp(frame.glare_ratio, 0.0f, 1.0f));
        // Integrate at most one motion sample per 10-degree sector per frame.
        std::array<float, 36> motion{};
        constexpr float pi = std::numbers::pi_v<float>;
        for (const auto& v : flow.vectors) {
            const float dx = (flow.a - 1) * v.x - flow.b * v.y + flow.dx;
            const float dy = flow.b * v.x + (flow.a - 1) * v.y + flow.dy;
            const float x = v.x + dx * 0.5f - cx;
            const float y = v.y + dy * 0.5f - cy;
            if (std::hypot(x, y) < 0.05f * fov_diagonal_) continue;
            const float angle = std::atan2(y, x) + 1.25f * pi;
            const int bin = static_cast<int>(angle * 18 / pi) % 36;
            motion[bin] = std::max(motion[bin], std::min(1.0f, std::hypot(dx, dy) / 4.0f));
        }
        // Clockwise from left, up, right, down; wire order is up, down, left, right.
        constexpr int quadrant[] = {2, 0, 3, 1};
        const int gap = std::max(1, frame.frame_gap);
        const float decay = std::pow(0.97f, static_cast<float>(gap));
        for (std::size_t i = 0; i < motion.size(); ++i) {
            auto& evidence = angular_evidence_[i];
            evidence = std::min(1.0f, decay * evidence + 0.09f * clarity * motion[i] / gap);
            frame.quadrant_coverage[quadrant[i / 9]] += evidence;
        }
        for (int i = 0; i < 4; ++i) {
            auto& value = frame.quadrant_coverage[i];
            value *= 100.0f / 9.0f;
            if (frame.withdrawal_status == 2 && value < kQuadrantCoverageThreshold) frame.blind_spot_mask |= 1 << i;
        }
    }

    static cv::Point2f center(const BBox& box) {
        return {(box.x1 + box.x2) * 0.5f, (box.y1 + box.y2) * 0.5f};
    }

    // A bright core supports a reflection/bubble hypothesis, not a ground-truth label.
    static bool bright_core(const Track& track, const cv::Mat& bgr) {
        if (bgr.empty() || track.confidence < 0.70f) return false;
        const auto& b = track.last_detection;
        const cv::Rect roi = cv::Rect(cv::Point(cvFloor(b.x1), cvFloor(b.y1)),
                                     cv::Point(cvCeil(b.x2), cvCeil(b.y2))) & cv::Rect({}, bgr.size());
        int bright = 0, total = 0;
        for (int y = roi.y; y < roi.br().y; y += 2) {
            const auto* p = bgr.ptr<cv::Vec3b>(y);
            for (int x = roi.x; x < roi.br().x; x += 2) {
                bright += std::min({p[x][0], p[x][1], p[x][2]}) >= 215;
                ++total;
            }
        }
        return bright >= 2 && bright * 200 >= total;
    }

    void retire(const Track& track, int last_covered_frame) {
        if (!track.confirmed) {
            ++filtered_noise_;
        } else if (!track.appearance.empty()) {
            if (gallery_.size() == 64) gallery_.erase(gallery_.begin());
            gallery_.push_back({track.id, last_covered_frame + options_.max_age + 1,
                                track.last_detection, track.appearance});
        }
    }

    bool recover_coasting(Track& track, const cv::Mat& hist) {
        // A new confirmation can precede expiry of the old, drifting prior.
        Track* best = nullptr;
        double distance = 0.38;
        const auto& box = track.last_detection;
        const float w = box.x2 - box.x1, h = box.y2 - box.y1;
        for (auto& old : tracks_) {
            if (old.observed || old.appearance.empty() || old.missed < 3 ||
                old.last_observed_frame >= track.start_frame) continue;
            const float dw = old.box.x2 - old.box.x1, dh = old.box.y2 - old.box.y1;
            if (dw < 0.5f * w || dw > 2 * w || dh < 0.5f * h || dh > 2 * h) continue;
            const float span = std::max(std::hypot(w, h), std::hypot(dw, dh));
            if (cv::norm(center(box) - center(old.box)) >
                std::min(0.20f * fov_diagonal_, 1.25f * span)) continue;
            const double d = cv::compareHist(hist, old.appearance, cv::HISTCMP_BHATTACHARYYA);
            if (d <= distance) {
                distance = d;
                best = &old;
            }
        }
        if (!best) return false;
        track.id = std::exchange(best->id, 0);
        track.appearance = std::move(best->appearance);
        return true;
    }

    bool update_appearance(Track& track, const cv::Mat& bgr, bool just_confirmed) {
        const auto& box = track.last_detection;
        const auto c = center(box);
        const float w = (box.x2 - box.x1) * 0.4f, h = (box.y2 - box.y1) * 0.4f;
        const cv::Rect roi(cv::Point(cvFloor(c.x - w), cvFloor(c.y - h)),
                           cv::Point(cvCeil(c.x + w), cvCeil(c.y + h)));
        cv::Mat core = bgr(roi & cv::Rect(0, 0, width_, height_));
        if (core.empty()) return false;
        if (core.total() > 48 * 48) {
            cv::resize(core, sampled_, {48, 48}, 0, 0, cv::INTER_NEAREST);
            core = sampled_;
        }
        const int stride = options_.hsv_stride;
        if (stride > 1) {
            sparse_.create(1 + (core.rows - 1) / stride, 1 + (core.cols - 1) / stride, CV_8UC3);
            for (int y = 0; y < sparse_.rows; ++y) {
                const auto* src = core.ptr<cv::Vec3b>(y * stride);
                auto* dst = sparse_.ptr<cv::Vec3b>(y);
                for (int x = 0; x < sparse_.cols; ++x) dst[x] = src[x * stride];
            }
            core = sparse_;
        }
        cv::cvtColor(core, hsv_, cv::COLOR_BGR2HSV);
        // H is in [0,180), S in [0,256). Each sampled pixel votes exactly once.
        float bins[16][8]{};
        for (int y = 0; y < hsv_.rows; ++y) {
            const auto* row = hsv_.ptr<cv::Vec3b>(y);
            for (int x = 0; x < hsv_.cols; ++x) {
                ++bins[row[x][0] * 16 / 180][row[x][1] / 32];
            }
        }
        cv::Mat hist(16, 8, CV_32F, bins);
        hist *= 1.0 / static_cast<double>(hsv_.total());

        bool recovered = false;
        if (just_confirmed) {
            auto best = gallery_.end();
            double distance = 0.38;
            for (auto it = gallery_.begin(); it != gallery_.end(); ++it) {
                if (it->expired_at - options_.max_age - 1 >= track.start_frame ||
                    cv::norm(c - center(it->box)) > 0.25 * fov_diagonal_) continue;
                const double d = cv::compareHist(hist, it->appearance, cv::HISTCMP_BHATTACHARYYA);
                if (d <= distance) {
                    distance = d;
                    best = it;
                }
            }
            if (best != gallery_.end()) {
                track.id = best->id;
                track.appearance = best->appearance;
                gallery_.erase(best);
                ++gallery_recoveries_;
                recovered = true;
            } else {
                recovered = recover_coasting(track, hist);
            }
            if (recovered) ++reid_recoveries_;
        }
        if (track.appearance.empty()) {
            track.appearance = hist.clone();
        } else {
            cv::addWeighted(track.appearance, 0.75, hist, 0.25, 0, track.appearance);
        }
        return recovered;
    }

    float clipped_area(const BBox& box) const {
        const float x1 = std::max(box.x1, fov_rect_.x);
        const float y1 = std::max(box.y1, fov_rect_.y);
        const float x2 = std::min(box.x2, fov_rect_.x + fov_rect_.width);
        const float y2 = std::min(box.y2, fov_rect_.y + fov_rect_.height);
        const float width = std::max(0.0f, x2 - x1);
        const float height = std::max(0.0f, y2 - y1);
        return width * height;
    }

    float normalized_area_pct(float area_px) const {
        if (!(fov_area_ > 0.0f)) {
            return 0.0f;
        }
        return std::clamp(area_px / fov_area_ * 100.0f, 0.0f, 100.0f);
    }

    float equivalent_diameter_pct(float area_px) const {
        if (!(fov_diagonal_ > 0.0f) || area_px <= 0.0f) {
            return 0.0f;
        }
        const double diameter = std::sqrt(4.0 * static_cast<double>(area_px) / kPi);
        return static_cast<float>(diameter / fov_diagonal_ * 100.0);
    }

    void normalize_detections(const std::vector<TrackDetection>& input,
                              std::vector<TrackDetection>& output) const {
        output.clear();
        output.reserve(input.size());
        const float max_x = static_cast<float>(width_);
        const float max_y = static_cast<float>(height_);
        for (const TrackDetection& raw : input) {
            const BBox& box = raw.box;
            if (!std::isfinite(box.x1) || !std::isfinite(box.y1) ||
                !std::isfinite(box.x2) || !std::isfinite(box.y2) ||
                !std::isfinite(raw.score)) {
                continue;
            }
            BBox clipped{
                std::clamp(box.x1, 0.0f, max_x),
                std::clamp(box.y1, 0.0f, max_y),
                std::clamp(box.x2, 0.0f, max_x),
                std::clamp(box.y2, 0.0f, max_y),
            };
            if (!(clipped.x2 > clipped.x1 && clipped.y2 > clipped.y1)) {
                continue;
            }
            output.push_back({clipped, raw.score});
        }
    }

    bool plausible_recovery(const Track& track, const TrackDetection& detection,
                            double distance) const {
        if (!track.confirmed || track.missed == 0) {
            return false;
        }
        const double w = track.box.x2 - track.box.x1;
        const double h = track.box.y2 - track.box.y1;
        const double dw = detection.box.x2 - detection.box.x1;
        const double dh = detection.box.y2 - detection.box.y1;
        if (w < 1 || h < 1 || dw < 1 || dh < 1) {
            return false;
        }
        const bool weak = detection.score < options_.high_conf;
        // Cropping at the image boundary distorts aspect and center. For a
        // scale change, require most of the strong observation inside the prior.
        const bool clipped = track.box.x1 <= 0 || track.box.y1 <= 0 ||
                             track.box.x2 >= width_ || track.box.y2 >= height_;
        if (!weak && clipped && dw < w && dh < h &&
            dw * dh >= 0.0625 * w * h &&
            intersection_area(track.box, detection.box) >= 0.75 * dw * dh) {
            return true;
        }
        const double min_scale = weak ? 0.40 : 0.22;
        const double aspect_change = (dw / dh) / (w / h);
        const double span = std::max(std::hypot(w, h), std::hypot(dw, dh));
        return std::min(w, dw) >= min_scale * std::max(w, dw) &&
               std::min(h, dh) >= min_scale * std::max(h, dh) &&
               aspect_change >= 0.55 && aspect_change <= 1.8 &&
               distance <= std::min(0.10 * fov_diagonal_, (weak ? 0.40 : 0.55) * span);
    }

    double observation_variance(int id, double base) const {
        return KalmanFilter2D::observation_variance(base, id == boundary_id_ ? boundary_score_ : -1.f);
    }

    double cnn_variance(int id, const CenterTrack& motion, bool low_conf) const {
        const double sigma = std::max(3.0, 0.035 * std::min(motion.w, motion.h));
        return observation_variance(id, sigma * sigma * (low_conf ? std::max(1.0f, options_.low_conf_r) : 1.0f));
    }

    std::vector<Assignment> associate(const std::vector<Track*>& tracks,
                                      const std::vector<TrackDetection>& detections,
                                      float min_iou) const {
        std::vector<Assignment> accepted;
        if (tracks.empty() || detections.empty()) {
            return accepted;
        }
        const int track_count = static_cast<int>(tracks.size());
        const int detection_count = static_cast<int>(detections.size());
        std::vector<std::vector<double>> cost(
            static_cast<std::size_t>(track_count),
            std::vector<double>(static_cast<std::size_t>(detection_count), 1.0e6));
        const double diagonal = std::max(1.0, static_cast<double>(fov_diagonal_));
        for (int row = 0; row < track_count; ++row) {
            const Track& track = *tracks[static_cast<std::size_t>(row)];
            const double track_cx = (track.box.x1 + track.box.x2) * 0.5;
            const double track_cy = (track.box.y1 + track.box.y2) * 0.5;
            for (int col = 0; col < detection_count; ++col) {
                const TrackDetection& detection = detections[static_cast<std::size_t>(col)];
                const double iou = box_iou(track.box, detection.box);
                const double center_dx =
                    (detection.box.x1 + detection.box.x2) * 0.5 - track_cx;
                const double center_dy =
                    (detection.box.y1 + detection.box.y2) * 0.5 - track_cy;
                const double distance = std::hypot(center_dx, center_dy);
                if (iou < min_iou && !plausible_recovery(track, detection, distance)) {
                    continue;
                }
                double normalized_distance = distance / diagonal;
                if (const auto* motion = std::get_if<CenterTrack>(&track.filter)) {
                    const auto c = center(detection.box);
                    const double variance = cnn_variance(track.id, *motion, detection.score < options_.high_conf);
                    const double d2 = motion->filter.mahalanobis_squared(c.x, c.y, variance);
                    if (!(d2 <= KalmanFilter2D::gate_squared)) continue;
                    normalized_distance = d2 / KalmanFilter2D::gate_squared;
                }
                cost[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] =
                    0.7 * (1.0 - iou) + 0.3 * normalized_distance;
            }
        }
        const std::vector<Assignment> assignments = solve_assignment(cost);
        accepted.reserve(assignments.size());
        for (const Assignment& assignment : assignments) {
            if (assignment.row < 0 || assignment.row >= track_count ||
                assignment.col < 0 || assignment.col >= detection_count) {
                continue;
            }
            if (cost[static_cast<std::size_t>(assignment.row)]
                    [static_cast<std::size_t>(assignment.col)] >= 1.0e6) {
                continue;
            }
            accepted.push_back(assignment);
        }
        return accepted;
    }

    Track& create_track(const TrackDetection& detection, int frame_index,
                        double timestamp_s) {
        Track track(next_id_++, detection.box, options_.kalman_track);
        track.hits = 1;
        track.missed = 0;
        track.start_frame = frame_index;
        track.last_observed_frame = frame_index;
        track.observed = true;
        track.low_conf = false;
        track.confidence = detection.score;
        const auto* motion = std::get_if<CenterTrack>(&track.filter);
        track.box = motion ? motion->box(width_, height_)
                           : box_from_state(std::get<Kalman8>(track.filter).state, width_, height_);
        track.predicted_box = track.box;
        track.raw_area_px = clipped_area(detection.box);
        track.smooth_area_px = track.raw_area_px;
        track.smooth_aspect =
            std::max(1.0f, track.box.x2 - track.box.x1) /
            std::max(1.0f, track.box.y2 - track.box.y1);
        track.velocity_px_s = 0.0f;
        track.last_detection = detection.box;
        track.previous_center = center(detection.box);
        track.last_obs_timestamp_s = timestamp_s;
        track.trail.push_back(track.previous_center);
        tracks_.push_back(std::move(track));
        return tracks_.back();
    }

    void apply_observation(Track& track, const TrackDetection& detection,
                           int frame_index, bool low_conf, double timestamp_s) {
        const auto observed = center(detection.box);
        if (auto* motion = std::get_if<CenterTrack>(&track.filter)) {
            // Association has already tested this exact innovation and noise.
            motion->filter.update(observed.x, observed.y, cnn_variance(track.id, *motion, low_conf));
            const float weight = low_conf ? 0.25f : 0.65f;
            motion->w += weight * (std::max(kMinSize, detection.box.x2 - detection.box.x1) - motion->w);
            motion->h += weight * (std::max(kMinSize, detection.box.y2 - detection.box.y1) - motion->h);
            track.box = motion->box(width_, height_);
        } else {
            auto& legacy = std::get<Kalman8>(track.filter);
            update_kalman(legacy, detection.box, low_conf, options_.low_conf_r);
            track.box = box_from_state(legacy.state, width_, height_);
        }
        track.raw_area_px = clipped_area(detection.box);
        track.smooth_area_px =
            options_.ema_alpha * track.raw_area_px +
            (1.0f - options_.ema_alpha) * track.smooth_area_px;
        const float aspect =
            std::max(1.0f, detection.box.x2 - detection.box.x1) /
            std::max(1.0f, detection.box.y2 - detection.box.y1);
        track.smooth_aspect =
            options_.ema_alpha * aspect +
            (1.0f - options_.ema_alpha) * track.smooth_aspect;

        double delta_time = timestamp_s - track.last_obs_timestamp_s;
        if (!std::isfinite(delta_time) || delta_time <= 1e-6 || delta_time > 10.0) {
            const int delta = std::max(1, frame_index - track.last_observed_frame);
            delta_time = static_cast<double>(delta) / options_.fps;
        }
        const float speed = static_cast<float>(cv::norm(observed - track.previous_center) / delta_time);
        track.velocity_px_s = options_.ema_alpha * speed +
                              (1.0f - options_.ema_alpha) * track.velocity_px_s;
        track.last_detection = detection.box;
        track.previous_center = observed;
        track.last_obs_timestamp_s = timestamp_s;
        track.last_observed_frame = frame_index;
        track.observed = true;
        track.low_conf = low_conf;
        track.confidence = detection.score;
        track.hits += 1;
        track.missed = 0;
        track.trail.push_back(observed);
        while (static_cast<int>(track.trail.size()) > options_.trajectory_length) {
            track.trail.pop_front();
        }
    }

    TrackInfo build_info(const Track& track, int frame_index) const {
        TrackInfo info;
        info.id = track.id;
        info.state = track.observed ? TrackState::Confirmed : TrackState::CoastingPredicted;
        info.box = track.box;
        info.predicted_box = track.predicted_box;
        info.confidence = track.confidence;
        info.observed = track.observed;
        info.low_conf = track.low_conf;
        info.hits = track.hits;
        info.missed = track.missed;
        info.age = std::max(0, frame_index - track.start_frame);
        info.duration_sec = static_cast<float>(info.age) / options_.fps;
        info.norm_area_pct = normalized_area_pct(track.smooth_area_px);
        info.eq_diameter_pct = equivalent_diameter_pct(track.smooth_area_px);
        info.aspect_ratio = track.smooth_aspect;
        info.velocity_px_s = track.velocity_px_s;
        info.trail_count = static_cast<int>(
            std::min<std::size_t>(track.trail.size(), 30));
        std::size_t offset = track.trail.size() - static_cast<std::size_t>(info.trail_count);
        for (int index = 0; index < info.trail_count; ++index) {
            const cv::Point2f& point = track.trail[offset + static_cast<std::size_t>(index)];
            info.trail_x[static_cast<std::size_t>(index)] = point.x;
            info.trail_y[static_cast<std::size_t>(index)] = point.y;
        }
        return info;
    }

    bool adjacent(int frame_index) const {
        return has_frame_ && static_cast<std::int64_t>(frame_index) - last_frame_index_ == 1;
    }

    static bool safe_area(float area, float reference) {
        return reference > 0 && area >= 0.8f * reference && area <= 1.25f * reference;
    }

    ExtrapolationRejection check_target_flow(const BBox& box, cv::Point2f expected_delta,
                                             CenterTrack* motion) {
        using Reject = ExtrapolationRejection;
        const float s = options_.flow_scale;
        const cv::Rect bounds({}, previous_gray_.size());
        const cv::Rect roi = cv::Rect(cv::Point(cvCeil(box.x1 * s), cvCeil(box.y1 * s)),
                                      cv::Point(cvCeil(box.x2 * s), cvCeil(box.y2 * s))) & bounds;
        if (roi.width < 8 || roi.height < 8) return Reject::Support;
        // Camera vectors already own their source coordinates. Reuse LK scratch, not
        // the background features (which deliberately exclude the target).
        cv::goodFeaturesToTrack(previous_gray_(roi), points_, 16, 0.01, std::max(2.0f, 5.0f * s));
        const auto count = points_.size();
        if (count < kMinTargetPoints) return Reject::Support;
        constexpr int pad = 16;
        const cv::Rect patch = cv::Rect(roi.x - pad, roi.y - pad, roi.width + 2 * pad,
                                        roi.height + 2 * pad) & bounds;
        const cv::Point2f offset(roi.tl() - patch.tl());
        for (auto& p : points_) p += offset;
        const cv::Mat before = previous_gray_(patch), after = current_gray_(patch);
        cv::calcOpticalFlowPyrLK(before, after, points_, next_points_, status_, cv::noArray(), {15, 15}, 2);
        std::size_t valid = 0;
        for (std::size_t i = 0; i < count; ++i) {
            if (!status_[i]) continue;
            points_[valid] = points_[i];
            next_points_[valid++] = next_points_[i];
        }
        if (valid < kMinTargetPoints) return Reject::Support;
        next_points_.resize(valid);
        cv::calcOpticalFlowPyrLK(after, before, next_points_, back_points_, status_, errors_, {15, 15}, 2);
        const float limit = kMaxRoundTrip * s;
        cv::Point2f from{}, to{};
        std::size_t n = 0;
        for (std::size_t i = 0; i < valid; ++i) {
            if (!status_[i]) continue;
            const auto error = back_points_[i] - points_[i];
            if (!(error.dot(error) <= limit * limit)) return Reject::ForwardBackward;
            if (errors_[i] > 18.0f) continue;
            points_[n] = points_[i];
            next_points_[n] = next_points_[i];
            from += points_[n];
            to += next_points_[n];
            ++n;
        }
        if (n < kMinTargetPoints || n * 4 < count * 3) return Reject::Support;
        const float weight = 1.0f / static_cast<float>(n);
        from *= weight;
        to *= weight;
        // Squared local similarity scale is the area ratio. Centering removes
        // translation; dot and cross retain rotation without another RANSAC fit.
        float spread = 0, dot = 0, cross = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto a = points_[i] - from, b = next_points_[i] - to;
            spread += a.dot(a);
            dot += a.dot(b);
            cross += a.x * b.y - a.y * b.x;
        }
        if (!safe_area(dot * dot + cross * cross, spread * spread)) return Reject::Scale;
        const auto residual = to - from - expected_delta * s;
        if (!(residual.dot(residual) <= limit * limit)) return Reject::Drift;
        if (motion) motion->flow_position = center(box) + (to - from) * (1.0f / s);
        return Reject::None;
    }

    ExtrapolationRejection check_extrapolation() {
        using Reject = ExtrapolationRejection;
        if (!flow_.stable || rapid_streak_ || raw_rapid_streak_) return Reject::Motion;
        // Decay only the gate's confidence, never the last CNN measurement.
        const float decay = consecutive_skips_ == 0 ? 0.9f : 0.81f;
        for (Track& track : tracks_) {
            if (track.confidence * decay < options_.high_conf) return Reject::Confidence;
            // Preview only: the matching update advances each filter exactly once.
            auto* motion = std::get_if<CenterTrack>(&track.filter);
            cv::Point2f c;
            float w, h;
            if (motion) {
                const auto& state = motion->filter.state();
                c = flow_.warp({static_cast<float>(state[0] + state[2]),
                                static_cast<float>(state[1] + state[3])});
                w = motion->w * flow_.scale;
                h = motion->h * flow_.scale;
            } else {
                const auto& state = std::get<Kalman8>(track.filter).state;
                c = flow_.warp({static_cast<float>(state[0] + state[4]),
                                static_cast<float>(state[1] + state[5])});
                w = static_cast<float>(state[2] + state[6]) * flow_.scale;
                h = static_cast<float>(state[3] + state[7]) * flow_.scale;
            }
            const auto& measured = track.last_detection;
            const float mw = measured.x2 - measured.x1, mh = measured.y2 - measured.y1;
            if (!safe_area(w, mw) || !safe_area(h, mh) || !safe_area(w * h, mw * mh) ||
                !safe_area(clipped_area({c.x - w / 2, c.y - h / 2, c.x + w / 2, c.y + h / 2}),
                           track.raw_area_px)) return Reject::Scale;
            const auto drift = c - center(measured);
            const float limit = std::min(12.0f, 0.3f * std::min(mw, mh));
            if (drift.dot(drift) > limit * limit) return Reject::Drift;
            const auto rejection = check_target_flow(track.box, c - center(track.box), motion);
            if (rejection != Reject::None) return rejection;
        }
        return Reject::None;
    }

    void ensure_flow(const cv::Mat& gray, int frame_index, bool auto_gate, cv::Mat* gray_half) {
        if (gray.empty() || gray.type() != CV_8UC1) {
            throw std::invalid_argument("tracker requires a CV_8UC1 gray frame");
        }
        if (prepared_ && prepared_index_ == frame_index && prepared_size_ == gray.size() &&
            prepared_half_ == gray_half) return;
        if (borrowed_half_) current_gray_.release();
        borrowed_half_ = false;
        flow_start_ns_ = steady_now_ns();
        ScopedTraceEvent flow_trace(profiler_, "flow_4dof", "tracker",
                                    static_cast<std::uint64_t>(std::max(0, frame_index)));
        flow_ = {};
        lcc_gain_ = 1;
        lcc_ns_ = 0;
        const double s = options_.flow_scale;
        const cv::Size scaled(cvRound(gray.cols * s), cvRound(gray.rows * s));
        if (options_.max_flow_points && scaled.width > 0 && scaled.height > 0) {
            borrowed_half_ = s == 0.5 && gray_half && (gray_half->u || options_.arena_half) &&
                gray_half->type() == CV_8UC1 && gray_half->size() == scaled;
            if (borrowed_half_) current_gray_ = *gray_half;
            else if (s == 1.0) gray.copyTo(current_gray_);
            else cv::resize(gray, current_gray_, {}, s, s, cv::INTER_AREA);
            if (previous_gray_.size() == current_gray_.size() &&
                gray.cols == width_ && gray.rows == height_) {
                flow_ = estimate_flow(adjacent(frame_index));
            }
        } else {
            current_gray_.release();
        }
        if (auto_gate && adjacent(frame_index) && consecutive_skips_ < 2 && !tracks_.empty() &&
            std::all_of(tracks_.begin(), tracks_.end(), [&](const Track& t) {
                return t.confirmed && !t.low_conf && t.confidence >= options_.high_conf && t.missed == 0;
            })) {
            flow_.rejection = check_extrapolation();
            flow_.can_skip = flow_.rejection == ExtrapolationRejection::None;
        }
        flow_done_ns_ = steady_now_ns();
        prepared_index_ = frame_index;
        prepared_size_ = gray.size();
        prepared_half_ = gray_half;
        prepared_ = true;
    }

    void associate_frame(const std::vector<TrackDetection>& detections, TrackerFrame& frame,
                         double timestamp_s, const TrackerTraceCallback& trace, const cv::Mat& bgr) {
        const int frame_index = frame.frame_index, frame_gap = frame.frame_gap;
        const bool is_degraded = frame.is_degraded;
        const float effective_min_iou = options_.min_iou * (is_degraded ? 0.5f : 1.0f);
        std::vector<TrackDetection> normalized;
        normalize_detections(detections, normalized);
        std::vector<TrackDetection> high;
        std::vector<TrackDetection> low;
        for (const TrackDetection& detection : normalized) {
            if (detection.score >= options_.high_conf) {
                high.push_back(detection);
            } else if (detection.score >= options_.low_conf) {
                low.push_back(detection);
            }
        }

        std::vector<Track*> all_tracks;
        all_tracks.reserve(tracks_.size());
        for (Track& track : tracks_) {
            all_tracks.push_back(&track);
        }
        std::vector<char> matched_high(high.size(), 0);
        for (const Assignment& assignment :
             associate(all_tracks, high, effective_min_iou)) {
            Track& track = *all_tracks[static_cast<std::size_t>(assignment.row)];
            apply_observation(track, high[static_cast<std::size_t>(assignment.col)],
                              frame_index, false, timestamp_s);
            matched_high[static_cast<std::size_t>(assignment.col)] = 1;
        }

        std::vector<Track*> low_candidates;
        low_candidates.reserve(tracks_.size());
        for (Track& track : tracks_) {
            if (!track.confirmed || track.observed) {
                continue;
            }
            low_candidates.push_back(&track);
        }
        for (const Assignment& assignment :
             associate(low_candidates, low, effective_min_iou)) {
            Track& track = *low_candidates[static_cast<std::size_t>(assignment.row)];
            apply_observation(track, low[static_cast<std::size_t>(assignment.col)],
                              frame_index, true, timestamp_s);
        }

        std::erase_if(tracks_, [&](Track& track) {
            if (track.observed) {
                return false;
            }
            if (!track.confirmed) {
                // A gap in the source is not evidence of a transient disappearance.
                if (track.bright_candidate && frame_gap == 1 &&
                    frame_index - track.start_frame == track.hits && track.hits <= 2) {
                    frame.mining_events.push_back({MiningEvent::Kind::Transient, track.id,
                        track.last_observed_frame, track.confidence, track.last_detection});
                }
                ++filtered_noise_;
                return true;
            }
            // Keep camera motion, but do not integrate an unobserved zoom indefinitely.
            if (auto* legacy = std::get_if<Kalman8>(&track.filter)) {
                legacy->state[6] = legacy->state[7] = 0.0;
                const double damping = std::pow(0.7, frame_gap);
                legacy->state[4] *= damping;
                legacy->state[5] *= damping;
            }
            ++track.missed;
            if (track.missed <= options_.max_age) return false;
            retire(track, frame_index - track.missed);
            return true;
        });

        for (std::size_t index = 0; index < high.size(); ++index) {
            if (matched_high[index]) {
                continue;
            }
            create_track(high[index], frame_index, timestamp_s);
        }
        const auto reid_start = steady_now_ns();
        std::erase_if(gallery_, [frame_index](const LostTrack& lost) {
            return frame_index - lost.expired_at > 75;
        });
        for (Track& track : tracks_) {
            if (track.hits < options_.min_hits) {
                track.bright_candidate = bright_core(track, bgr);
                continue;
            }
            const bool just_confirmed = !track.confirmed;
            track.confirmed = true;
            bool recovered = false;
            if (options_.appearance_reid && !bgr.empty() && track.observed &&
                !is_degraded && !track.low_conf) {
                const int before = gallery_recoveries_;
                recovered = update_appearance(track, bgr, just_confirmed);
                if (gallery_recoveries_ != before) {
                    frame.mining_events.push_back({MiningEvent::Kind::GalleryRecovery, track.id,
                        frame_index, track.confidence, track.last_detection});
                }
            }
            if (just_confirmed && !recovered) ++confirmed_tracks_;
        }
        std::erase_if(tracks_, [](const Track& t) { return t.id == 0; });
        if (trace) trace("Appearance_ReID", reid_start, steady_now_ns());
    }

    TrackerFrame update(const std::vector<TrackDetection>& detections,
                        int frame_index, const cv::Mat& gray,
                        double blur_score, double glare_ratio, double timestamp_s,
                        const TrackerTraceCallback& trace, const cv::Mat& bgr, bool skipped,
                        cv::Mat* gray_half) {
        if (!bgr.empty() && (bgr.size() != gray.size() || bgr.type() != CV_8UC3)) {
            throw std::invalid_argument("Re-ID requires a matching BGR frame");
        }
        ensure_flow(gray, frame_index, skipped && options_.kalman_track, gray_half);
        prepared_ = false;
        auto& flow = flow_;
        if (trace) trace("LK_OpticalFlow", flow_start_ns_, flow_done_ns_);
        if (!fov_ready_ || width_ != gray.cols || height_ != gray.rows) {
            width_ = gray.cols;
            height_ = gray.rows;
            initialize_fov(gray);
        }
        const std::uint64_t association_start_ns = steady_now_ns();
        const int frame_gap = has_frame_ ? std::max(1, frame_index - last_frame_index_) : 1;
        TrackerFrame frame;
        frame.frame_index = frame_index;
        frame.frame_gap = frame_gap;
        frame.is_degraded =
            (std::isfinite(blur_score) && blur_score < options_.blur_threshold) ||
            (std::isfinite(glare_ratio) && glare_ratio > options_.glare_threshold);
        // Missing source frames age tracks. Deliberately skipping inference does not.
        std::erase_if(tracks_, [&](Track& track) {
            track.missed += frame_gap - 1;
            if (track.missed <= options_.max_age) return false;
            retire(track, frame_index - 1 - track.missed);
            return true;
        });
        for (Track& track : tracks_) {
            if (auto* motion = std::get_if<CenterTrack>(&track.filter)) {
                // Camera motion spans the gap once. After prolonged loss, stop
                // carrying an old residual velocity indefinitely across the image.
                const double retention = track.missed >= 2 ? std::pow(0.7, frame_gap) : 1.0;
                // Background LK is a noisy camera estimate, not exact target motion.
                // Parallax grows with sweep; a rejected warp leaves more uncertainty.
                const double warp_sigma = std::min(12.0, flow.motion * (flow.coherent ? 0.25 : 0.5));
                const double warp_variance = warp_sigma * warp_sigma;
                if (flow.coherent) {
                    motion->filter.predict(frame_gap, flow.a, flow.b, flow.dx, flow.dy, retention, warp_variance);
                    motion->w = std::max(kMinSize, motion->w * flow.scale);
                    motion->h = std::max(kMinSize, motion->h * flow.scale);
                    track.previous_center = flow.warp(track.previous_center);
                } else {
                    motion->filter.predict(frame_gap, 1, 0, 0, 0, retention, warp_variance);
                }
                track.predicted_box = motion->box(width_, height_);
                const auto& covariance = motion->filter.covariance();
                track.predicted_covariance = {covariance(0, 0), covariance(0, 1), covariance(1, 1)};
                track.box = track.predicted_box;
                if (skipped && flow.can_skip) {
                    // Only reciprocal target LK can correct a skip; background LK
                    // is a control input, not independent measurement evidence.
                    const auto& p = motion->flow_position;
                    motion->filter.update(p.x, p.y, observation_variance(track.id, 16.0));
                    track.box = motion->box(width_, height_);
                }
            } else {
                auto& legacy = std::get<Kalman8>(track.filter);
                predict_kalman(legacy, frame_gap, flow);
                track.previous_center = flow.warp(track.previous_center);
                track.predicted_box = box_from_state(legacy.state, width_, height_);
                const auto& covariance = legacy.covariance;
                track.predicted_covariance = {entry(covariance, 0, 0), entry(covariance, 0, 1), entry(covariance, 1, 1)};
                track.box = track.predicted_box;
            }
            track.observed = false;
            track.low_conf = false;
        }
        if (skipped) {
            ++consecutive_skips_;
        } else {
            consecutive_skips_ = 0;
            associate_frame(detections, frame, timestamp_s, trace, bgr);
        }

        Track* primary = nullptr;
        for (Track& track : tracks_) {
            if (track.confirmed && track.id == primary_id_) {
                primary = &track;
                break;
            }
        }
        if (primary == nullptr) {
            for (Track& track : tracks_) {
                if (!track.confirmed) {
                    continue;
                }
                if (primary == nullptr ||
                    track.smooth_area_px > primary->smooth_area_px ||
                    (track.smooth_area_px == primary->smooth_area_px &&
                     track.id < primary->id)) {
                    primary = &track;
                }
            }
        }
        const int primary_id = primary != nullptr ? primary->id : 0;
        if (primary_id != 0 && last_nonempty_primary_id_ != 0 &&
            primary_id != last_nonempty_primary_id_) {
            ++id_switches_;
        }
        if (primary_id != 0) {
            last_nonempty_primary_id_ = primary_id;
        }
        primary_id_ = primary_id;

        const std::uint64_t association_done_ns = steady_now_ns();
        if (trace) {
            trace("ByteTrack_Assoc", association_start_ns, association_done_ns);
        }

        frame.features_reused = flow.reused;
        frame.confirmed_tracks = confirmed_tracks_;
        frame.id_switches = id_switches_;
        frame.filtered_noise = filtered_noise_;
        frame.blur_score = static_cast<float>(blur_score);
        frame.glare_ratio = static_cast<float>(glare_ratio);
        frame.fov_rect = fov_rect_;
        frame.fov_area = fov_area_;
        frame.fov_diag = fov_diagonal_;
        frame.cam_dx = flow.dx;
        frame.cam_dy = flow.dy;
        frame.coherent_flow = flow.coherent;
        frame.cam_scale = flow.scale;
        frame.odom_lcc_gain = lcc_gain_;
        frame.odom_lcc_ns = lcc_ns_;
        reset_lcc_ = false;
        frame.cam_dtheta = flow.angle;
        frame.reid_recoveries = reid_recoveries_;
        frame.gallery_recoveries = gallery_recoveries_;
        const auto depth_start = steady_now_ns();
        const auto estimate = depth_.update(gray, bgr, fov_rect_, flow.scale, frame_gap, options_.fps);
        frame.relative_depth = estimate.relative_depth;
        frame.axial_motion_score = estimate.axial_motion_score;
        frame.depth_ms = static_cast<double>(steady_now_ns() - depth_start) / 1e6;
        monitor_sweep(flow, frame);
        update_mucosal_radar(flow, frame);
        cached_points_.clear();
        if (options_.reuse_features && flow.stable) {
            cached_points_.reserve(flow.vectors.size());
            for (const auto& v : flow.vectors) {
                cached_points_.emplace_back((v.x + v.dx) * options_.flow_scale,
                                            (v.y + v.dy) * options_.flow_scale);
            }
        }
        frame.flow_vectors = std::move(flow.vectors);
        for (const Track& track : tracks_) {
            if (!track.confirmed) {
                ++frame.tentative_tracks;
                continue;
            }
            frame.tracks.push_back(build_info(track, frame_index));
            if (!track.observed) {
                ++frame.coasting_tracks;
            }
        }
        frame.active_tracks = static_cast<int>(frame.tracks.size());
        frame.primary_track_id = primary_id;
        if (primary != nullptr) {
            // Export the same prior as predicted_box, before CNN or target-LK correction.
            frame.primary_prediction_covariance = primary->predicted_covariance.ellipse();
            frame.primary_track_measured = primary->observed;
            frame.primary_missed = primary->missed;
            frame.primary_low_conf = primary->low_conf;
            frame.norm_area_pct = normalized_area_pct(primary->smooth_area_px);
            frame.eq_diameter_pct = equivalent_diameter_pct(primary->smooth_area_px);
            frame.aspect_ratio = primary->smooth_aspect;
            frame.velocity_px_s = primary->velocity_px_s;
        }

        frame.gray_plane_reused = borrowed_half_;
        if (borrowed_half_) {
            // Retain this plane for LK and return the old allocation to its producer.
            if (gray_half->u) std::swap(previous_gray_, *gray_half);
            else {
                // A frame slot is recyclable immediately after publication.
                gray_half->copyTo(history_);
                previous_gray_ = history_;
            }
            current_gray_.release();
            borrowed_half_ = false;
        } else {
            std::swap(previous_gray_, current_gray_);
        }
        last_frame_index_ = frame_index;
        has_frame_ = true;
        return frame;
    }

    int width_ = 0;
    int height_ = 0;
    TrackerOptions options_;
    RelativeDepthEstimator depth_;
    ExecutionProfiler* profiler_ = nullptr;
    cv::Rect2f fov_rect_;
    bool lumen_active_ = false;
    cv::Point2f lumen_{};
    float fov_area_ = 0.0f;
    float fov_diagonal_ = 0.0f;
    bool fov_ready_ = false;
    std::unique_ptr<FrameArenaAllocator> flow_storage_;
    FrameArenaAllocator median_scratch_{2 * 80 * sizeof(float) + 64};
    cv::Mat calibrated_gray_;
    float lcc_gain_ = 1;
    std::uint64_t lcc_ns_ = 0;
    bool reset_lcc_ = false;
    cv::Mat previous_gray_, current_gray_, mask_, history_;
    std::vector<cv::Rect> exclusions_;
    std::vector<cv::Point2f> cached_points_, points_, next_points_, back_points_;
    std::vector<uchar> status_;
    std::vector<float> errors_;
    FlowResult flow_;
    bool prepared_ = false, borrowed_half_ = false;
    const cv::Mat* prepared_half_ = nullptr;
    int prepared_index_ = 0;
    cv::Size prepared_size_;
    std::uint64_t flow_start_ns_ = 0, flow_done_ns_ = 0;
    int consecutive_skips_ = 0;
    bool has_frame_ = false;
    int last_frame_index_ = 0;
    float sweep_ema_ = 0.0f;
    float blur_ema_ = 0.0f;
    std::array<float, 36> angular_evidence_{};
    int rapid_streak_ = 0, raw_rapid_streak_ = 0;
    int reid_recoveries_ = 0;
    int gallery_recoveries_ = 0;
    std::vector<LostTrack> gallery_;
    cv::Mat sampled_, sparse_, hsv_;
    int next_id_ = 1;
    int confirmed_tracks_ = 0;
    int id_switches_ = 0;
    int filtered_noise_ = 0;
    int boundary_id_ = 0;
    float boundary_score_ = -1;
    int primary_id_ = 0;
    int last_nonempty_primary_id_ = 0;
    std::vector<Track> tracks_;
};

OpticalFlowTracker::OpticalFlowTracker(int width, int height,
                                       const TrackerOptions& options)
    : impl_(std::make_unique<Impl>(width, height, options)) {}

OpticalFlowTracker::~OpticalFlowTracker() = default;
OpticalFlowTracker::OpticalFlowTracker(OpticalFlowTracker&&) noexcept = default;
OpticalFlowTracker& OpticalFlowTracker::operator=(OpticalFlowTracker&&) noexcept = default;

std::uint64_t OpticalFlowTracker::scratch_allocations() const noexcept {
    return impl_->flow_storage_->allocations() + impl_->median_scratch_.allocations();
}

void OpticalFlowTracker::reset_photometry() noexcept {
    impl_->reset_lcc_ = true;
}

void OpticalFlowTracker::set_lumen_center(bool enabled, float x, float y) noexcept {
    impl_->lumen_active_ = enabled && x >= 0 && x <= 1 && y >= 0 && y <= 1;
    impl_->lumen_ = {x, y};
}

void OpticalFlowTracker::set_flow_limit(int points) {
    const int limit = std::clamp(points, 0, 80);
    if (limit != impl_->options_.max_flow_points) {
        impl_->options_.max_flow_points = limit;
        impl_->prepared_ = false;
    }
}

void OpticalFlowTracker::set_boundary_uncertainty(int track_id, float score) noexcept {
    impl_->boundary_id_ = track_id;
    impl_->boundary_score_ = score;
}

void OpticalFlowTracker::set_profiler(ExecutionProfiler* profiler) noexcept {
    impl_->profiler_ = profiler;
}

bool OpticalFlowTracker::prepare_flow(const cv::Mat& gray, int frame_index, cv::Mat* gray_half) {
    impl_->ensure_flow(gray, frame_index, true, gray_half);
    return impl_->flow_.can_skip;
}

ExtrapolationRejection OpticalFlowTracker::extrapolation_rejection() const noexcept {
    return impl_->flow_.rejection;
}

TrackerFrame OpticalFlowTracker::update(
    const std::vector<TrackDetection>& detections, int frame_index,
    const cv::Mat& gray, double blur_score, double glare_ratio,
    double timestamp_s, const TrackerTraceCallback& trace, const cv::Mat& bgr, bool skipped,
    cv::Mat* gray_half) {
    return impl_->update(detections, frame_index, gray, blur_score,
                         glare_ratio, timestamp_s, trace, bgr, skipped, gray_half);
}

}  // namespace rt

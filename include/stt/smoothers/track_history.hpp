#ifndef STT_SMOOTHERS_TRACK_HISTORY_HPP
#define STT_SMOOTHERS_TRACK_HISTORY_HPP

// TrackHistory — time-ordered sequence of TrackPoints for post-processing smoothers.
//
// Stored when enableSmoothing=true. Each point contains filtered and predicted
// states/covariances plus transition information (spec:L460-470).
// Deep copies for thread safety (spec:L23). Copyable and movable (spec:L24).
//
// References:
//   Rauch, Tung & Striebel (1965) (spec:L1098)

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

#include <vector>

namespace stt {

struct TrackPoint {
    double timestamp = 0.0;

    // Filtered (post-update) state and covariance
    arma::vec x_filtered;
    arma::mat P_filtered;

    // Predicted (post-predict, pre-update) state and covariance
    arma::vec x_predicted;
    arma::mat P_predicted;

    // Transition information — one of these is populated:
    arma::mat F;         // Transition Jacobian (KF/EKF/IEKF/SqrtKF/SqrtEKF/SchmidtKF/IKF)
    arma::mat P_cross;   // Sigma/cubature-point cross-covariance (UKF/CKF/SqrtUKF)
    bool hasJacobian = false;
    bool hasCrossCovariance = false;
};

struct TrackHistory {
    std::vector<TrackPoint> points;

    bool empty() const { return points.empty(); }
    size_t size() const { return points.size(); }

    const TrackPoint& operator[](size_t i) const { return points[i]; }
    TrackPoint& operator[](size_t i) { return points[i]; }

    void push_back(const TrackPoint& pt) { points.push_back(pt); }
    void clear() { points.clear(); }
};

}  // namespace stt

#endif  // STT_SMOOTHERS_TRACK_HISTORY_HPP

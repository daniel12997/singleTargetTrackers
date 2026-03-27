#ifndef STT_SMOOTHERS_KALMAN_SMOOTHER_HPP
#define STT_SMOOTHERS_KALMAN_SMOOTHER_HPP

// KalmanSmoother — Rauch-Tung-Striebel (RTS) fixed-interval smoother for linear models.
//
// Compatible with KF, SqrtKF, IKF.
// Runs a backward pass using stored Jacobians to refine forward-pass estimates
// using future information (spec:L482-490).
//
// References:
//   Rauch, Tung & Striebel (1965) "Maximum Likelihood Estimates of Linear Dynamic Systems." AIAA Journal, 3(8), 1445-1450. (spec:L1098)
//   Bar-Shalom, Li & Kirubarajan (2001) "Estimation with Applications" (spec:L1054)

#include <stt/smoothers/track_history.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

class KalmanSmoother {
public:
    // smooth() returns a new TrackHistory with smoothed states/covariances
    // Input: forward-pass history with stored Jacobians
    // Output: smoothed history where x_filtered and P_filtered contain x_{k|K} and P_{k|K}
    TrackHistory smooth(const TrackHistory& history) const {
        if (history.empty()) {
            return TrackHistory();
        }

        TrackHistory smoothed;
        smoothed.points = history.points;

        // Backward pass: start from second-to-last point
        for (size_t k = history.size() - 1; k-- > 0; ) {
            const TrackPoint& pt_k = history[k];
            const TrackPoint& pt_k1 = history[k + 1];
            TrackPoint& smoothed_k = smoothed.points[k];
            TrackPoint& smoothed_k1 = smoothed.points[k + 1];

            // Guard: skip smoothing if no Jacobian available (e.g., from IMM predict path)
            if (!pt_k.hasJacobian) {
                // No Jacobian available — cannot smooth this step, keep filtered values
                smoothed.points[k] = history[k];
                continue;
            }

            // RTS backward equations (spec:L486-489):
            // G_k = P_{k|k} * F_k^T * P_{k+1|k}^{-1}
            // x_{k|K} = x_{k|k} + G_k * (x_{k+1|K} - x_{k+1|k})
            // P_{k|K} = P_{k|k} + G_k * (P_{k+1|K} - P_{k+1|k}) * G_k^T

            arma::mat F_k = pt_k.F;
            arma::mat P_kk = pt_k.P_filtered;
            arma::mat P_k1_pred = pt_k1.P_predicted;

            // Compute G_k = P_{k|k} * F_k^T * inv(P_{k+1|k})
            // Use solve for numerical stability: A * B^{-1} = solve(B', A')'
            arma::mat G_k = arma::solve(P_k1_pred, F_k * P_kk).t();

            // Compute backward innovations
            arma::vec innovation = smoothed_k1.x_filtered - pt_k1.x_predicted;
            arma::mat cov_diff = smoothed_k1.P_filtered - pt_k1.P_predicted;

            // Update smoothed state and covariance
            smoothed_k.x_filtered = pt_k.x_filtered + G_k * innovation;
            smoothed_k.P_filtered = P_kk + G_k * cov_diff * G_k.t();

            // Enforce symmetry on covariance
            smoothed_k.P_filtered = (smoothed_k.P_filtered + smoothed_k.P_filtered.t()) * 0.5;
        }

        return smoothed;
    }
};

}  // namespace stt

#endif  // STT_SMOOTHERS_KALMAN_SMOOTHER_HPP

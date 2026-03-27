#ifndef STT_SMOOTHERS_UNSCENTED_KALMAN_SMOOTHER_HPP
#define STT_SMOOTHERS_UNSCENTED_KALMAN_SMOOTHER_HPP

// UnscentedKalmanSmoother — RTS smoother using unscented transform.
//
// Compatible with UKF, CKF, SqrtUKF.
// Uses stored sigma-point cross-covariances from the forward pass instead of explicit Jacobians.
// Angular state wrapping as in ExtendedKalmanSmoother (spec:L496-498).
//
// References:
//   Rauch, Tung & Striebel (1965) "The Smoothing of Noisy Data" (spec:L1098)
//   Sarkka (2008) "Unscented Kalman Filtering for Multiple Target Tracking"

#include <stt/smoothers/track_history.hpp>
#include <stt/utils/angle_wrap.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

#include <cmath>

namespace stt {

class UnscentedKalmanSmoother {
public:
    // smooth() returns a new TrackHistory with smoothed states/covariances
    // Input: forward-pass history with stored cross-covariances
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

            // RTS backward equations using cross-covariance:
            // G_k = P_{k,k+1} * inv(P_{k+1|k})
            // where P_{k,k+1} is the cross-covariance (stored)
            // x_{k|K} = x_{k|k} + G_k * (x_{k+1|K} - x_{k+1|k})
            // P_{k|K} = P_{k|k} + G_k * (P_{k+1|K} - P_{k+1|k}) * G_k^T

            arma::mat P_cross = pt_k.P_cross;  // Cross-covariance between k and k+1
            arma::mat P_kk = pt_k.P_filtered;
            arma::mat P_k1_pred = pt_k1.P_predicted;

            // Compute G_k from cross-covariance using solve for numerical stability
            // Use solve for numerical stability: A * B^{-1} = solve(B', A')'
            arma::mat G_k = arma::solve(P_k1_pred.t(), P_cross.t()).t();

            // Compute backward innovation with angle wrapping
            arma::vec innovation = smoothed_k1.x_filtered - pt_k1.x_predicted;
            applyAngleWrappingToInnovation(innovation, pt_k1.x_predicted, smoothed_k1.x_filtered);

            arma::mat cov_diff = smoothed_k1.P_filtered - pt_k1.P_predicted;

            // Update smoothed state and covariance
            smoothed_k.x_filtered = pt_k.x_filtered + G_k * innovation;
            smoothed_k.P_filtered = P_kk + G_k * cov_diff * G_k.t();

            // Wrap angle components in smoothed state
            applyAngleWrappingToState(smoothed_k.x_filtered);

            // Enforce symmetry
            smoothed_k.P_filtered = (smoothed_k.P_filtered + smoothed_k.P_filtered.t()) * 0.5;
        }

        return smoothed;
    }

private:
    void applyAngleWrappingToInnovation(arma::vec& innov, const arma::vec& x_pred, const arma::vec& x_smooth) const {
        if (innov.n_elem == 7) {
            // CTRV: wrap heading (index 4)
            innov(4) = AngleWrap<double>(x_smooth(4)) - AngleWrap<double>(x_pred(4));
        } else if (innov.n_elem >= 3) {
            // AngleSpaceState: wrap azimuth (index 0)
            innov(0) = AngleWrap<double>(x_smooth(0)) - AngleWrap<double>(x_pred(0));
        }
    }

    void applyAngleWrappingToState(arma::vec& x_smooth) const {
        if (x_smooth.n_elem == 7) {
            // CTRV: wrap heading (index 4)
            x_smooth(4) = AngleWrap<double>(x_smooth(4));
        } else if (x_smooth.n_elem >= 3) {
            // AngleSpaceState: wrap azimuth (index 0)
            x_smooth(0) = AngleWrap<double>(x_smooth(0));
            // Elevation (index 1, if present) clamped
            if (x_smooth.n_elem > 1) {
                constexpr double PI_HALF = 3.141592653589793 / 2.0;
                x_smooth(1) = std::max(-PI_HALF, std::min(PI_HALF, x_smooth(1)));
            }
        }
    }
};

}  // namespace stt

#endif  // STT_SMOOTHERS_UNSCENTED_KALMAN_SMOOTHER_HPP

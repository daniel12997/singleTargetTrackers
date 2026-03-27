#ifndef STT_SMOOTHERS_EXTENDED_KALMAN_SMOOTHER_HPP
#define STT_SMOOTHERS_EXTENDED_KALMAN_SMOOTHER_HPP

// ExtendedKalmanSmoother — RTS smoother using Jacobian-based linearization.
//
// Compatible with EKF, IEKF, SqrtEKF, SchmidtKF.
// Uses stored F(x_k, dt) Jacobians from the forward pass.
// For CTRV heading and AngleSpaceState azimuth, backward innovation is wrapped.
// Elevation is unwrapped (spec:L494).
//
// References:
//   Rauch, Tung & Striebel (1965) "Maximum Likelihood Estimates of Linear Dynamic Systems." AIAA Journal, 3(8), 1445-1450. (spec:L1098)
//   Bar-Shalom, Li & Kirubarajan (2001) "Estimation with Applications" (spec:L1054)

#include <stt/smoothers/track_history.hpp>
#include <stt/utils/angle_wrap.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

#include <cmath>

namespace stt {

class ExtendedKalmanSmoother {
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

            // RTS backward equations with Jacobian:
            // G_k = P_{k|k} * F_k^T * inv(P_{k+1|k})
            // x_{k|K} = x_{k|k} + G_k * (x_{k+1|K} - x_{k+1|k})
            // P_{k|K} = P_{k|k} + G_k * (P_{k+1|K} - P_{k+1|k}) * G_k^T

            arma::mat F_k = pt_k.F;
            arma::mat P_kk = pt_k.P_filtered;
            arma::mat P_k1_pred = pt_k1.P_predicted;

            // Compute G_k using solve for numerical stability
            // Use solve for numerical stability: A * B^{-1} = solve(B', A')'
            arma::mat G_k = arma::solve(P_k1_pred, F_k * P_kk).t();

            // Compute backward innovation with angle wrapping support
            arma::vec innovation = smoothed_k1.x_filtered - pt_k1.x_predicted;
            
            // Detect if this might be a CTRV or AngleSpaceState model by state dimension
            // CTRV: 7-state (heading at index 4)
            // AngleSpaceState: 3+ states with angles
            // For now, apply wrapping conservatively to state component indices that appear to be angles
            // This is a heuristic; ideally the model would provide angle indices
            applyAngleWrappingToInnovation(innovation, pt_k1.x_predicted, smoothed_k1.x_filtered);

            arma::mat cov_diff = smoothed_k1.P_filtered - pt_k1.P_predicted;

            // Update smoothed state and covariance
            smoothed_k.x_filtered = pt_k.x_filtered + G_k * innovation;
            smoothed_k.P_filtered = P_kk + G_k * cov_diff * G_k.t();

            // Wrap heading/azimuth in smoothed state (CTRV or AngleSpaceState)
            applyAngleWrappingToState(smoothed_k.x_filtered);

            // Enforce symmetry
            smoothed_k.P_filtered = (smoothed_k.P_filtered + smoothed_k.P_filtered.t()) * 0.5;
        }

        return smoothed;
    }

private:
    // Apply angle wrapping to backward innovations
    // For CTRV (7D): heading at index 4
    // For AngleSpaceState (3+ D): azimuth at index 0, elevation at index 1 (if present, unwrapped)
    void applyAngleWrappingToInnovation(arma::vec& innov, const arma::vec& x_pred, const arma::vec& x_smooth) const {
        if (innov.n_elem == 7) {
            // CTRV: wrap heading (index 4)
            innov(4) = AngleWrap<double>(x_smooth(4)) - AngleWrap<double>(x_pred(4));
        } else if (innov.n_elem >= 3) {
            // Potential AngleSpaceState: wrap azimuth (index 0)
            innov(0) = AngleWrap<double>(x_smooth(0)) - AngleWrap<double>(x_pred(0));
            // Elevation (index 1, if present) is NOT wrapped
        }
    }

    // Apply angle wrapping to smoothed state
    void applyAngleWrappingToState(arma::vec& x_smooth) const {
        if (x_smooth.n_elem == 7) {
            // CTRV: wrap heading (index 4) to [-pi, pi]
            x_smooth(4) = AngleWrap<double>(x_smooth(4));
        } else if (x_smooth.n_elem >= 3) {
            // AngleSpaceState: wrap azimuth (index 0)
            x_smooth(0) = AngleWrap<double>(x_smooth(0));
            // Elevation (index 1, if present) clamp to (-pi/2, pi/2)
            if (x_smooth.n_elem > 1) {
                constexpr double PI_HALF = 3.141592653589793 / 2.0;
                x_smooth(1) = std::max(-PI_HALF, std::min(PI_HALF, x_smooth(1)));
            }
        }
    }
};

}  // namespace stt

#endif  // STT_SMOOTHERS_EXTENDED_KALMAN_SMOOTHER_HPP

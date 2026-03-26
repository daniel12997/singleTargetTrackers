#ifndef STT_FILTERS_KALMAN_FILTER_HPP
#define STT_FILTERS_KALMAN_FILTER_HPP

// KalmanFilter — classical linear Kalman filter (spec:L420-519).
//
// Implements standard KF equations: F*x, F*P*F' + Q (predict),
// and Joseph form covariance update for numerical stability.
//
// References:
//   Kalman (1960) "A New Approach to Linear Filtering and Prediction Problems" (spec:L1052)
//   Bar-Shalom, Li & Kirubarajan (2001) "Estimation with Applications" (spec:L1054)

#include <stt/filters/filter_base.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/platform/none_platform.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

// KFParams inherits from MotionModel to allow direct q assignment
template <typename MotionModel>
struct KFParams : public MotionModel {
    double refLat = 0.0;
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class KalmanFilter
    : public FilterBase<KalmanFilter<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    // KF requires linear motion models (spec:L55)
    static_assert(state_traits<MotionModel>::kIsCartesianVelocity,
        "KalmanFilter requires linear motion models (CV/CA/Singer/OU). "
        "Use EKF/UKF for nonlinear models (spec:L55)");
    // KF + IMM is not supported (spec:L55)
    static_assert(!is_imm<MotionModel>::value,
        "KalmanFilter + IMM is not supported (spec:L55)");
    static_assert(!is_considered_state<PlatformPolicy>::value,
        "ConsideredState is only valid with SchmidtKF (spec:L329)");

private:
    using Base =
        FilterBase<KalmanFilter<MotionModel, MeasurementModel, PlatformPolicy>,
                   MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

    bool enableSmoothing_ = false;  // Whether to store track history for smoothing

public:
    // Constructor from KFParams
    explicit KalmanFilter(const KFParams<MotionModel>& params)
        : Base(static_cast<const MotionModel&>(params), MeasurementModel()),
          enableSmoothing_(params.enableSmoothing) {}

private:
    // Predict step: x = F*x, P = F*P*F' + Q
    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        // Compute state transition matrix
        arma::mat F = this->motionModel_.F(this->x_, dt);

        // Store pre-predict state/covariance (filtered)
        arma::vec x_filtered_prev = this->x_;
        arma::mat P_filtered_prev = this->P_;

        // Predict state: x = F*x
        this->x_ = F * this->x_;

        // Compute process noise covariance
        arma::mat Q = this->motionModel_.Q(dt);

        // Predict covariance: P = F*P*F' + Q
        this->P_ = F * this->P_ * F.t() + Q;

        // Enforce symmetry
        this->enforceSymmetry(this->P_);

        // Store track point for smoothing (spec:L462-470)
        // Point contains: filtered (pre-predict), predicted (post-predict), and transition F
        if (enableSmoothing_) {
            TrackPoint pt;
            pt.timestamp = 0.0;  // Placeholder; typically set by caller or filter-specific logic
            pt.x_filtered = x_filtered_prev;
            pt.P_filtered = P_filtered_prev;
            pt.x_predicted = this->x_;
            pt.P_predicted = this->P_;
            pt.F = F;
            pt.hasJacobian = true;
            this->history_.push_back(pt);
        }
    }

    // Update step: innovation, Kalman gain, state, Joseph form covariance
    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        // Measurement function and matrix
        arma::vec z_pred = this->measModel_.template h<MotionModel>(this->x_, platform);
        arma::mat H = this->measModel_.template H<MotionModel>(this->x_, platform);

        // Innovation with angle wrapping
        this->innovation_ = z - z_pred;
        auto isAngle = this->measModel_.isAngularComponent();
        for (size_t i = 0; i < isAngle.size(); ++i) {
            if (isAngle[i]) {
                this->innovation_(static_cast<arma::uword>(i)) =
                    AngleWrap<double>(z(static_cast<arma::uword>(i))) -
                    AngleWrap<double>(z_pred(static_cast<arma::uword>(i)));
            }
        }

        // Innovation covariance: S = H*P*H' + R
        this->S_ = H * this->P_ * H.t() + R;

        // Kalman gain: K = P*H' * inv(S)
        // Using arma::solve for numerical stability
        arma::mat K = arma::solve(this->S_, H * this->P_).t();

        // Update state: x = x + K*innovation
        this->x_ = this->x_ + K * this->innovation_;

        // Joseph form covariance update for numerical stability:
        // P = (I - K*H)*P*(I - K*H)' + K*R*K'
        arma::uword n = this->x_.n_rows;
        arma::mat I_KH = arma::eye(n, n) - K * H;
        arma::mat P_joseph = I_KH * this->P_ * I_KH.t() + K * R * K.t();

        this->P_ = P_joseph;
        this->enforceSymmetry(this->P_);

        // Update the last stored track point with filtered estimate (spec:L462-470)
        if (enableSmoothing_ && !this->history_.empty()) {
            this->history_.points.back().x_filtered = this->x_;
            this->history_.points.back().P_filtered = this->P_;
        }
    }
};

}  // namespace stt

#endif  // STT_FILTERS_KALMAN_FILTER_HPP

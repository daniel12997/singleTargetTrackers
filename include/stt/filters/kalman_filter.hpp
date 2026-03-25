#ifndef STT_FILTERS_KALMAN_FILTER_HPP
#define STT_FILTERS_KALMAN_FILTER_HPP

// KalmanFilter — classical linear Kalman filter (spec:L420-519).
//
// Implements standard KF equations: F*x, F*P*F' + Q (predict),
// and Joseph form covariance update for numerical stability.
//
// References:
//   Bar-Shalom, Li & Kirubarajan (2001) (spec:L1054)

#include <stt/filters/filter_base.hpp>
#include <stt/platform/none_platform.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

// KFParams inherits from MotionModel to allow direct q assignment
template <typename MotionModel>
struct KFParams : public MotionModel {
    // Inherits q from MotionModel
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class KalmanFilter
    : public FilterBase<KalmanFilter<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
private:
    using Base =
        FilterBase<KalmanFilter<MotionModel, MeasurementModel, PlatformPolicy>,
                   MotionModel, MeasurementModel, PlatformPolicy>;

public:
    // Constructor from KFParams
    explicit KalmanFilter(const KFParams<MotionModel>& params)
        : Base(static_cast<const MotionModel&>(params), MeasurementModel()) {}

    // Constructor with motion and measurement models
    KalmanFilter(const MotionModel& motion_model, const MeasurementModel& meas_model)
        : Base(motion_model, meas_model) {
        // Initialize state and covariance if not set
        if (this->x_.is_empty()) {
            this->x_ = arma::zeros(6);
            this->P_ = arma::eye(6, 6);
        }
    }

    // Predict step: x = F*x, P = F*P*F' + Q
    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        // Compute state transition matrix
        arma::mat F = this->motionModel_.F(this->x_, dt);

        // Predict state: x = F*x
        this->x_ = F * this->x_;

        // Compute process noise covariance
        arma::mat Q = this->motionModel_.Q(dt);

        // Predict covariance: P = F*P*F' + Q
        this->P_ = F * this->P_ * F.t() + Q;

        // Enforce symmetry
        this->enforceSymmetry(this->P_);
    }

    // Update step: innovation, Kalman gain, state, Joseph form covariance
    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        // Measurement function and matrix
        arma::vec z_pred = this->measModel_.template h<MotionModel>(this->x_, platform);
        arma::mat H = this->measModel_.template H<MotionModel>(this->x_, platform);

        // Compute innovation
        this->innovation_ = z - z_pred;

        // Wrap angular components in innovation
        auto isAngular = this->measModel_.isAngularComponent();
        for (size_t i = 0; i < this->innovation_.n_rows && i < isAngular.size(); ++i) {
            if (isAngular[i]) {
                this->innovation_(i) = AngleWrap<double>(this->innovation_(i)) - AngleWrap<double>(0.0);
            }
        }

        // Innovation covariance: S = H*P*H' + R
        this->S_ = H * this->P_ * H.t() + R;
        this->enforceSymmetry(this->S_);

        // Kalman gain: K = P*H' * inv(S)
        arma::mat PH = this->P_ * H.t();
        arma::mat S_inv = arma::inv_sympd(this->S_);
        arma::mat K = PH * S_inv;

        // Update state: x = x + K*innovation
        this->x_ = this->x_ + K * this->innovation_;

        // Joseph form covariance update for numerical stability:
        // P = (I - K*H)*P*(I - K*H)' + K*R*K'
        arma::uword n = this->x_.n_rows;
        arma::mat I_KH = arma::eye(n, n) - K * H;
        arma::mat P_joseph = I_KH * this->P_ * I_KH.t() + K * R * K.t();

        this->P_ = P_joseph;
        this->enforceSymmetry(this->P_);
    }
};

}  // namespace stt

#endif  // STT_FILTERS_KALMAN_FILTER_HPP

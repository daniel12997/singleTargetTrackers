#ifndef STT_FILTERS_INFORMATION_KALMAN_FILTER_HPP
#define STT_FILTERS_INFORMATION_KALMAN_FILTER_HPP

// Information Kalman Filter (IKF) — operates in inverse-covariance domain.
//
// Maintains Y = P^{-1} (information matrix) and y = Y*x (information vector).
// Predict: converts to covariance form, propagates state and covariance, converts back.
// Update: additive in information domain — Y += H^T*R^{-1}*H, y += H^T*R^{-1}*z (spec:L279-280).
// Multiple update() calls between predicts accumulate information additively.
// Efficient for multi-sensor fusion (spec:L275-291).
//
// Requires linear measurement models (spec:L291). For nonlinear measurements,
// use EKF or UKF instead.
//
// References:
//   Bar-Shalom, Li & Kirubarajan (2001) "Estimation with Applications" (spec:L1054)
//   Anderson, B. D. O. and Moore, J. B. (1979). Optimal Filtering. Prentice-Hall. ISBN 978-0-13-638122-8. (information filter formulation, Ch. 7)

#include <stt/filters/filter_base.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/platform/none_platform.hpp>
#include <stt/utils/angle_wrap.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

// IKFParams inherits from MotionModel to allow direct q assignment
template <typename MotionModel>
struct IKFParams : public MotionModel {
    double refLat = 0.0;
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class IKF : public FilterBase<IKF<MotionModel, MeasurementModel, PlatformPolicy>,
                               MotionModel, MeasurementModel, PlatformPolicy> {
    static_assert(!is_considered_state<PlatformPolicy>::value,
        "ConsideredState is only valid with SchmidtKF (spec:L329)");

private:
    using Base = FilterBase<IKF<MotionModel, MeasurementModel, PlatformPolicy>,
                            MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

    // Information matrix Y = P^{-1}
    arma::mat Y_;

    // Information vector y = Y*x
    arma::vec y_;

    // Track whether we have valid information form (after first setState)
    bool Y_valid_ = false;

    // Whether to store track history for smoothing
    bool enableSmoothing_ = false;

public:
    // Constructor from IKFParams
    explicit IKF(const IKFParams<MotionModel>& params)
        : Base(static_cast<const MotionModel&>(params), MeasurementModel()),
          Y_(arma::zeros(Base::kStateDim, Base::kStateDim)),
          y_(arma::zeros(Base::kStateDim)),
          enableSmoothing_(params.enableSmoothing) {}

    // Override setState to initialize information form
    void setState(const arma::vec& x, const arma::mat& P) {
        // Call base setState to store x and P
        Base::setState(x, P);

        // Initialize information form: Y = inv(P), y = Y*x
        Y_ = arma::inv_sympd(P);
        y_ = Y_ * x;
        Y_valid_ = true;
    }

    // Get information matrix (spec:L291)
    const arma::mat& getInformationMatrix() const { return Y_; }

    // Get information vector (spec:L291)
    const arma::vec& getInformationVector() const { return y_; }

private:
    // Predict step: convert to covariance form, propagate, convert back (spec:L284-290)
    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        if (!Y_valid_) {
            // Cannot predict with invalid information form
            return;
        }

        // Store pre-predict state for smoothing
        arma::vec x_filtered_prev = this->x_;
        arma::mat P_filtered_prev = this->P_;

        // Convert from information form to covariance form
        // P = inv(Y), x = inv(Y) * y = P * y
        this->P_ = arma::inv_sympd(Y_);
        this->x_ = this->P_ * y_;

        // Standard linear predict: x = F*x, P = F*P*F' + Q
        arma::mat F = this->motionModel_.F(this->x_, dt);
        arma::mat Q = this->motionModel_.Q(dt);

        this->x_ = F * this->x_;
        this->P_ = F * this->P_ * F.t() + Q;
        this->enforceSymmetry(this->P_);

        // Convert back to information form
        Y_ = arma::inv_sympd(this->P_);
        y_ = Y_ * this->x_;
        Y_valid_ = true;

        // Store track point for smoothing
        if (enableSmoothing_) {
            TrackPoint pt;
            pt.timestamp = 0.0;
            pt.x_filtered = x_filtered_prev;
            pt.P_filtered = P_filtered_prev;
            pt.x_predicted = this->x_;
            pt.P_predicted = this->P_;
            pt.F = F;
            pt.hasJacobian = true;
            this->history_.push_back(pt);
        }
    }

    // Update step: additive in information domain (spec:L279-280)
    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        if (!Y_valid_) {
            // Cannot update with invalid information form
            return;
        }

        // Measurement matrix and predicted measurement
        arma::mat H = this->measModel_.template H<MotionModel>(this->x_, platform);
        arma::vec z_pred = this->measModel_.template h<MotionModel>(this->x_, platform);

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

        // Compute innovation covariance for storage (spec:L69)
        // S = H*P*H' + R
        // Since P = inv(Y), we need to compute it from Y
        arma::mat P_current = arma::inv_sympd(Y_);
        this->S_ = H * P_current * H.t() + R;

        // Additive information update (spec:L279-280):
        // Y += H^T * R^{-1} * H
        // y += H^T * R^{-1} * z
        arma::mat R_inv = arma::inv_sympd(R);
        Y_ = Y_ + H.t() * R_inv * H;
        y_ = y_ + H.t() * R_inv * z;

        // Recover state from information form
        this->P_ = arma::inv_sympd(Y_);
        this->x_ = this->P_ * y_;

        this->enforceSymmetry(this->P_);
        Y_valid_ = true;

        // Update last stored track point with filtered estimate
        if (enableSmoothing_ && !this->history_.empty()) {
            this->history_.points.back().x_filtered = this->x_;
            this->history_.points.back().P_filtered = this->P_;
        }
    }
};

}  // namespace stt

#endif  // STT_FILTERS_INFORMATION_KALMAN_FILTER_HPP

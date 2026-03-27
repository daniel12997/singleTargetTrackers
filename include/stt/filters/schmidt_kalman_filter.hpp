#ifndef STT_FILTERS_SCHMIDT_KALMAN_FILTER_HPP
#define STT_FILTERS_SCHMIDT_KALMAN_FILTER_HPP

// Schmidt-Kalman Filter (spec:L293-329).
//
// Partitions state into estimated parameters (tracked) and considered parameters
// (unestimated, but contribute to covariance). Considered parameters affect the
// Kalman gain and innovation covariance but are never updated. Uses EKF-style
// linearization. Only valid with ConsideredState<N> platform policy.
//
// References:
//   Schmidt, S.F. (1966) "Application of state-space methods to navigation problems"
//   Spec: L293-329

#include <stt/filters/filter_base.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>
#include <functional>

namespace stt {

// SchmidtKF params — inherits motion model params (spec:L127)
template <typename MotionModel>
struct SchmidtKFParams : public MotionModel {
    // Considered state initial value and covariance (spec:L303)
    arma::vec consideredInitialState;
    arma::mat consideredInitialCov;

    // Optional: considered state process noise (default: zero)
    arma::mat consideredProcessNoise;

    // User-provided function: H_c = consideredJacobian(x, c, platform)
    // Returns kMeasDim × N matrix (spec:L297)
    std::function<arma::mat(const arma::vec&, const arma::vec&, const arma::vec&)>
        consideredJacobian = [](const arma::vec&, const arma::vec&, const arma::vec&) {
            return arma::mat();
        };

    bool enableSmoothing = false;
};

template <typename MotionModel, typename MeasurementModel, typename PlatformPolicy>
class SchmidtKF
    : public FilterBase<SchmidtKF<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    using Base = FilterBase<SchmidtKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

    static_assert(is_considered_state<PlatformPolicy>::value,
                  "SchmidtKF requires ConsideredState<N> policy");

public:
    // State dimension and measurement dimension
    static constexpr int kStateDim = state_traits<MotionModel>::kStateDim;
    static constexpr int kMeasDim = MeasurementModel::kMeasDim;
    static constexpr int kConsideredDim = PlatformPolicy::kConsideredDim;

    explicit SchmidtKF(const SchmidtKFParams<MotionModel>& params)
        : c_(params.consideredInitialState),
          P_xc_(arma::zeros(kStateDim, kConsideredDim)),
          P_cc_(params.consideredInitialCov),
          Q_c_(params.consideredProcessNoise),
          consideredJacobian_(params.consideredJacobian),
          enableSmoothing_(params.enableSmoothing) {

        Base::motionModel_ = static_cast<const MotionModel&>(params);

        // Process noise for considered state (default: zero if not provided)
        if (Q_c_.n_rows == 0) {
            Q_c_ = arma::zeros(kConsideredDim, kConsideredDim);
        }
    }

    // Override setState to handle estimated/considered partitioning
    void setState(const arma::vec& x, const arma::mat& P) {
        // x and P are for estimated state only (spec:L183)
        Base::x_ = x;
        Base::P_ = P;
        Base::enforceSymmetry(Base::P_);

        // Initialize cross-covariance: P_xc = 0 initially (no correlation)
        P_xc_ = arma::zeros(kStateDim, kConsideredDim);

        Base::initialized_ = true;
    }

    // Get considered state (spec:L297)
    arma::vec getConsideredState() const {
        return c_;
    }

    // Get cross-covariance P_xc
    arma::mat getCrossCovariance() const {
        return P_xc_;
    }

    // Get considered state covariance P_cc
    arma::mat getConsideredCovariance() const {
        return P_cc_;
    }

private:
    // Considered state vector (never updated)
    arma::vec c_;

    // Covariance blocks (spec:L305-326)
    arma::mat P_xc_;  // estimated-to-considered cross-covariance
    arma::mat P_cc_;  // considered state covariance

    // Process noise for considered state
    arma::mat Q_c_;

    // User-provided considered Jacobian function
    std::function<arma::mat(const arma::vec&, const arma::vec&, const arma::vec&)>
        consideredJacobian_;

    // Whether to store track history for smoothing
    bool enableSmoothing_ = false;

    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        // Store pre-predict state for smoothing
        arma::vec x_filtered_prev = Base::x_;
        arma::mat P_filtered_prev = Base::P_;
        // Predict estimated state (standard EKF)
        arma::mat F = Base::motionModel_.F(Base::x_, dt);
        arma::mat Q = Base::motionModel_.Q(dt);

        // Predict mean
        Base::x_ = Base::motionModel_.f(Base::x_, dt);

        // Predict covariance blocks (spec:L307-310)
        // P_xx_pred = F * P_xx * F^T + Q
        arma::mat P_xx_pred = F * Base::P_ * F.t() + Q;

        // P_xc_pred = F * P_xc
        arma::mat P_xc_pred = F * P_xc_;

        // P_cc_pred = P_cc + Q_considered
        arma::mat P_cc_pred = P_cc_ + Q_c_;

        // Store predictions
        Base::P_ = P_xx_pred;
        P_xc_ = P_xc_pred;
        P_cc_ = P_cc_pred;

        Base::enforceSymmetry(Base::P_);
        Base::enforceSymmetry(P_cc_);

        // Store track point for smoothing
        if (enableSmoothing_) {
            TrackPoint pt;
            pt.timestamp = 0.0;
            pt.x_filtered = x_filtered_prev;
            pt.P_filtered = P_filtered_prev;
            pt.x_predicted = Base::x_;
            pt.P_predicted = Base::P_;
            pt.F = F;
            pt.hasJacobian = true;
            this->history_.push_back(pt);
        }
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        // Get measurement Jacobians (spec:L315-316)
        arma::mat H_x = Base::measModel_.template H<MotionModel>(Base::x_, platform);

        // Get platform state for consideredJacobian
        arma::vec plat_state = platform.position;
        arma::mat H_c = consideredJacobian_(Base::x_, c_, plat_state);

        // Predicted measurement
        arma::vec z_pred = Base::measModel_.template h<MotionModel>(Base::x_, platform);

        // Innovation with angle wrapping (spec:L725)
        Base::innovation_ = z - z_pred;
        auto isAngle = Base::measModel_.isAngularComponent();
        for (size_t i = 0; i < isAngle.size(); ++i) {
            if (isAngle[i]) {
                Base::innovation_(static_cast<arma::uword>(i)) =
                    AngleWrap<double>(z(static_cast<arma::uword>(i))) -
                    AngleWrap<double>(z_pred(static_cast<arma::uword>(i)));
            }
        }

        // Innovation covariance including considered-state contributions (spec:L317)
        // S = H_x*P_xx*H_x^T + H_x*P_xc*H_c^T + H_c*P_xc^T*H_x^T + H_c*P_cc*H_c^T + R
        Base::S_ = H_x * Base::P_ * H_x.t() +
                   H_x * P_xc_ * H_c.t() +
                   H_c * P_xc_.t() * H_x.t() +
                   H_c * P_cc_ * H_c.t() +
                   R;

        // Kalman gain for estimated state only (spec:L318)
        // K = (P_xx*H_x^T + P_xc*H_c^T) * S^{-1}
        // (Note: no K_c rows; considered states are never updated)
        arma::mat numerator = Base::P_ * H_x.t() + P_xc_ * H_c.t();
        arma::mat K = arma::solve(Base::S_, numerator.t()).t();

        // State update: only estimated state (spec:L319)
        Base::x_ = Base::x_ + K * Base::innovation_;

        // Covariance update (spec:L320-325)
        const arma::uword n = Base::x_.n_rows;
        arma::mat I = arma::eye(n, n);
        arma::mat I_KH = I - K * H_x;

        // P_xx_upd = (I - K*H_x) * P_xx * (I - K*H_x)^T + K*R*K^T
        //          + K*H_c*P_cc*H_c^T*K^T
        //          - (I - K*H_x)*P_xc*H_c^T*K^T
        //          - K*H_c*P_xc^T*(I - K*H_x)^T
        Base::P_ = I_KH * Base::P_ * I_KH.t() +
                   K * R * K.t() +
                   K * H_c * P_cc_ * H_c.t() * K.t() -
                   I_KH * P_xc_ * H_c.t() * K.t() -
                   K * H_c * P_xc_.t() * I_KH.t();

        // P_xc_upd = P_xc - K * (H_x * P_xc + H_c * P_cc)
        P_xc_ = P_xc_ - K * (H_x * P_xc_ + H_c * P_cc_);

        // P_cc_upd = P_cc (unchanged — considered states are never updated) (spec:L325)
        // (no update to P_cc_)

        Base::enforceSymmetry(Base::P_);
        Base::enforceSymmetry(P_cc_);

        // Update last stored track point with filtered estimate
        if (enableSmoothing_ && !this->history_.empty()) {
            this->history_.points.back().x_filtered = Base::x_;
            this->history_.points.back().P_filtered = Base::P_;
        }
    }
};

}  // namespace stt

#endif  // STT_FILTERS_SCHMIDT_KALMAN_FILTER_HPP

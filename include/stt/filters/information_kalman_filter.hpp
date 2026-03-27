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
// All workspace matrices are pre-allocated as fixed-size members — zero heap
// allocation on the predict/update hot path.
//
// References:
//   Bar-Shalom, Li & Kirubarajan (2001) "Estimation with Applications" (spec:L1054)
//   Anderson, B. D. O. and Moore, J. B. (1979). Optimal Filtering. Prentice-Hall. (Ch. 7)

#include <stt/filters/filter_base.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/platform/none_platform.hpp>
#include <stt/utils/angle_wrap.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#include <armadillo>
#pragma GCC diagnostic pop

// Suppress GCC false-positive -Wmaybe-uninitialized for arma::fixed copy
// construction in predictImpl/updateImpl local variables at -O3.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"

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

    // Information matrix Y = P^{-1} and information vector y = Y*x (fixed types)
    StateMat<Base::N> Y_;
    StateVec<Base::N> y_;

    // Pre-allocated workspace
    StateMat<Base::N> F_ws_;
    StateMat<Base::N> Q_ws_;
    ObsMat<Base::Nz, Base::N> H_ws_;
    MeasMat<Base::Nz> S_ws_;
    MeasVec<Base::Nz> z_pred_ws_;

    // Track whether we have valid information form (after first setState)
    bool Y_valid_ = false;

public:
    // Constructor from IKFParams
    explicit IKF(const IKFParams<MotionModel>& params)
        : Base(static_cast<const MotionModel&>(params), MeasurementModel()) {
        Base::enableSmoothing_ = params.enableSmoothing;
        Y_.zeros();
        y_.zeros();
    }

    // Override setState to initialize information form
    void setState(const arma::vec& x, const arma::mat& P) {
        // Call base setState to store x and P
        Base::x_ = x;
        Base::P_ = P;
        Base::enforceSymmetry(Base::P_);
        Base::initialized_ = true;

        // Initialize information form: Y = inv(P), y = Y*x
        Y_ = arma::inv_sympd(Base::P_);
        y_ = Y_ * Base::x_;
        Y_valid_ = true;
    }

    // Get information matrix (spec:L291) — returns fixed-size const ref
    const StateMat<Base::N>& getInformationMatrix() const { return Y_; }

    // Get information vector (spec:L291) — returns fixed-size const ref
    const StateVec<Base::N>& getInformationVector() const { return y_; }

private:
    // Predict step: convert to covariance form, propagate, convert back (spec:L284-290)
    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        if (!Y_valid_) return;

        StateVec<Base::N> x_pre = Base::x_;
        StateMat<Base::N> P_pre = Base::P_;

        // Convert from information form to covariance form
        Base::P_ = arma::inv_sympd(Y_);
        Base::x_ = Base::P_ * y_;

        // Standard linear predict: x = F*x, P = F*P*F' + Q
        F_ws_ = Base::motionModel_.F(Base::x_, dt);
        Q_ws_ = Base::motionModel_.Q(dt);

        Base::x_ = F_ws_ * Base::x_;
        Base::P_ = F_ws_ * Base::P_ * F_ws_.t() + Q_ws_;
        Base::enforceSymmetry(Base::P_);

        // Convert back to information form
        Y_ = arma::inv_sympd(Base::P_);
        y_ = Y_ * Base::x_;
        Y_valid_ = true;

        Base::storePredictPoint(x_pre, P_pre, F_ws_, true);
    }

    // Update step: additive in information domain (spec:L279-280)
    template <typename Platform>
    void updateImpl(const MeasVec<Base::Nz>& z, const MeasMat<Base::Nz>& R,
                    const Platform& platform) {
        if (!Y_valid_) return;

        H_ws_ = Base::measModel_.template H<MotionModel>(Base::x_, platform);
        z_pred_ws_ = Base::measModel_.template h<MotionModel>(Base::x_, platform);

        Base::innovation_ = z - z_pred_ws_;
        Base::wrapInnovation(Base::innovation_, z, z_pred_ws_);

        // Compute innovation covariance for storage: S = H*P*H' + R
        // P_current = inv(Y)
        StateMat<Base::N> P_current = arma::inv_sympd(Y_);
        S_ws_ = H_ws_ * P_current * H_ws_.t() + R;
        Base::S_ = S_ws_;

        // Additive information update (spec:L279-280):
        // Y += H^T * R^{-1} * H
        // y += H^T * R^{-1} * z
        MeasMat<Base::Nz> R_inv = arma::inv_sympd(R);
        Y_ += H_ws_.t() * R_inv * H_ws_;
        y_ += H_ws_.t() * R_inv * z;

        // Recover state from information form
        Base::P_ = arma::inv_sympd(Y_);
        Base::x_ = Base::P_ * y_;

        Base::enforceSymmetry(Base::P_);
        Y_valid_ = true;

        Base::storeUpdatePoint();
    }
};

}  // namespace stt

#pragma GCC diagnostic pop

#endif  // STT_FILTERS_INFORMATION_KALMAN_FILTER_HPP

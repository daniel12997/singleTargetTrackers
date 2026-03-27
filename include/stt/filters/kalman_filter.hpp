#ifndef STT_FILTERS_KALMAN_FILTER_HPP
#define STT_FILTERS_KALMAN_FILTER_HPP

// KalmanFilter — classical linear Kalman filter (spec:L420-519).
//
// Implements standard KF equations: F*x, F*P*F' + Q (predict),
// and Joseph form covariance update for numerical stability.
//
// All workspace matrices are pre-allocated as fixed-size members — zero heap
// allocation on the predict/update hot path.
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
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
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

    // Pre-allocated workspace — zero heap allocation on hot path
    StateMat<Base::N> F_ws_;
    StateMat<Base::N> Q_ws_;
    ObsMat<Base::Nz, Base::N> H_ws_;
    GainMat<Base::N, Base::Nz> K_ws_;
    StateMat<Base::N> P_temp_ws_;
    MeasMat<Base::Nz> S_ws_;
    MeasVec<Base::Nz> z_pred_ws_;

public:
    // Constructor from KFParams
    explicit KalmanFilter(const KFParams<MotionModel>& params)
        : Base(static_cast<const MotionModel&>(params), MeasurementModel()) {
        Base::enableSmoothing_ = params.enableSmoothing;
    }

    // Expose inherited platform update from FilterBase
    using Base::update;

    // Convenience update without explicit platform (uses default NonePlatform)
    void update(const MeasVec<Base::Nz>& z, const MeasMat<Base::Nz>& R) {
        updateImpl(z, R, NonePlatform{});
    }

private:
    // Predict step: x = F*x, P = F*P*F' + Q
    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        StateVec<Base::N> x_pre = Base::x_;
        StateMat<Base::N> P_pre = Base::P_;

        F_ws_ = Base::motionModel_.F(Base::x_, dt);
        Q_ws_ = Base::motionModel_.Q(dt);

        Base::x_ = F_ws_ * Base::x_;
        Base::P_ = F_ws_ * Base::P_ * F_ws_.t() + Q_ws_;
        Base::enforceSymmetry(Base::P_);

        Base::storePredictPoint(x_pre, P_pre, F_ws_, true);
    }

    // Update step: innovation, Kalman gain, state, Joseph form covariance
    template <typename Platform>
    void updateImpl(const MeasVec<Base::Nz>& z, const MeasMat<Base::Nz>& R,
                    const Platform& platform) {
        H_ws_ = Base::measModel_.template H<MotionModel>(Base::x_, platform);
        z_pred_ws_ = Base::measModel_.template h<MotionModel>(Base::x_, platform);

        Base::innovation_ = z - z_pred_ws_;
        Base::wrapInnovation(Base::innovation_, z, z_pred_ws_);

        S_ws_ = H_ws_ * Base::P_ * H_ws_.t() + R;
        Base::S_ = S_ws_;

        // Kalman gain via solve for numerical stability: K = P*H' * S^{-1}
        // solve(S, H*P) gives S^{-1}*(H*P); transpose to get K = (H*P)'*S^{-T}
        K_ws_ = arma::solve(S_ws_, H_ws_ * Base::P_).t();

        Base::x_ += K_ws_ * Base::innovation_;

        // Joseph form: P = (I - K*H)*P*(I - K*H)' + K*R*K'
        P_temp_ws_ = Base::I_N_ - K_ws_ * H_ws_;
        Base::P_ = P_temp_ws_ * Base::P_ * P_temp_ws_.t() + K_ws_ * R * K_ws_.t();
        Base::enforceSymmetry(Base::P_);

        Base::storeUpdatePoint();
    }
};

}  // namespace stt

#endif  // STT_FILTERS_KALMAN_FILTER_HPP

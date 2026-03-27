#ifndef STT_FILTERS_SCHMIDT_KALMAN_FILTER_HPP
#define STT_FILTERS_SCHMIDT_KALMAN_FILTER_HPP

// Schmidt-Kalman Filter (spec:L293-329).
//
// Partitions state into estimated parameters (tracked) and considered parameters
// (unestimated, but contribute to covariance). Considered parameters affect the
// Kalman gain and innovation covariance but are never updated. Uses EKF-style
// linearization. Only valid with ConsideredState<N> platform policy.
//
// All workspace matrices are pre-allocated as fixed-size members — zero heap
// allocation on the predict/update hot path.
//
// References:
//   Schmidt, S.F. (1966) "Application of state-space methods to navigation problems"
//   Spec: L293-329

#include <stt/filters/filter_base.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <functional>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#include <armadillo>
#pragma GCC diagnostic pop

// Suppress GCC false-positive -Wmaybe-uninitialized for arma::fixed types
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"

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

    // Compile-time considered dimension
    static constexpr arma::uword Nc =
        static_cast<arma::uword>(PlatformPolicy::kConsideredDim);

public:
    // State dimension and measurement dimension (legacy aliases)
    static constexpr int kStateDim = state_traits<MotionModel>::kStateDim;
    static constexpr int kMeasDim = MeasurementModel::kMeasDim;
    static constexpr int kConsideredDim = PlatformPolicy::kConsideredDim;

    explicit SchmidtKF(const SchmidtKFParams<MotionModel>& params)
        : consideredJacobian_(params.consideredJacobian) {

        Base::motionModel_ = static_cast<const MotionModel&>(params);
        Base::enableSmoothing_ = params.enableSmoothing;

        // Initialize considered state from params (dynamic → fixed)
        c_.zeros();
        if (params.consideredInitialState.n_elem == Nc) {
            c_ = params.consideredInitialState;
        }

        // Initialize considered covariance (dynamic → fixed)
        P_cc_.zeros();
        if (params.consideredInitialCov.n_rows == Nc &&
            params.consideredInitialCov.n_cols == Nc) {
            P_cc_ = params.consideredInitialCov;
        }

        // Process noise for considered state (default: zero)
        Q_c_.zeros();
        if (params.consideredProcessNoise.n_rows == Nc &&
            params.consideredProcessNoise.n_cols == Nc) {
            Q_c_ = params.consideredProcessNoise;
        }

        P_xc_.zeros();
    }

    // Override setState to handle estimated/considered partitioning
    void setState(const arma::vec& x, const arma::mat& P) {
        Base::x_ = x;
        Base::P_ = P;
        Base::enforceSymmetry(Base::P_);
        // Initialize cross-covariance: P_xc = 0 initially (no correlation)
        P_xc_.zeros();
        Base::initialized_ = true;
    }

    // Get considered state (spec:L297)
    StateVec<Nc> getConsideredState() const { return c_; }

    // Get cross-covariance P_xc
    FixedMat<Base::N, Nc> getCrossCovariance() const { return P_xc_; }

    // Get considered state covariance P_cc
    StateMat<Nc> getConsideredCovariance() const { return P_cc_; }

private:
    // Considered state vector (never updated)
    StateVec<Nc> c_;

    // Covariance blocks (spec:L305-326) — fixed types
    FixedMat<Base::N, Nc> P_xc_;  // estimated-to-considered cross-covariance
    StateMat<Nc> P_cc_;            // considered state covariance
    StateMat<Nc> Q_c_;             // process noise for considered state

    // User-provided considered Jacobian function
    std::function<arma::mat(const arma::vec&, const arma::vec&, const arma::vec&)>
        consideredJacobian_;

    // Workspace
    StateMat<Base::N> F_ws_;
    StateMat<Base::N> Q_ws_;
    ObsMat<Base::Nz, Base::N> H_x_ws_;
    FixedMat<Base::Nz, Nc> H_c_ws_;
    MeasMat<Base::Nz> S_ws_;
    MeasVec<Base::Nz> z_pred_ws_;
    GainMat<Base::N, Base::Nz> K_ws_;
    StateMat<Base::N> I_KH_ws_;
    FixedMat<Base::N, Nc> P_xc_new_ws_;

    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        StateVec<Base::N> x_pre = Base::x_;
        StateMat<Base::N> P_pre = Base::P_;

        F_ws_ = Base::motionModel_.F(Base::x_, dt);
        Q_ws_ = Base::motionModel_.Q(dt);

        Base::x_ = Base::motionModel_.f(Base::x_, dt);

        // Covariance blocks (spec:L307-310)
        Base::P_ = F_ws_ * Base::P_ * F_ws_.t() + Q_ws_;
        P_xc_ = F_ws_ * P_xc_;
        P_cc_ += Q_c_;

        Base::enforceSymmetry(Base::P_);
        P_cc_ = 0.5 * (P_cc_ + P_cc_.t());  // enforce symmetry for Nc×Nc block

        Base::storePredictPoint(x_pre, P_pre, F_ws_, true);
    }

    template <typename Platform>
    void updateImpl(const MeasVec<Base::Nz>& z, const MeasMat<Base::Nz>& R,
                    const Platform& platform) {
        H_x_ws_ = Base::measModel_.template H<MotionModel>(Base::x_, platform);

        // Get platform state for consideredJacobian
        arma::vec plat_state = platform.position;
        // Call user-provided considered Jacobian (returns dynamic arma::mat)
        arma::mat H_c_dyn = consideredJacobian_(Base::x_, c_, plat_state);
        if (H_c_dyn.n_rows == Base::Nz && H_c_dyn.n_cols == Nc) {
            H_c_ws_ = H_c_dyn;
        } else {
            H_c_ws_.zeros();
        }

        z_pred_ws_ = Base::measModel_.template h<MotionModel>(Base::x_, platform);

        Base::innovation_ = z - z_pred_ws_;
        Base::wrapInnovation(Base::innovation_, z, z_pred_ws_);

        // Innovation covariance including considered-state contributions (spec:L317)
        S_ws_ = H_x_ws_ * Base::P_ * H_x_ws_.t() +
                H_x_ws_ * P_xc_ * H_c_ws_.t() +
                H_c_ws_ * P_xc_.t() * H_x_ws_.t() +
                H_c_ws_ * P_cc_ * H_c_ws_.t() +
                R;
        Base::S_ = S_ws_;

        // Kalman gain for estimated state only (spec:L318)
        // K = (P_xx*H_x^T + P_xc*H_c^T) * S^{-1}
        FixedMat<Base::N, Base::Nz> numerator =
            Base::P_ * H_x_ws_.t() + P_xc_ * H_c_ws_.t();
        K_ws_ = arma::solve(S_ws_, numerator.t()).t();

        // State update: only estimated state (spec:L319)
        Base::x_ += K_ws_ * Base::innovation_;

        // Covariance update (spec:L320-325)
        I_KH_ws_ = Base::I_N_ - K_ws_ * H_x_ws_;

        Base::P_ = I_KH_ws_ * Base::P_ * I_KH_ws_.t() +
                   K_ws_ * R * K_ws_.t() +
                   K_ws_ * H_c_ws_ * P_cc_ * H_c_ws_.t() * K_ws_.t() -
                   I_KH_ws_ * P_xc_ * H_c_ws_.t() * K_ws_.t() -
                   K_ws_ * H_c_ws_ * P_xc_.t() * I_KH_ws_.t();

        // P_xc_upd = P_xc - K * (H_x * P_xc + H_c * P_cc)
        P_xc_ -= K_ws_ * (H_x_ws_ * P_xc_ + H_c_ws_ * P_cc_);

        // P_cc is unchanged (spec:L325)

        Base::enforceSymmetry(Base::P_);
        P_cc_ = 0.5 * (P_cc_ + P_cc_.t());  // enforce symmetry for Nc×Nc block

        Base::storeUpdatePoint();
    }
};

}  // namespace stt

#pragma GCC diagnostic pop

#endif  // STT_FILTERS_SCHMIDT_KALMAN_FILTER_HPP

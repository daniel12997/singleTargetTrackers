#ifndef STT_FILTERS_ITERATED_EKF_HPP
#define STT_FILTERS_ITERATED_EKF_HPP

// Iterated Extended Kalman Filter (spec:L240-260).
//
// Predict identical to EKF. Update iteratively re-linearizes H(x) at the
// updated state until convergence (spec:L246-253):
//   x_{i+1} = x_pred + K_i * (z - h(x_i) - H_i * (x_pred - x_i))
//   Convergence: dx^T * P_pred^{-1} * dx < convergenceTol
//
// Final covariance uses Joseph form with last iteration's Jacobian (spec:L253).
//
// All workspace matrices are pre-allocated as fixed-size members — zero heap
// allocation on the predict/update hot path.
//
// References:
//   Bell & Cathey (1993) (spec:L1070)

#include <stt/filters/filter_base.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/utils/angle_wrap.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

template <typename MotionModel>
struct IEKFParams : public MotionModel {
    int maxIterations = 10;       // (spec:L259)
    double convergenceTol = 1e-6; // (spec:L260)
    double refLat = 0.0;
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class IEKF
    : public FilterBase<IEKF<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    static_assert(!is_considered_state<PlatformPolicy>::value,
        "ConsideredState is only valid with SchmidtKF (spec:L329)");

    using Base = FilterBase<IEKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

    // Pre-allocated workspace — zero heap allocation on hot path
    StateMat<Base::N> F_ws_;
    StateMat<Base::N> Q_ws_;
    ObsMat<Base::Nz, Base::N> H_ws_;
    GainMat<Base::N, Base::Nz> K_ws_;
    StateMat<Base::N> P_temp_ws_;
    MeasMat<Base::Nz> S_ws_;
    MeasVec<Base::Nz> h_ws_;
    MeasVec<Base::Nz> innov_ws_;

public:
    explicit IEKF(const IEKFParams<MotionModel>& params)
        : Base(static_cast<const MotionModel&>(params), MeasurementModel())
        , maxIterations_(params.maxIterations)
        , convergenceTol_(params.convergenceTol) {
        Base::enableSmoothing_ = params.enableSmoothing;
    }

private:
    int maxIterations_;
    double convergenceTol_;

    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        StateVec<Base::N> x_pre = Base::x_;
        StateMat<Base::N> P_pre = Base::P_;

        F_ws_ = Base::motionModel_.F(Base::x_, dt);
        Q_ws_ = Base::motionModel_.Q(dt);
        Base::x_ = Base::motionModel_.f(Base::x_, dt);
        Base::P_ = F_ws_ * Base::P_ * F_ws_.t() + Q_ws_;
        Base::enforceSymmetry(Base::P_);

        Base::storePredictPoint(x_pre, P_pre, F_ws_, true);
    }

    // GCC false-positive -Wmaybe-uninitialized for arma::fixed copy construction
    // in updateImpl local variables at -O3.
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
    template <typename Platform>
    void updateImpl(const MeasVec<Base::Nz>& z, const MeasMat<Base::Nz>& R,
                    const Platform& platform) {
        const StateVec<Base::N> x_pred = Base::x_;
        const StateMat<Base::N> P_pred = Base::P_;

        StateVec<Base::N> x_i = x_pred;

        for (int iter = 0; iter < maxIterations_; ++iter) {
            H_ws_ = Base::measModel_.template H<MotionModel>(x_i, platform);
            S_ws_ = H_ws_ * P_pred * H_ws_.t() + R;
            K_ws_ = arma::solve(S_ws_, H_ws_ * P_pred).t();

            h_ws_ = Base::measModel_.template h<MotionModel>(x_i, platform);

            // Innovation with angle wrapping, including re-linearization offset (spec:L250)
            innov_ws_ = z - h_ws_;
            Base::wrapInnovation(innov_ws_, z, h_ws_);

            StateVec<Base::N> x_next = x_pred + K_ws_ * (innov_ws_ - H_ws_ * (x_pred - x_i));

            // Convergence check (spec:L252)
            StateVec<Base::N> dx = x_next - x_i;
            double conv = arma::dot(dx, arma::solve(P_pred, dx));
            x_i = x_next;
            if (conv < convergenceTol_) break;
        }

        Base::x_ = x_i;

        // Store innovation from final iteration
        h_ws_ = Base::measModel_.template h<MotionModel>(x_i, platform);
        Base::innovation_ = z - h_ws_;
        Base::wrapInnovation(Base::innovation_, z, h_ws_);
        Base::S_ = S_ws_;

        // Joseph form with final iteration Jacobian (spec:L253)
        P_temp_ws_ = Base::I_N_ - K_ws_ * H_ws_;
        Base::P_ = P_temp_ws_ * P_pred * P_temp_ws_.t() + K_ws_ * R * K_ws_.t();
        Base::enforceSymmetry(Base::P_);

        Base::storeUpdatePoint();
    }
    #pragma GCC diagnostic pop
};

}  // namespace stt

#endif  // STT_FILTERS_ITERATED_EKF_HPP

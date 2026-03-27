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
// References:
//   Bell & Cathey (1993) (spec:L1070)

#include <stt/filters/filter_base.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>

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

public:
    explicit IEKF(const IEKFParams<MotionModel>& params)
        : maxIterations_(params.maxIterations)
        , convergenceTol_(params.convergenceTol)
        , enableSmoothing_(params.enableSmoothing) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);
    }

private:
    int maxIterations_;
    double convergenceTol_;
    bool enableSmoothing_ = false;

    void predictImpl(double dt) {
        // Store pre-predict state for smoothing
        arma::vec x_filtered_prev = Base::x_;
        arma::mat P_filtered_prev = Base::P_;

        arma::mat Fmat = Base::motionModel_.F(Base::x_, dt);
        arma::mat Qmat = Base::motionModel_.Q(dt);
        Base::x_ = Base::motionModel_.f(Base::x_, dt);
        Base::P_ = Fmat * Base::P_ * Fmat.t() + Qmat;
        Base::enforceSymmetry(Base::P_);

        // Store track point for smoothing
        if (enableSmoothing_) {
            TrackPoint pt;
            pt.timestamp = 0.0;
            pt.x_filtered = x_filtered_prev;
            pt.P_filtered = P_filtered_prev;
            pt.x_predicted = Base::x_;
            pt.P_predicted = Base::P_;
            pt.F = Fmat;
            pt.hasJacobian = true;
            this->history_.push_back(pt);
        }
    }

    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        predictImpl(dt);
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        const arma::vec x_pred = Base::x_;
        const arma::mat P_pred = Base::P_;
        auto isAngle = Base::measModel_.isAngularComponent();

        arma::vec x_i = x_pred;
        arma::mat H_i, K_i;
        arma::mat S_i;

        for (arma::uword iter = 0; iter < static_cast<arma::uword>(maxIterations_); ++iter) {
            H_i = Base::measModel_.template H<MotionModel>(x_i, platform);
            S_i = H_i * P_pred * H_i.t() + R;
            K_i = arma::solve(S_i, H_i * P_pred).t();  // spec:L807 — use solve, not inv

            // Cache h(x_i) to avoid redundant evaluations
            arma::vec h_i = Base::measModel_.template h<MotionModel>(x_i, platform);

            // Innovation with angle wrapping, including re-linearization offset (spec:L250)
            arma::vec innov = z - h_i;
            for (size_t j = 0; j < isAngle.size(); ++j) {
                if (isAngle[j]) {
                    innov(j) = AngleWrap<double>(z(j)) - AngleWrap<double>(h_i(j));
                }
            }
            arma::vec x_next = x_pred + K_i * (innov - H_i * (x_pred - x_i));

            // Convergence check (spec:L252)
            arma::vec dx = x_next - x_i;
            double conv = arma::dot(dx, arma::solve(P_pred, dx));
            x_i = x_next;
            if (conv < convergenceTol_) break;
        }

        Base::x_ = x_i;

        // Store innovation from final iteration (cache h to avoid redundant call)
        arma::vec h_final = Base::measModel_.template h<MotionModel>(x_i, platform);
        Base::innovation_ = z - h_final;
        for (size_t j = 0; j < isAngle.size(); ++j) {
            if (isAngle[j]) {
                Base::innovation_(j) = AngleWrap<double>(z(j)) -
                    AngleWrap<double>(h_final(j));
            }
        }
        Base::S_ = S_i;

        // Joseph form with final iteration Jacobian and gain (spec:L253)
        const arma::uword n = Base::x_.n_rows;
        arma::mat I = arma::eye(n, n);
        arma::mat IKH = I - K_i * H_i;
        Base::P_ = IKH * P_pred * IKH.t() + K_i * R * K_i.t();
        Base::enforceSymmetry(Base::P_);

        // Update last stored track point with filtered estimate
        if (enableSmoothing_ && !this->history_.empty()) {
            this->history_.points.back().x_filtered = Base::x_;
            this->history_.points.back().P_filtered = Base::P_;
        }
    }
};

}  // namespace stt

#endif  // STT_FILTERS_ITERATED_EKF_HPP

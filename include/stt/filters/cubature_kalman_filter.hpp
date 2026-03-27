#ifndef STT_FILTERS_CUBATURE_KALMAN_FILTER_HPP
#define STT_FILTERS_CUBATURE_KALMAN_FILTER_HPP

// Cubature Kalman Filter (spec:L262-273).
//
// Third-degree spherical-radial cubature rule. 2n points with equal weights 1/(2n).
// No tuning parameters (unlike UKF).
// Points: xi_i = x ± sqrt(n) * L * e_i (spec:L266-268)
//
// References:
//   Arasaratnam & Haykin (2009) (spec:L1072)

#include <stt/filters/filter_base.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>
#include <cmath>

namespace stt {

template <typename MotionModel>
struct CKFParams : public MotionModel {
    double refLat = 0.0;
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class CKF
    : public FilterBase<CKF<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    static_assert(!is_considered_state<PlatformPolicy>::value,
        "ConsideredState is only valid with SchmidtKF (spec:L329)");

    using Base = FilterBase<CKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit CKF(const CKFParams<MotionModel>& params)
        : enableSmoothing_(params.enableSmoothing) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);
    }

    // Override gate() to compute S from cubature points (no explicit H needed)
    template <typename Platform>
    double gate(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        const arma::uword n = Base::x_.n_rows;
        const arma::uword m = z.n_rows;
        auto isAngle = Base::measModel_.isAngularComponent();

        CubaturePoints cp = generateCubaturePoints(Base::x_, Base::P_);

        // Transform cubature points through h(x, platform)
        arma::mat Zi(m, 2 * n);
        for (arma::uword i = 0; i < 2 * n; ++i) {
            Zi.col(i) = Base::measModel_.template h<MotionModel>(cp.points.col(i), platform);
        }

        // Predicted measurement mean (circular averaging for angles)
        arma::vec z_pred = arma::zeros(m);
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                double S_sum = 0.0, C_sum = 0.0;
                for (arma::uword i = 0; i < 2 * n; ++i) {
                    S_sum += cp.weight * std::sin(Zi(j, i));
                    C_sum += cp.weight * std::cos(Zi(j, i));
                }
                z_pred(j) = std::atan2(S_sum, C_sum);
            } else {
                for (arma::uword i = 0; i < 2 * n; ++i) {
                    z_pred(j) += cp.weight * Zi(j, i);
                }
            }
        }

        // Innovation covariance S from cubature points
        arma::mat S = arma::zeros(m, m);
        for (arma::uword i = 0; i < 2 * n; ++i) {
            arma::vec dz = Zi.col(i) - z_pred;
            // Wrap angular residuals
            for (arma::uword j = 0; j < m; ++j) {
                if (j < isAngle.size() && isAngle[j]) {
                    dz(j) = AngleWrap<double>(Zi(j, i)) - AngleWrap<double>(z_pred(j));
                }
            }
            S += cp.weight * dz * dz.t();
        }
        S += R;

        // Innovation with wrapping
        arma::vec innov = z - z_pred;
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                innov(j) = AngleWrap<double>(z(j)) - AngleWrap<double>(z_pred(j));
            }
        }

        return arma::dot(innov, arma::solve(S, innov));
    }

private:
    bool enableSmoothing_ = false;

    struct CubaturePoints {
        arma::mat points;  // n × 2n
        double weight;     // 1/(2n) — same for all points, both mean and covariance
    };

    CubaturePoints generateCubaturePoints(const arma::vec& x, const arma::mat& P) const {
        const arma::uword n = x.n_rows;
        CubaturePoints cp;
        cp.points.resize(n, 2 * n);
        cp.weight = 1.0 / (2.0 * static_cast<double>(n));

        arma::mat L;
        bool ok = arma::chol(L, P, "lower");
        if (!ok) {
            throw std::runtime_error("CKF: Cholesky decomposition failed");
        }

        const double sqrtN = std::sqrt(static_cast<double>(n));
        for (arma::uword i = 0; i < n; ++i) {
            cp.points.col(i) = x + sqrtN * L.col(i);
            cp.points.col(i + n) = x - sqrtN * L.col(i);
        }

        return cp;
    }

    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        // Store pre-predict state for smoothing
        arma::vec x_filtered_prev = Base::x_;
        arma::mat P_filtered_prev = Base::P_;

        // Cache pre-predict state for state-dependent Q (frozen-coefficient, spec:L552)
        Base::motionModel_.cacheState(Base::x_);

        const arma::uword n = Base::x_.n_rows;
        // Generate cubature points from current (pre-predict) state
        CubaturePoints cp = generateCubaturePoints(Base::x_, Base::P_);

        arma::mat Xi(n, 2 * n);
        for (arma::uword i = 0; i < 2 * n; ++i) {
            Xi.col(i) = Base::motionModel_.f(cp.points.col(i), dt);
        }

        // Weighted mean (equal weights)
        Base::x_ = arma::sum(Xi, 1) * cp.weight;

        // Weighted covariance + Q
        Base::P_ = arma::zeros(n, n);
        for (arma::uword i = 0; i < 2 * n; ++i) {
            arma::vec dx = Xi.col(i) - Base::x_;
            Base::P_ += cp.weight * dx * dx.t();
        }
        // Add process noise (Q evaluated at pre-predict state)
        Base::P_ += Base::motionModel_.Q(dt);
        Base::enforceSymmetry(Base::P_);

        // Store track point for smoothing with cross-covariance
        if (enableSmoothing_) {
            arma::mat P_cross = arma::zeros(n, n);
            for (arma::uword i = 0; i < 2 * n; ++i) {
                arma::vec dx = cp.points.col(i) - x_filtered_prev;
                arma::vec dxi = Xi.col(i) - Base::x_;
                P_cross += cp.weight * dx * dxi.t();
            }
            TrackPoint pt;
            pt.timestamp = 0.0;
            pt.x_filtered = x_filtered_prev;
            pt.P_filtered = P_filtered_prev;
            pt.x_predicted = Base::x_;
            pt.P_predicted = Base::P_;
            pt.P_cross = P_cross;
            pt.hasCrossCovariance = true;
            this->history_.push_back(pt);
        }
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        const arma::uword n = Base::x_.n_rows;
        const arma::uword m = z.n_rows;
        auto isAngle = Base::measModel_.isAngularComponent();

        CubaturePoints cp = generateCubaturePoints(Base::x_, Base::P_);

        arma::mat Zi(m, 2 * n);
        for (arma::uword i = 0; i < 2 * n; ++i) {
            Zi.col(i) = Base::measModel_.template h<MotionModel>(cp.points.col(i), platform);
        }

        // Predicted measurement mean (circular for angles)
        arma::vec z_pred = arma::zeros(m);
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                double S_sum = 0.0, C_sum = 0.0;
                for (arma::uword i = 0; i < 2 * n; ++i) {
                    S_sum += cp.weight * std::sin(Zi(j, i));
                    C_sum += cp.weight * std::cos(Zi(j, i));
                }
                z_pred(j) = std::atan2(S_sum, C_sum);
            } else {
                for (arma::uword i = 0; i < 2 * n; ++i) {
                    z_pred(j) += cp.weight * Zi(j, i);
                }
            }
        }

        // Innovation covariance S and cross-covariance P_xz (spec:L271-273)
        arma::mat S = arma::zeros(m, m);
        arma::mat P_xz = arma::zeros(n, m);
        for (arma::uword i = 0; i < 2 * n; ++i) {
            arma::vec dz = Zi.col(i) - z_pred;
            for (arma::uword j = 0; j < m; ++j) {
                if (j < isAngle.size() && isAngle[j]) {
                    dz(j) = AngleWrap<double>(Zi(j, i)) - AngleWrap<double>(z_pred(j));
                }
            }
            arma::vec dx = cp.points.col(i) - Base::x_;
            S += cp.weight * dz * dz.t();
            P_xz += cp.weight * dx * dz.t();
        }
        S += R;

        arma::mat K = arma::solve(S, P_xz.t()).t();  // spec:L807 — use solve, not inv

        Base::innovation_ = z - z_pred;
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                Base::innovation_(j) = AngleWrap<double>(z(j)) - AngleWrap<double>(z_pred(j));
            }
        }
        Base::S_ = S;

        Base::x_ += K * Base::innovation_;
        Base::P_ -= K * S * K.t();
        Base::enforceSymmetry(Base::P_);

        // Update last stored track point with filtered estimate
        if (enableSmoothing_ && !this->history_.empty()) {
            this->history_.points.back().x_filtered = Base::x_;
            this->history_.points.back().P_filtered = Base::P_;
        }
    }
};

}  // namespace stt

#endif  // STT_FILTERS_CUBATURE_KALMAN_FILTER_HPP

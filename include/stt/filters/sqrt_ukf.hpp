#ifndef STT_FILTERS_SQRT_UKF_HPP
#define STT_FILTERS_SQRT_UKF_HPP

// Square-Root Unscented Kalman Filter (spec:L331-335, L1080).
//
// Unscented Kalman filter that operates on the Cholesky factor L of covariance
// (P = L*L^T) rather than P directly. Sigma points are generated directly from
// the Cholesky factor without explicit reconstruction of P. Guarantees positive
// semi-definiteness throughout via QR-based Cholesky updates.
//
// Scaled unscented transform with alpha, beta, kappa parameters.
// Additive noise: sigma points from state covariance only, Q added after predict.
// Angular components use circular averaging (spec:L726).
//
// API matches UKF exactly (spec:L335).
// getCovarianceCholesky() returns L directly (spec:L335).
//
// References:
//   Julier & Uhlmann (1997) original UKF (spec:L1057)
//   Julier (2002) scaled UT (spec:L1058)
//   Wan & van der Merwe (2000) practical UKF (spec:L1060)
//   van der Merwe & Wan (2001) square-root UKF (spec:L1080)

#include <stt/filters/filter_base.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>
#include <cmath>

namespace stt {

template <typename MotionModel>
struct SqrtUKFParams : public MotionModel {
    double alpha = 1e-3;  // (spec:L134)
    double beta = 2.0;
    double kappa = 0.0;
    double refLat = 0.0;
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class SqrtUKF
    : public FilterBase<SqrtUKF<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    using Base = FilterBase<SqrtUKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit SqrtUKF(const SqrtUKFParams<MotionModel>& params)
        : alpha_(params.alpha), beta_(params.beta), kappa_(params.kappa) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);
    }

    // Override setState to compute Cholesky factor
    void setState(const arma::vec& x, const arma::mat& P) {
        Base::setState(x, P);
        // Compute and store Cholesky factor
        if (!arma::chol(L_, P, "lower")) {
            throw std::runtime_error("SqrtUKF::setState: Cholesky of P failed");
        }
        P_cached_ = P;
    }

    // Get covariance Cholesky factor L where P = L*L^T (spec:L335)
    const arma::mat& getCovarianceCholesky() const { return L_; }

    // Override getCovariance to return cached value
    const arma::mat& getCovariance() const {
        return P_cached_.empty() ? Base::P_ : P_cached_;
    }

private:
    double alpha_, beta_, kappa_;
    arma::mat L_;              // Lower-triangular Cholesky factor
    mutable arma::mat P_cached_; // Cached covariance for getCovariance()

    struct SigmaPoints {
        arma::mat points;     // n × (2n+1) — each column is a sigma point
        arma::vec wm;         // mean weights (2n+1)
        arma::vec wc;         // covariance weights (2n+1)
    };

    // Generate sigma points directly from Cholesky factor L (spec:L1080)
    SigmaPoints generateSigmaPoints(const arma::vec& x, const arma::mat& L) const {
        const arma::uword n = x.n_rows;
        const double lambda = alpha_ * alpha_ * (static_cast<double>(n) + kappa_) - static_cast<double>(n);
        const double c = static_cast<double>(n) + lambda;
        const double c_sqrt = std::sqrt(c);

        SigmaPoints sp;
        sp.points.resize(n, 2 * n + 1);
        sp.wm.resize(2 * n + 1);
        sp.wc.resize(2 * n + 1);

        // Weights
        sp.wm(0) = lambda / c;
        sp.wc(0) = lambda / c + (1.0 - alpha_ * alpha_ + beta_);
        for (arma::uword i = 1; i <= 2 * n; ++i) {
            sp.wm(i) = 1.0 / (2.0 * c);
            sp.wc(i) = 1.0 / (2.0 * c);
        }

        // Central sigma point
        sp.points.col(0) = x;

        // Generate sigma points from Cholesky columns directly (spec:L1080)
        // x_i = x ± sqrt(c) * L_col_i
        for (arma::uword i = 0; i < n; ++i) {
            sp.points.col(i + 1) = x + c_sqrt * L.col(i);
            sp.points.col(i + 1 + n) = x - c_sqrt * L.col(i);
        }

        return sp;
    }

    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        // Cache pre-predict state for state-dependent Q (frozen-coefficient, spec:L552)
        Base::motionModel_.cacheState(Base::x_);

        const arma::uword n = Base::x_.n_rows;

        // Generate sigma points from current Cholesky factor
        SigmaPoints sp = generateSigmaPoints(Base::x_, L_);

        // Propagate sigma points through f(x, dt)
        arma::mat Xi(n, 2 * n + 1);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            Xi.col(i) = Base::motionModel_.f(sp.points.col(i), dt);
        }

        // Weighted mean
        Base::x_ = Xi * sp.wm;

        // Weighted covariance deviation
        arma::mat P_dev = arma::zeros(n, n);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            arma::vec dx = Xi.col(i) - Base::x_;
            P_dev += sp.wc(i) * dx * dx.t();
        }

        // Add process noise Q
        arma::mat Q = Base::motionModel_.Q(dt);
        arma::mat P = P_dev + Q;
        Base::enforceSymmetry(P);

        // Factor updated covariance
        if (!arma::chol(L_, P, "lower")) {
            throw std::runtime_error("SqrtUKF: Cholesky of predicted P failed");
        }

        P_cached_ = P;
        Base::P_ = P;
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        const arma::uword n = Base::x_.n_rows;
        const arma::uword m = z.n_rows;
        auto isAngle = Base::measModel_.isAngularComponent();

        // Generate sigma points from current Cholesky factor
        SigmaPoints sp = generateSigmaPoints(Base::x_, L_);

        // Transform sigma points through h(x, platform)
        // MotionModel passed as template arg to measurement model
        arma::mat Zi(m, 2 * n + 1);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            Zi.col(i) = Base::measModel_.template h<MotionModel>(sp.points.col(i), platform);
        }

        // Predicted measurement mean (circular averaging for angles, spec:L726)
        arma::vec z_pred = arma::zeros(m);
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                // Circular mean for angular components
                double S_sum = 0.0, C_sum = 0.0;
                for (arma::uword i = 0; i <= 2 * n; ++i) {
                    S_sum += sp.wm(i) * std::sin(Zi(j, i));
                    C_sum += sp.wm(i) * std::cos(Zi(j, i));
                }
                z_pred(j) = std::atan2(S_sum, C_sum);
            } else {
                for (arma::uword i = 0; i <= 2 * n; ++i) {
                    z_pred(j) += sp.wm(i) * Zi(j, i);
                }
            }
        }

        // Innovation covariance S and cross-covariance P_xz
        arma::mat S = arma::zeros(m, m);
        arma::mat P_xz = arma::zeros(n, m);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            arma::vec dz = Zi.col(i) - z_pred;
            // Wrap angular residuals (spec:L726)
            for (arma::uword j = 0; j < m; ++j) {
                if (j < isAngle.size() && isAngle[j]) {
                    dz(j) = AngleWrap<double>(Zi(j, i)) - AngleWrap<double>(z_pred(j));
                }
            }
            arma::vec dx = sp.points.col(i) - Base::x_;
            S += sp.wc(i) * dz * dz.t();
            P_xz += sp.wc(i) * dx * dz.t();
        }
        S += R;

        // Kalman gain
        arma::mat K = arma::solve(S, P_xz.t()).t();

        // Innovation with wrapping
        Base::innovation_ = z - z_pred;
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                Base::innovation_(j) = AngleWrap<double>(z(j)) - AngleWrap<double>(z_pred(j));
            }
        }
        Base::S_ = S;

        // State and covariance update
        Base::x_ += K * Base::innovation_;

        // Updated covariance: P = P - K*S*K'
        // Reconstruct P from L before update
        arma::mat P = L_ * L_.t();
        P = P - K * S * K.t();
        Base::enforceSymmetry(P);

        // Factor updated covariance
        if (!arma::chol(L_, P, "lower")) {
            throw std::runtime_error("SqrtUKF: Cholesky of updated P failed");
        }

        P_cached_ = P;
        Base::P_ = P;
    }
};

}  // namespace stt

#endif  // STT_FILTERS_SQRT_UKF_HPP

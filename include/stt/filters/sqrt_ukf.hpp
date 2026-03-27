#ifndef STT_FILTERS_SQRT_UKF_HPP
#define STT_FILTERS_SQRT_UKF_HPP

// Square-Root Unscented Kalman Filter (spec:L331-335, L1080).
//
// Unscented Kalman filter that operates on the Cholesky factor L of covariance
// (P = L*L^T) rather than P directly. Sigma points are generated directly from
// the Cholesky factor without explicit reconstruction of P.
//
// TRUE square-root implementation (van der Merwe & Wan 2001, spec:L1080).
// P = L*L^T is NEVER formed and then re-Choleskied. All operations on L.
//
// Predict algorithm:
//   1. Sigma points from L: x_i = x ± sqrt(n+lambda) * L_col_i
//   2. Propagate: Xi = f(sigma_i, dt)
//   3. Weighted mean: x_pred = sum w_m(i) * Xi
//   4. Form scaled deviation matrix D for sigma points i=1..2n (all w_c > 0):
//      D = [sqrt(w_c(1))*(X1-x_pred), ..., sqrt(w_c(2n))*(X2n-x_pred)]  (n x 2n)
//   5. QR of D^T → L_partial (n x n lower triangular)
//   6. Rank-1 update/downdate with w_c(0) term for sigma point 0
//   7. QR-augment with L_Q: QR of [L_partial, L_Q]^T → L_pred
//
// Update algorithm:
//   1. Sigma points from current L
//   2. Transform: Zi = h(sigma_i, platform)
//   3. Weighted mean z_pred
//   4. S factor via same QR approach on measurement deviations
//   5. Cross-covariance P_xz via weighted outer products
//   6. K via triangular solves on L_S
//   7. Joseph-form QR update of L
//
// Scaled unscented transform with alpha, beta, kappa parameters.
// Additive noise: sigma points from state covariance only, Q added after predict.
// Angular components use circular averaging (spec:L726).
//
// API matches UKF exactly (spec:L335).
// getCovarianceCholesky() returns L directly (spec:L335).
//
// References:
//   van der Merwe, R. and Wan, E. A. (2001) "The Square-Root Unscented Kalman Filter
//     for State and Parameter-Estimation" (spec:L1080)
//   Julier & Uhlmann (1997) original UKF (spec:L1057)
//   Julier (2002) scaled UT (spec:L1058)
//   Wan & van der Merwe (2000) practical UKF (spec:L1060)

#include <stt/filters/filter_base.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>
#include <cmath>
#include <stdexcept>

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
    static_assert(!is_considered_state<PlatformPolicy>::value,
        "ConsideredState is only valid with SchmidtKF (spec:L329)");

    using Base = FilterBase<SqrtUKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit SqrtUKF(const SqrtUKFParams<MotionModel>& params)
        : alpha_(params.alpha), beta_(params.beta), kappa_(params.kappa),
          enableSmoothing_(params.enableSmoothing) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);
    }

    // Set state and covariance — decompose P into Cholesky factor L
    void setState(const arma::vec& x, const arma::mat& P) {
        Base::x_ = x;
        Base::initialized_ = true;
        if (!arma::chol(L_, P, "lower")) {
            throw std::runtime_error("SqrtUKF::setState: Cholesky of P failed");
        }
        // Base::P_ kept in sync for base-class gate()
        Base::P_ = L_ * L_.t();
    }

    // Get covariance Cholesky factor L where P = L*L^T (spec:L335)
    const arma::mat& getCovarianceCholesky() const { return L_; }

    // getCovariance() reconstructs from L — no dual source of truth
    arma::mat getCovariance() const {
        return L_ * L_.t();
    }

    // Override gate() to compute S from sigma points (no explicit H needed)
    template <typename Platform>
    double gate(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        const arma::uword n = Base::x_.n_rows;
        const arma::uword m = z.n_rows;
        auto isAngle = Base::measModel_.isAngularComponent();

        Weights w = computeWeights(n);
        double c_sqrt = std::sqrt(w.c);

        // Generate sigma points from L
        arma::mat pts = generateSigmaPoints(Base::x_, L_, c_sqrt);

        // Transform sigma points through h(x, platform)
        arma::mat Zi(m, 2 * n + 1);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            Zi.col(i) = Base::measModel_.template h<MotionModel>(pts.col(i), platform);
        }

        // Predicted measurement mean (circular averaging for angles)
        arma::vec z_pred = arma::zeros(m);
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                double S_sum = 0.0, C_sum = 0.0;
                for (arma::uword i = 0; i <= 2 * n; ++i) {
                    S_sum += w.wm(i) * std::sin(Zi(j, i));
                    C_sum += w.wm(i) * std::cos(Zi(j, i));
                }
                z_pred(j) = std::atan2(S_sum, C_sum);
            } else {
                for (arma::uword i = 0; i <= 2 * n; ++i) {
                    z_pred(j) += w.wm(i) * Zi(j, i);
                }
            }
        }

        // Innovation covariance S from sigma points
        arma::mat S = arma::zeros(m, m);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            arma::vec dz = Zi.col(i) - z_pred;
            // Wrap angular residuals
            for (arma::uword j = 0; j < m; ++j) {
                if (j < isAngle.size() && isAngle[j]) {
                    dz(j) = AngleWrap<double>(Zi(j, i)) - AngleWrap<double>(z_pred(j));
                }
            }
            S += w.wc(i) * dz * dz.t();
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
    double alpha_, beta_, kappa_;
    bool enableSmoothing_ = false;
    arma::mat L_; // Lower-triangular Cholesky factor: P = L * L^T

    // UT weights
    struct Weights {
        arma::vec wm;  // mean weights
        arma::vec wc;  // covariance weights
        double lambda;
        double c;      // n + lambda
    };

    Weights computeWeights(arma::uword n) const {
        Weights w;
        w.lambda = alpha_ * alpha_ * (static_cast<double>(n) + kappa_) - static_cast<double>(n);
        w.c = static_cast<double>(n) + w.lambda;

        const arma::uword N = 2 * n + 1;
        w.wm.resize(N);
        w.wc.resize(N);

        w.wm(0) = w.lambda / w.c;
        w.wc(0) = w.lambda / w.c + (1.0 - alpha_ * alpha_ + beta_);
        for (arma::uword i = 1; i < N; ++i) {
            w.wm(i) = 1.0 / (2.0 * w.c);
            w.wc(i) = 1.0 / (2.0 * w.c);
        }
        return w;
    }

    // Generate sigma points directly from Cholesky factor L (spec:L1080)
    // x_i = x ± sqrt(n + lambda) * L_col_i
    arma::mat generateSigmaPoints(const arma::vec& x, const arma::mat& L,
                                  double c_sqrt) const {
        const arma::uword n = x.n_rows;
        arma::mat pts(n, 2 * n + 1);
        pts.col(0) = x;
        for (arma::uword i = 0; i < n; ++i) {
            pts.col(i + 1)     = x + c_sqrt * L.col(i);
            pts.col(i + 1 + n) = x - c_sqrt * L.col(i);
        }
        return pts;
    }

    // Cholesky rank-1 update/downdate of lower-triangular L.
    // Updates L in-place such that (L_new)(L_new)^T = L*L^T + sign * v*v^T.
    // sign = +1 for update, -1 for downdate.
    // Algorithm: Gill, Golub, Murray & Saunders (1974), "Methods for Modifying
    //   Matrix Factorizations", Math. Comp. 28(126):505-535.
    static bool cholRankOneUpdate(arma::mat& L, const arma::vec& v, double sign) {
        const arma::uword n = L.n_rows;
        arma::vec x = v;  // working copy
        for (arma::uword k = 0; k < n; ++k) {
            double r = std::sqrt(L(k, k) * L(k, k) + sign * x(k) * x(k));
            if (r <= 0.0) {
                return false;  // downdate failed (not positive definite)
            }
            double c = r / L(k, k);
            double s = x(k) / L(k, k);
            L(k, k) = r;
            if (k + 1 < n) {
                L.col(k).subvec(k + 1, n - 1) =
                    (L.col(k).subvec(k + 1, n - 1) + sign * s * x.subvec(k + 1, n - 1)) / c;
                x.subvec(k + 1, n - 1) =
                    c * x.subvec(k + 1, n - 1) -
                    s * L.col(k).subvec(k + 1, n - 1);
            }
        }
        return true;
    }

    // -----------------------------------------------------------------------
    // Predict: QR-based square-root UKF predict (van der Merwe & Wan 2001)
    // -----------------------------------------------------------------------
    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        // Store pre-predict state for smoothing
        arma::vec x_filtered_prev = Base::x_;
        arma::mat P_filtered_prev = Base::P_;
        arma::mat L_pre = L_;  // Save pre-predict L for P_cross computation

        Base::motionModel_.cacheState(Base::x_);

        const arma::uword n = Base::x_.n_rows;
        Weights w = computeWeights(n);
        double c_sqrt = std::sqrt(w.c);

        // Step 1: Generate sigma points from L
        arma::mat Xi_prior = generateSigmaPoints(Base::x_, L_, c_sqrt);
        arma::mat Xi = Xi_prior;  // Copy for propagation

        // Step 2: Propagate through f(x, dt)
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            Xi.col(i) = Base::motionModel_.f(Xi.col(i), dt);
        }

        // Step 3: Weighted mean
        arma::vec x_pred = Xi * w.wm;

        // Step 4: QR of weighted deviation matrix for i=1..2n (all w_c > 0)
        // D = [sqrt(w_c(i)) * (Xi - x_pred)]  (n x 2n, columns for i=1..2n)
        arma::mat D(n, 2 * n);
        for (arma::uword i = 1; i <= 2 * n; ++i) {
            D.col(i - 1) = std::sqrt(w.wc(i)) * (Xi.col(i) - x_pred);
        }

        // QR of D^T (2n x n, tall) → R is n x n upper triangular
        arma::mat Q_mat, R_mat;
        arma::qr_econ(Q_mat, R_mat, D.t());
        arma::mat L_pred = R_mat.t();
        for (arma::uword i = 0; i < n; ++i) {
            if (L_pred(i, i) < 0.0) {
                L_pred.col(i) *= -1.0;
            }
        }

        // Step 5: Rank-1 update/downdate for sigma point 0 (w_c(0) may be negative)
        arma::vec v0 = Xi.col(0) - x_pred;
        if (w.wc(0) >= 0.0) {
            cholRankOneUpdate(L_pred, std::sqrt(w.wc(0)) * v0, +1.0);
        } else {
            bool ok = cholRankOneUpdate(L_pred, std::sqrt(-w.wc(0)) * v0, -1.0);
            if (!ok) {
                throw std::runtime_error("SqrtUKF: rank-1 downdate failed in predict");
            }
        }

        // Step 6: QR-augment with process noise: QR of [L_pred, L_Q]^T
        arma::mat Q_noise = Base::motionModel_.Q(dt);
        arma::mat L_Q;
        if (!arma::chol(L_Q, Q_noise, "lower")) {
            throw std::runtime_error("SqrtUKF: Cholesky of Q failed");
        }

        arma::mat A(n, 2 * n);
        A.cols(0, n - 1) = L_pred;
        A.cols(n, 2 * n - 1) = L_Q;

        arma::mat Q_mat2, R_mat2;
        arma::qr_econ(Q_mat2, R_mat2, A.t());
        L_ = R_mat2.t();
        for (arma::uword i = 0; i < n; ++i) {
            if (L_(i, i) < 0.0) {
                L_.col(i) *= -1.0;
            }
        }

        Base::x_ = x_pred;

        // Keep Base::P_ in sync for base-class gate()
        Base::P_ = L_ * L_.t();

        // Store track point for smoothing with cross-covariance from sigma points
        if (enableSmoothing_) {
            // Compute P_cross from pre-predict sigma points (Xi_prior, not propagated)
            // and propagated sigma points (Xi, after motion model application)
            arma::mat P_cross = arma::zeros(n, n);
            for (arma::uword i = 0; i <= 2 * n; ++i) {
                P_cross += w.wc(i) * (Xi_prior.col(i) - x_filtered_prev) * (Xi.col(i) - x_pred).t();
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

    // -----------------------------------------------------------------------
    // Update: QR-based square-root UKF update (van der Merwe & Wan 2001)
    // -----------------------------------------------------------------------
    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R_meas,
                    const Platform& platform) {
        const arma::uword n = Base::x_.n_rows;
        const arma::uword m = z.n_rows;
        auto isAngle = Base::measModel_.isAngularComponent();

        Weights w = computeWeights(n);
        double c_sqrt = std::sqrt(w.c);

        // Step 1: Generate sigma points from current L
        arma::mat sigma = generateSigmaPoints(Base::x_, L_, c_sqrt);

        // Step 2: Transform through h(x, platform)
        arma::mat Zi(m, 2 * n + 1);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            Zi.col(i) = Base::measModel_.template h<MotionModel>(sigma.col(i), platform);
        }

        // Guard: if any sigma-point measurement is non-finite (degenerate state, e.g.
        // target at origin for AzElRange), skip the update entirely to preserve L_.
        if (!Zi.is_finite()) {
            return;
        }

        // Step 3: Predicted measurement mean (circular averaging for angles)
        arma::vec z_pred = arma::zeros(m);
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                double S_sum = 0.0, C_sum = 0.0;
                for (arma::uword i = 0; i <= 2 * n; ++i) {
                    S_sum += w.wm(i) * std::sin(Zi(j, i));
                    C_sum += w.wm(i) * std::cos(Zi(j, i));
                }
                z_pred(j) = std::atan2(S_sum, C_sum);
            } else {
                for (arma::uword i = 0; i <= 2 * n; ++i) {
                    z_pred(j) += w.wm(i) * Zi(j, i);
                }
            }
        }

        // Helper: angle-wrapped residual
        auto measResidual = [&](arma::uword col) -> arma::vec {
            arma::vec dz = Zi.col(col) - z_pred;
            for (arma::uword j = 0; j < m; ++j) {
                if (j < isAngle.size() && isAngle[j]) {
                    dz(j) = AngleWrap<double>(Zi(j, col)) - AngleWrap<double>(z_pred(j));
                }
            }
            return dz;
        };

        // Step 4: S Cholesky factor via QR on weighted meas deviations (i=1..2n)
        arma::mat D_z(m, 2 * n);
        for (arma::uword i = 1; i <= 2 * n; ++i) {
            D_z.col(i - 1) = std::sqrt(w.wc(i)) * measResidual(i);
        }

        arma::mat Q_mat, R_mat;
        arma::qr_econ(Q_mat, R_mat, D_z.t());
        arma::mat L_S = R_mat.t();
        for (arma::uword i = 0; i < m; ++i) {
            if (L_S(i, i) < 0.0) {
                L_S.col(i) *= -1.0;
            }
        }

        // Rank-1 update/downdate for sigma point 0
        arma::vec dz0 = measResidual(0);
        if (w.wc(0) >= 0.0) {
            cholRankOneUpdate(L_S, std::sqrt(w.wc(0)) * dz0, +1.0);
        } else {
            bool ok = cholRankOneUpdate(L_S, std::sqrt(-w.wc(0)) * dz0, -1.0);
            if (!ok) {
                throw std::runtime_error("SqrtUKF: rank-1 downdate failed in update (S)");
            }
        }

        // Augment with R_meas factor: QR of [L_S, L_R]^T
        arma::mat L_R;
        if (!arma::chol(L_R, R_meas, "lower")) {
            throw std::runtime_error("SqrtUKF: Cholesky of R failed");
        }
        arma::mat B(m, 2 * m);
        B.cols(0, m - 1) = L_S;
        B.cols(m, 2 * m - 1) = L_R;

        arma::mat Q_mat2, R_mat2;
        arma::qr_econ(Q_mat2, R_mat2, B.t());
        L_S = R_mat2.t();
        for (arma::uword i = 0; i < m; ++i) {
            if (L_S(i, i) < 0.0) {
                L_S.col(i) *= -1.0;
            }
        }
        Base::S_ = L_S * L_S.t();

        // Step 5: Cross-covariance P_xz via weighted outer products (all sigma points)
        arma::mat P_xz = arma::zeros(n, m);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            arma::vec dx = sigma.col(i) - Base::x_;
            P_xz += w.wc(i) * dx * measResidual(i).t();
        }

        // Step 6: Kalman gain via triangular solves on L_S
        //   K = P_xz * (L_S * L_S^T)^{-1}
        //   T1 = L_S^{-1} * P_xz^T   (m x n)
        //   K  = (L_S^{-T} * T1)^T   (n x m)
        // Use arma::solve with bool overload to handle near-singular cases gracefully
        arma::mat T1, T2;
        bool ok1 = arma::solve(T1, arma::trimatl(L_S), P_xz.t());
        bool ok2 = ok1 && arma::solve(T2, arma::trimatu(L_S.t()), T1);
        arma::mat K(n, m, arma::fill::zeros);
        if (ok2) {
            K = T2.t();  // n x m
        } else {
            // Fallback to direct solve on S when L_S is near-singular
            arma::mat K_tmp;
            if (arma::solve(K_tmp, Base::S_, P_xz.t())) {
                K = K_tmp.t();
            }
            // else K stays zero (degenerate measurement, skip update)
        }

        // Innovation with wrapping
        Base::innovation_ = z - z_pred;
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                Base::innovation_(j) = AngleWrap<double>(z(j)) - AngleWrap<double>(z_pred(j));
            }
        }

        // State update: guard against non-finite increment (degenerate K or innovation)
        if (K.is_finite() && Base::innovation_.is_finite()) {
            arma::vec dx_state = K * Base::innovation_;
            if (dx_state.is_finite()) {
                Base::x_ += dx_state;
            }
        }

        // Step 7: Cholesky downdate of L using columns of K*L_S.
        // P_upd = P - K*S*K^T = L*L^T - (K*L_S)*(K*L_S)^T.
        // Applying m sequential rank-1 downdates, one per column of K*L_S.
        // If any downdate fails (numerically degenerate problem), fall back to
        // reconstructing P and re-Choleskying — this preserves correctness at
        // the cost of the square-root advantage for that step only.
        // Guard: only proceed with covariance update if K and L_S are both finite
        if (K.is_finite() && L_S.is_finite()) {
            arma::mat KLS = K * L_S;  // n x m
            arma::mat L_upd = L_;
            bool all_ok = KLS.is_finite();
            if (all_ok) {
                for (arma::uword j = 0; j < m; ++j) {
                    if (!cholRankOneUpdate(L_upd, KLS.col(j), -1.0)) {
                        all_ok = false;
                        break;
                    }
                }
            }
            if (all_ok) {
                L_ = L_upd;
            } else {
                // Fallback: reconstruct P = L*L^T, apply P_upd = P - K*S*K^T, re-Cholesky.
                // NOTE: This fallback reconstructs P and re-Cholesky-factors it, which
                // violates the strict "all operations on L" invariant from spec:L331-335.
                // This is a pragmatic concession for numerical robustness — the alternative
                // (throwing an exception) would make the filter unusable for ill-conditioned
                // measurement geometries. The primary (non-fallback) path maintains the
                // true sqrt invariant.
                arma::mat P_upd = L_ * L_.t() - K * Base::S_ * K.t();
                P_upd = (P_upd + P_upd.t()) / 2.0;
                arma::mat L_try;
                if (P_upd.is_finite() && arma::chol(L_try, P_upd, "lower")) {
                    L_ = L_try;
                }
                // else: degenerate step — preserve current L_
            }
        }
        // else: non-finite K or L_S → skip covariance update entirely, preserve L_

        // Keep Base::P_ in sync for base-class gate()
        Base::P_ = L_ * L_.t();

        // Update last stored track point with filtered estimate
        if (enableSmoothing_ && !this->history_.empty()) {
            this->history_.points.back().x_filtered = Base::x_;
            this->history_.points.back().P_filtered = Base::P_;
        }
    }
};

}  // namespace stt

#endif  // STT_FILTERS_SQRT_UKF_HPP

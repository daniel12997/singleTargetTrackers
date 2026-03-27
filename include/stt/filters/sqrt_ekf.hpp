#ifndef STT_FILTERS_SQRT_EKF_HPP
#define STT_FILTERS_SQRT_EKF_HPP

// Square-Root Extended Kalman Filter (spec:L331-335).
//
// Extended Kalman filter that operates on the Cholesky factor L of covariance
// (P = L*L^T) rather than P directly. Guarantees positive semi-definiteness
// at every step via QR-based predict and Joseph-form QR update.
//
// TRUE square-root implementation: P = L*L^T is NEVER formed and then
// re-Choleskied. The entire predict/update operates on L directly.
//
// Predict (QR-based, same as SqrtKF):
//   Form A = [F*L, L_Q]  (n x 2n). QR of A^T → L_pred = R^T.
//
// Update (Joseph-form QR):
//   S factor: QR of [H*L, L_R]^T → L_S = R^T.
//   K = L*L^T*H^T * (L_S * L_S^T)^{-1}  via two triangular solves.
//   L_updated: QR of [(I-K*H)*L, K*L_R]^T → L_upd = R^T.
//
// API matches EKF exactly (spec:L335).
// getCovarianceCholesky() returns L directly (spec:L335).
//
// References:
//   Maybeck (1979) "Stochastic Models, Estimation, and Control" Ch. 6 (spec:L1078)
//   Bar-Shalom, Li & Kirubarajan (2001) (spec:L1054)
//   Bierman & Thornton (1977) "Numerical Comparison of Kalman Filter Algorithms"

#include <stt/filters/filter_base.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>
#include <cmath>
#include <stdexcept>

namespace stt {

// SqrtEKFParams inherits from MotionModel to surface motion model params
template <typename MotionModel>
struct SqrtEKFParams : public MotionModel {
    double refLat = 0.0;
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class SqrtEKF
    : public FilterBase<SqrtEKF<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    static_assert(!is_considered_state<PlatformPolicy>::value,
        "ConsideredState is only valid with SchmidtKF (spec:L329)");

    using Base = FilterBase<SqrtEKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit SqrtEKF(const SqrtEKFParams<MotionModel>& params)
        : enableSmoothing_(params.enableSmoothing) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);
    }

    // Set state and covariance — decompose P into Cholesky factor L
    void setState(const arma::vec& x, const arma::mat& P) {
        Base::x_ = x;
        Base::initialized_ = true;
        if (!arma::chol(L_, P, "lower")) {
            throw std::runtime_error("SqrtEKF::setState: Cholesky of P failed");
        }
        // Base::P_ used only by base-class gate(); reconstruct on demand
        Base::P_ = L_ * L_.t();
    }

    // Get covariance Cholesky factor L where P = L*L^T (spec:L335)
    const arma::mat& getCovarianceCholesky() const { return L_; }

    // getCovariance() reconstructs from L — no dual source of truth
    arma::mat getCovariance() const {
        return L_ * L_.t();
    }

private:
    arma::mat L_; // Lower-triangular Cholesky factor: P = L * L^T
    bool enableSmoothing_ = false;

    // -----------------------------------------------------------------------
    // Predict: QR-based Cholesky propagation (nonlinear f, linear Cholesky update)
    // -----------------------------------------------------------------------
    // Algorithm:
    //   x_pred = f(x, dt)
    //   F = df/dx (Jacobian)
    //   L_Q = chol(Q, "lower")
    //   A = [F*L, L_Q]  (n x 2n)
    //   [~, R] = qr(A^T)  →  L_pred = R^T  (n x n lower triangular)
    // -----------------------------------------------------------------------
    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        const arma::uword n = Base::x_.n_rows;

        // Store pre-predict state for smoothing
        arma::vec x_filtered_prev = Base::x_;
        arma::mat P_filtered_prev = Base::P_;

        // Nonlinear state propagation
        arma::mat F = Base::motionModel_.F(Base::x_, dt);
        Base::x_ = Base::motionModel_.f(Base::x_, dt);

        arma::mat Q = Base::motionModel_.Q(dt);

        arma::mat L_Q;
        if (!arma::chol(L_Q, Q, "lower")) {
            throw std::runtime_error("SqrtEKF: Cholesky of Q failed");
        }

        // Form n x 2n compound matrix A = [F*L, L_Q]
        arma::mat A(n, 2 * n);
        A.cols(0, n - 1) = F * L_;
        A.cols(n, 2 * n - 1) = L_Q;

        // QR of A^T (2n x n, tall) → R is n x n upper triangular
        arma::mat Q_mat, R_mat;
        arma::qr_econ(Q_mat, R_mat, A.t());

        // L_pred = R^T, ensure positive diagonal
        L_ = R_mat.t();
        for (arma::uword i = 0; i < n; ++i) {
            if (L_(i, i) < 0.0) {
                L_.col(i) *= -1.0;
            }
        }

        // Keep Base::P_ in sync for base-class gate() method
        Base::P_ = L_ * L_.t();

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

    // -----------------------------------------------------------------------
    // Update: Joseph-form QR update (no P reconstruction)
    // -----------------------------------------------------------------------
    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R_meas,
                    const Platform& platform) {
        const arma::uword n = Base::x_.n_rows;
        const arma::uword m = z.n_rows;

        // Jacobian and predicted measurement
        arma::mat H = Base::measModel_.template H<MotionModel>(Base::x_, platform);
        arma::vec z_pred = Base::measModel_.template h<MotionModel>(Base::x_, platform);

        // Innovation with angle wrapping
        Base::innovation_ = z - z_pred;
        auto isAngle = Base::measModel_.isAngularComponent();
        for (size_t i = 0; i < isAngle.size(); ++i) {
            if (isAngle[i]) {
                Base::innovation_(static_cast<arma::uword>(i)) =
                    AngleWrap<double>(z(static_cast<arma::uword>(i))) -
                    AngleWrap<double>(z_pred(static_cast<arma::uword>(i)));
            }
        }

        // Cholesky factor of R_meas
        arma::mat L_R;
        if (!arma::chol(L_R, R_meas, "lower")) {
            throw std::runtime_error("SqrtEKF: Cholesky of R failed");
        }

        // S Cholesky factor L_S: QR of [H*L, L_R]^T  (m x (n+m) → (n+m) x m)
        arma::mat HL = H * L_;  // m x n
        arma::mat C(m, n + m);
        C.cols(0, n - 1) = HL;
        C.cols(n, n + m - 1) = L_R;

        arma::mat Q_mat2, R_mat2;
        arma::qr_econ(Q_mat2, R_mat2, C.t());

        arma::mat L_S = R_mat2.t();  // m x m lower triangular
        for (arma::uword i = 0; i < m; ++i) {
            if (L_S(i, i) < 0.0) {
                L_S.col(i) *= -1.0;
            }
        }
        Base::S_ = L_S * L_S.t();

        // Kalman gain: K = L*L^T*H^T * (L_S * L_S^T)^{-1}
        // Computed via triangular solves (no explicit matrix inversion):
        //   V = L * (L^T * H^T)   [n x m]  = P * H^T
        //   T = L_S^{-1} * V^T    [m x n]
        //   K = (L_S^{-T} * T)^T  [n x m]
        arma::mat V = L_ * (L_.t() * H.t());                        // n x m
        arma::mat T1 = arma::solve(arma::trimatl(L_S), V.t());      // m x n
        arma::mat K = arma::solve(arma::trimatu(L_S.t()), T1).t();  // n x m

        // State update
        Base::x_ += K * Base::innovation_;

        // Joseph-form QR update of L:
        // D = [(I-K*H)*L, K*L_R]  (n x (n+m))
        // QR of D^T ((n+m) x n, tall) → L_updated = R^T
        arma::mat I_KH = arma::eye(n, n) - K * H;
        arma::mat D(n, n + m);
        D.cols(0, n - 1) = I_KH * L_;
        D.cols(n, n + m - 1) = K * L_R;

        arma::mat Q_mat3, R_mat3;
        arma::qr_econ(Q_mat3, R_mat3, D.t());

        L_ = R_mat3.t();
        for (arma::uword i = 0; i < n; ++i) {
            if (L_(i, i) < 0.0) {
                L_.col(i) *= -1.0;
            }
        }

        // Keep Base::P_ in sync for base-class gate() method
        Base::P_ = L_ * L_.t();

        // Update last stored track point with filtered estimate
        if (enableSmoothing_ && !this->history_.empty()) {
            this->history_.points.back().x_filtered = Base::x_;
            this->history_.points.back().P_filtered = Base::P_;
        }
    }
};

}  // namespace stt

#endif  // STT_FILTERS_SQRT_EKF_HPP

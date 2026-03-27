#ifndef STT_FILTERS_SQRT_KALMAN_FILTER_HPP
#define STT_FILTERS_SQRT_KALMAN_FILTER_HPP

// Square-Root Kalman Filter (spec:L331-335).
//
// Maintains Cholesky factor L of covariance (P = L*L^T) for guaranteed
// positive-definiteness and improved numerical stability.
//
// TRUE square-root implementation: all predict and update operations work
// directly on L — P = L*L^T is never formed and then re-Choleskied.
//
// Predict (QR-based):
//   Form compound (2n x n) matrix [F*L; L_Q] where L_Q = chol(Q, "lower").
//   QR decompose its transpose (n x 2n). The R factor (n x n upper triangular)
//   satisfies R^T * R = F*L*L^T*F^T + Q = P_pred. So L_pred = R^T (lower).
//
// Update (Joseph-form QR):
//   Innovation covariance factor: QR of [(H*L)^T; L_R^T]^T gives L_S.
//   K = L*L^T*H^T * solve(S, I) = (L * (L^T*H^T)) * solve(S, I).
//   L_updated via QR of [(I-K*H)*L, K*L_R]^T (Joseph-form factor).
//
// getCovarianceCholesky() returns L directly (spec:L335).
// getCovariance() reconstructs P = L*L^T on demand.
//
// References:
//   Maybeck (1979) "Stochastic Models, Estimation, and Control" Ch. 6 (spec:L1078)
//   Golub & Van Loan (1996) "Matrix Computations"
//   Bierman (1977) "Factorization Methods for Discrete Sequential Estimation"

#include <stt/filters/filter_base.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>
#include <stdexcept>

namespace stt {

// SqrtKFParams inherits from MotionModel to allow direct q assignment
template <typename MotionModel>
struct SqrtKFParams : public MotionModel {
    double refLat = 0.0;
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class SqrtKF
    : public FilterBase<SqrtKF<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    static_assert(!is_considered_state<PlatformPolicy>::value,
        "ConsideredState is only valid with SchmidtKF (spec:L329)");

    using Base = FilterBase<SqrtKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit SqrtKF(const SqrtKFParams<MotionModel>& params)
        : Base(static_cast<const MotionModel&>(params), MeasurementModel()),
          enableSmoothing_(params.enableSmoothing) {}

    // Set state and covariance — decompose P into Cholesky factor L
    void setState(const arma::vec& x, const arma::mat& P) {
        this->x_ = x;
        this->initialized_ = true;

        // Compute Cholesky factor L from P (only Cholesky is needed)
        if (!arma::chol(L_, P, "lower")) {
            throw std::runtime_error("SqrtKF::setState: Cholesky of P failed — P must be positive definite");
        }
        // Base::P_ used only to satisfy getCovariance() — reconstruct on demand
        this->P_ = L_ * L_.t();
    }

    // Get the Cholesky factor L directly (spec:L335)
    const arma::mat& getCovarianceCholesky() const {
        return L_;
    }

    // Override getCovariance to reconstruct from L
    arma::mat getCovariance() const {
        return L_ * L_.t();
    }

private:
    arma::mat L_; // Lower-triangular Cholesky factor: P = L * L^T
    bool enableSmoothing_ = false;

    // -----------------------------------------------------------------------
    // Predict: QR-based propagation of Cholesky factor (no P reconstruction)
    // -----------------------------------------------------------------------
    // Algorithm:
    //   L_Q = chol(Q, "lower")
    //   Form A = [F*L | L_Q]  (n x 2n)
    //   [~, R] = qr(A.t())    → R is 2n x n upper triangular; we only need first n rows
    //   L_pred = R(0:n-1, :).t()   → n x n lower triangular
    // -----------------------------------------------------------------------
    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        const arma::uword n = this->x_.n_rows;

        // Store pre-predict state for smoothing
        arma::vec x_filtered_prev = this->x_;
        arma::mat P_filtered_prev = this->P_;

        arma::mat F = this->motionModel_.F(this->x_, dt);
        arma::mat Q = this->motionModel_.Q(dt);

        // Predict state
        this->x_ = F * this->x_;

        // Cholesky factor of Q
        arma::mat L_Q;
        if (!arma::chol(L_Q, Q, "lower")) {
            throw std::runtime_error("SqrtKF: Cholesky of Q failed — Q must be positive definite (Cholesky requires strict PD)");
        }

        // Form n x 2n compound matrix A = [F*L, L_Q]
        arma::mat A(n, 2 * n);
        A.cols(0, n - 1) = F * L_;
        A.cols(n, 2 * n - 1) = L_Q;

        // QR of A^T (2n x n) → get n x n upper triangular R factor
        arma::mat Q_mat, R_mat;
        arma::qr_econ(Q_mat, R_mat, A.t());

        // R_mat is n x n upper triangular; L_pred = R_mat^T (lower triangular)
        // Ensure positive diagonal (convention for lower Cholesky)
        L_ = R_mat.t();
        for (arma::uword i = 0; i < n; ++i) {
            if (L_(i, i) < 0.0) {
                L_.col(i) *= -1.0;
            }
        }
        Base::P_ = L_ * L_.t();  // Keep Base::P_ in sync for gate()

        // Store track point for smoothing
        if (enableSmoothing_) {
            TrackPoint pt;
            pt.timestamp = 0.0;
            pt.x_filtered = x_filtered_prev;
            pt.P_filtered = P_filtered_prev;
            pt.x_predicted = this->x_;
            pt.P_predicted = Base::P_;
            pt.F = F;
            pt.hasJacobian = true;
            this->history_.push_back(pt);
        }
    }

    // -----------------------------------------------------------------------
    // Update: Joseph-form QR update of Cholesky factor (no P reconstruction)
    // -----------------------------------------------------------------------
    // Algorithm (Maybeck Ch.6 / Bierman):
    //   1. Compute H, z_pred, innovation
    //   2. L_S factor: QR of [(H*L)^T; L_R^T]  → L_S = R_block^T  (m x m)
    //   3. Kalman gain: K = L*L^T*H^T * S^{-1}
    //      Computed as: K = (L * (L^T * H^T)) * solve(L_S^T, solve(L_S, I))
    //      But more efficiently: solve in two triangular steps.
    //   4. L_updated via QR of [(I-K*H)*L, K*L_R]^T → L_updated = R^T
    // -----------------------------------------------------------------------
    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R_meas,
                    const Platform& platform) {
        const arma::uword n = this->x_.n_rows;
        const arma::uword m = z.n_rows;

        arma::mat H = this->measModel_.template H<MotionModel>(this->x_, platform);
        arma::vec z_pred = this->measModel_.template h<MotionModel>(this->x_, platform);

        // Innovation with angle wrapping
        this->innovation_ = z - z_pred;
        auto isAngle = this->measModel_.isAngularComponent();
        for (size_t i = 0; i < isAngle.size(); ++i) {
            if (isAngle[i]) {
                this->innovation_(static_cast<arma::uword>(i)) =
                    AngleWrap<double>(z(static_cast<arma::uword>(i))) -
                    AngleWrap<double>(z_pred(static_cast<arma::uword>(i)));
            }
        }

        // Step 1: Cholesky factor of R_meas
        arma::mat L_R;
        if (!arma::chol(L_R, R_meas, "lower")) {
            throw std::runtime_error("SqrtKF: Cholesky of R failed — R must be positive definite");
        }

        // Step 2: Compute S Cholesky factor L_S via QR of [H*L, L_R]^T
        // Form m x (n+m) matrix C = [H*L, L_R], QR of C^T (tall: (n+m) x m)
        // R factor is m x m upper triangular; L_S = R^T (lower triangular)
        arma::mat HL = H * L_;  // m x n
        arma::mat C(m, n + m);
        C.cols(0, n - 1) = HL;       // m x n
        C.cols(n, n + m - 1) = L_R;  // m x m

        arma::mat Q_mat2, R_mat2;
        arma::qr_econ(Q_mat2, R_mat2, C.t());

        // R_mat2 is m x m upper triangular; L_S = R_mat2^T
        arma::mat L_S = R_mat2.t();
        for (arma::uword i = 0; i < m; ++i) {
            if (L_S(i, i) < 0.0) {
                L_S.col(i) *= -1.0;
            }
        }
        // S = L_S * L_S^T (for innovation covariance storage)
        this->S_ = L_S * L_S.t();

        // Step 3: Kalman gain K = P*H^T * S^{-1} = L*L^T*H^T * (L_S*L_S^T)^{-1}
        // Solve L_S * (L_S^T * K^T) = H*L*L^T efficiently via back-substitution:
        //   W = L^T * H^T  (n x m)
        //   V = L * W      (n x m)  = P * H^T
        //   Solve L_S * T = V^T  → T = L_S^{-1} * V^T
        //   Solve L_S^T * K^T = T → K = (L_S^{-T} * T)^T
        arma::mat V = L_ * (L_.t() * H.t());  // n x m = P*H^T
        // K = V * S^{-1} = V * (L_S * L_S^T)^{-1}
        // Use two triangular solves
        arma::mat T1 = arma::solve(arma::trimatl(L_S), V.t());   // m x n
        arma::mat K = arma::solve(arma::trimatu(L_S.t()), T1).t(); // n x m

        // State update
        this->x_ += K * this->innovation_;

        // Step 4: Joseph-form QR update of L
        // L_updated: QR of [(I-K*H)*L, K*L_R]^T
        arma::mat I_KH = arma::eye(n, n) - K * H;
        arma::mat D(n, n + m);
        D.cols(0, n - 1) = I_KH * L_;   // n x n
        D.cols(n, n + m - 1) = K * L_R; // n x m

        arma::mat Q_mat3, R_mat3;
        arma::qr_econ(Q_mat3, R_mat3, D.t());

        L_ = R_mat3.t();
        for (arma::uword i = 0; i < n; ++i) {
            if (L_(i, i) < 0.0) {
                L_.col(i) *= -1.0;
            }
        }
        Base::P_ = L_ * L_.t();  // Keep Base::P_ in sync for gate()

        // Update last stored track point with filtered estimate
        if (enableSmoothing_ && !this->history_.empty()) {
            this->history_.points.back().x_filtered = this->x_;
            this->history_.points.back().P_filtered = Base::P_;
        }
    }
};

}  // namespace stt

#endif  // STT_FILTERS_SQRT_KALMAN_FILTER_HPP

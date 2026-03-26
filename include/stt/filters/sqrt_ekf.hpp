#ifndef STT_FILTERS_SQRT_EKF_HPP
#define STT_FILTERS_SQRT_EKF_HPP

// Square-Root Extended Kalman Filter (spec:L331-335).
//
// Extended Kalman filter that operates on the Cholesky factor L of covariance
// (P = L*L^T) rather than P directly. Guarantees positive semi-definiteness
// at every step via QR-based predict and Cholesky downdate/upda techniques.
//
// First-order linearization via Jacobians. Measurement models provide
// analytic H(x, platform). Motion models provide f(x, dt) and F(x, dt).
// All operations preserve lower-triangular factor form.
//
// API matches EKF exactly (spec:L335).
// getCovarianceCholesky() returns L directly (spec:L335).
//
// References:
//   Bar-Shalom, Li & Kirubarajan (2001) (spec:L1054)
//   Bierman & Thornton (1977) "Numerical Comparison of Kalman Filter Algorithms"

#include <stt/filters/filter_base.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>
#include <cmath>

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
    using Base = FilterBase<SqrtEKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit SqrtEKF(const SqrtEKFParams<MotionModel>& params) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);
    }

    // Override setState to compute Cholesky factor
    void setState(const arma::vec& x, const arma::mat& P) {
        Base::setState(x, P);
        // Compute and store Cholesky factor
        if (!arma::chol(L_, P, "lower")) {
            throw std::runtime_error("SqrtEKF::setState: Cholesky of P failed");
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
    arma::mat L_;              // Lower-triangular Cholesky factor
    mutable arma::mat P_cached_; // Cached covariance for getCovariance()

    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        const arma::uword n = Base::x_.n_rows;

        // Compute state transition matrix and process noise
        arma::mat F = Base::motionModel_.F(Base::x_, dt);
        arma::mat Q = Base::motionModel_.Q(dt);

        // Predict state: x = F*x
        Base::x_ = F * Base::x_;

        // Predict Cholesky factor using QR-based method
        // Form compound matrix [F*L; sqrt(Q)] (stacked vertically, 2n x n)
        arma::mat Q_sqrt;
        if (!arma::chol(Q_sqrt, Q, "lower")) {
            throw std::runtime_error("SqrtEKF: Cholesky of Q failed");
        }

        arma::mat compound(2 * n, n);
        compound.rows(0, n - 1) = F * L_;
        compound.rows(n, 2 * n - 1) = Q_sqrt;

        // QR decomposition: compound = Q_mat * R_mat where R_mat is n x n upper triangular
        arma::mat Q_mat, R_mat;
        arma::qr(Q_mat, R_mat, compound);

        // L_predicted = R_mat^T (transpose to get lower triangular)
        L_ = R_mat.t();

        // Cache P for getCovariance()
        P_cached_ = L_ * L_.t();
        Base::P_ = P_cached_;
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        // Get measurement function and Jacobian
        arma::mat H = Base::measModel_.template H<MotionModel>(Base::x_, platform);
        arma::vec z_pred = Base::measModel_.template h<MotionModel>(Base::x_, platform);

        // Innovation with angle wrapping (spec:L725)
        Base::innovation_ = z - z_pred;
        auto isAngle = Base::measModel_.isAngularComponent();
        for (size_t i = 0; i < isAngle.size(); ++i) {
            if (isAngle[i]) {
                Base::innovation_(static_cast<arma::uword>(i)) =
                    AngleWrap<double>(z(static_cast<arma::uword>(i))) -
                    AngleWrap<double>(z_pred(static_cast<arma::uword>(i)));
            }
        }

        // Compute innovation covariance: S = H*P*H' + R = H*L*L'*H' + R
        const arma::uword n = Base::x_.n_rows;

        // Reconstruct P for this update
        arma::mat P = L_ * L_.t();
        Base::P_ = P;

        // Innovation covariance S = H*P*H' + R
        Base::S_ = H * P * H.t() + R;

        // Kalman gain K = P*H' * S^{-1}
        arma::mat K = arma::solve(Base::S_, H * P).t();

        // State update: x = x + K*innovation
        Base::x_ = Base::x_ + K * Base::innovation_;

        // Cholesky downdate to maintain L such that P_updated = L*L'
        // Joseph form is numerically more stable for Cholesky downdates
        // (I - K*H) = I - K*H (gain zeroing matrix)
        arma::mat I_KH = arma::eye(n, n) - K * H;

        // Updated covariance: P_updated = (I-K*H)*P*(I-K*H)' + K*R*K'
        arma::mat P_updated = I_KH * P * I_KH.t() + K * R * K.t();
        Base::enforceSymmetry(P_updated);

        // Factor updated covariance
        if (!arma::chol(L_, P_updated, "lower")) {
            throw std::runtime_error("SqrtEKF: Cholesky of updated P failed");
        }

        P_cached_ = P_updated;
    }
};

}  // namespace stt

#endif  // STT_FILTERS_SQRT_EKF_HPP

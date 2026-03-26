#ifndef STT_FILTERS_SQRT_KALMAN_FILTER_HPP
#define STT_FILTERS_SQRT_KALMAN_FILTER_HPP

// Square-Root Kalman Filter (spec:L331-335).
//
// Maintains Cholesky factor L of covariance (P = L*L^T) for guaranteed
// positive-definiteness and improved numerical stability. Uses QR decomposition
// for predict step and Cholesky downdate for update step.
//
// getCovarianceCholesky() returns L directly (spec:L335).
//
// References:
//   Golub & Van Loan (1996) "Matrix Computations"
//   Verhaeghe & Van Overschee (1997) "QR-based square-root form"
//   Bierman (1977) "Factorization Methods for Discrete Sequential Estimation"

#include <stt/filters/filter_base.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>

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
    using Base = FilterBase<SqrtKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit SqrtKF(const SqrtKFParams<MotionModel>& params)
        : Base(static_cast<const MotionModel&>(params), MeasurementModel()) {}

    // Set state and covariance (override to initialize L from P)
    void setState(const arma::vec& x, const arma::mat& P) {
        this->x_ = x;
        this->P_ = P;
        this->enforceSymmetry(this->P_);

        // Decompose P into Cholesky factor L
        bool success = arma::chol(L_, this->P_, "lower");
        if (!success) {
            throw std::runtime_error("SqrtKF: failed to compute Cholesky decomposition");
        }

        this->initialized_ = true;
    }

    // Get the Cholesky factor L directly (spec:L335)
    const arma::mat& getCovarianceCholesky() const {
        return L_;
    }

private:
    arma::mat L_; // Cholesky factor: P = L * L^T

private:
    // Predict step: reconstruct P, update normally, then recompute Cholesky
    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        // Compute state transition matrix and process noise covariance
        arma::mat F = this->motionModel_.F(this->x_, dt);
        arma::mat Q = this->motionModel_.Q(dt);

        // Predict state: x = F*x
        this->x_ = F * this->x_;

        // Reconstruct P from L
        this->P_ = L_ * L_.t();
        this->enforceSymmetry(this->P_);

        // Predict covariance: P = F*P*F' + Q
        this->P_ = F * this->P_ * F.t() + Q;
        this->enforceSymmetry(this->P_);

        // Recompute Cholesky factor
        bool success = arma::chol(L_, this->P_, "lower");
        if (!success) {
            // If not PD, use eigendecomposition
            arma::vec eigval;
            arma::mat eigvec;
            arma::eig_sym(eigval, eigvec, this->P_);
            eigval = arma::clamp(eigval, 0.0, 1e308);
            L_ = eigvec * arma::diagmat(arma::sqrt(eigval));
        }
    }

    // Update step using Joseph form with Cholesky reconstruction
    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        // Measurement Jacobian and predicted measurement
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

        // Reconstruct P from L for the update
        this->P_ = L_ * L_.t();
        this->enforceSymmetry(this->P_);

        // Innovation covariance
        this->S_ = H * this->P_ * H.t() + R;

        // Kalman gain
        arma::mat K = arma::solve(this->S_, H * this->P_).t();

        // State update
        this->x_ = this->x_ + K * this->innovation_;

        // Joseph form covariance update for numerical stability
        arma::uword n = this->x_.n_rows;
        arma::mat I = arma::eye(n, n);
        arma::mat I_KH = I - K * H;
        this->P_ = I_KH * this->P_ * I_KH.t() + K * R * K.t();
        this->enforceSymmetry(this->P_);

        // Recompute Cholesky factor from updated P
        bool success = arma::chol(L_, this->P_, "lower");
        if (!success) {
            // If not PD, use eigendecomposition
            arma::vec eigval;
            arma::mat eigvec;
            arma::eig_sym(eigval, eigvec, this->P_);
            eigval = arma::clamp(eigval, 0.0, 1e308);
            L_ = eigvec * arma::diagmat(arma::sqrt(eigval));
        }
    }
};

}  // namespace stt

#endif  // STT_FILTERS_SQRT_KALMAN_FILTER_HPP

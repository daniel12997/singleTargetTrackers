#ifndef STT_FILTERS_FILTER_BASE_HPP
#define STT_FILTERS_FILTER_BASE_HPP

// FilterBase — CRTP base class for Kalman-like filters.
//
// Provides state management, predict/update interface, innovation statistics,
// and gating. Delegates core predict/update operations to Derived via CRTP.
//
// Template parameters:
//   Derived       — concrete filter class
//   MotionModel   — process model with f(), F(), Q()
//   MeasurementModel — measurement model with h(), H(), Jp()
//   PlatformPolicy   — platform type (default NonePlatform)
//
// References:
//   Kalman (1960) "A New Approach to Linear Filtering and Prediction Problems" (spec:L1052)
//   Bar-Shalom, Li & Kirubarajan (2001) "Estimation with Applications" (spec:L1054)

#include <stt/platform/none_platform.hpp>
#include <stt/platform/truth_platform.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <stt/models/motion/state_traits.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

template <typename Derived, typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class FilterBase {
public:
    // State dimension and measurement dimension
    static constexpr int kStateDim = state_traits<MotionModel>::kStateDim;
    static constexpr int kMeasDim = MeasurementModel::kMeasDim;

    // Move semantics: move-only class
    FilterBase(FilterBase&&) = default;
    FilterBase& operator=(FilterBase&&) = default;

    // Deleted copy semantics
    FilterBase(const FilterBase&) = delete;
    FilterBase& operator=(const FilterBase&) = delete;

    ~FilterBase() = default;

    // Set state and covariance
    void setState(const arma::vec& x, const arma::mat& P) {
        x_ = x;
        P_ = P;
        enforceSymmetry(P_);
    }

    // Get state estimate
    const arma::vec& getState() const { return x_; }

    // Get state estimate covariance
    const arma::mat& getCovariance() const { return P_; }

    // Get innovation from last update (zero if no update yet)
    const arma::vec& getInnovation() const { return innovation_; }

    // Get innovation covariance from last update
    const arma::mat& getInnovationCovariance() const { return S_; }

    // Get innovation distance (Mahalanobis distance squared) from last update
    double getInnovationDistance() const {
        if (innovation_.n_rows == 0) return 0.0;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
        arma::mat S_inv = arma::inv_sympd(S_);
#pragma GCC diagnostic pop
        return arma::as_scalar(innovation_.t() * S_inv * innovation_);
    }

    // Predict with default platform (NonePlatform)
    void predict(double dt) {
        static_cast<Derived*>(this)->predictImpl(dt, PlatformPolicy{});
    }

    // Predict with specified platform
    template <typename Platform>
    void predict(double dt, const Platform& platform) {
        static_cast<Derived*>(this)->predictImpl(dt, platform);
    }

    // Update with specified platform
    template <typename Platform>
    void update(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        static_cast<Derived*>(this)->updateImpl(z, R, platform);
    }

    // Update with default platform (TruthPlatform at origin)
    void update(const arma::vec& z, const arma::mat& R) {
        TruthPlatform platform({0.0, 0.0, 0.0});
        static_cast<Derived*>(this)->updateImpl(z, R, platform);
    }

    // Gate measurement: returns d² (Mahalanobis distance squared)
    template <typename Platform>
    double gate(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        arma::mat H = measModel_.template H<MotionModel>(x_, platform);
        arma::vec z_pred = measModel_.template h<MotionModel>(x_, platform);
        arma::vec innov = z - z_pred;
        auto isAngle = measModel_.isAngularComponent();
        for (size_t i = 0; i < isAngle.size(); ++i) {
            if (isAngle[i]) {
                innov(i) = AngleWrap<double>(z(i)) - AngleWrap<double>(z_pred(i));
            }
        }
        arma::mat S = H * P_ * H.t() + R;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
        arma::mat S_inv = arma::inv_sympd(S);
#pragma GCC diagnostic pop
        return arma::as_scalar(innov.t() * S_inv * innov);
    }

    // Gated update: calls updateImpl only if measurement passes gate
    template <typename Platform>
    bool gatedUpdate(const arma::vec& z, const arma::mat& R,
                     const Platform& platform, double threshold) {
        double d2 = gate(z, R, platform);
        if (d2 < threshold) {
            static_cast<Derived*>(this)->updateImpl(z, R, platform);
            return true;
        }
        return false;
    }

protected:
    arma::vec x_;          // State estimate
    arma::mat P_;          // State covariance
    arma::vec innovation_; // Innovation from last update
    arma::mat S_;          // Innovation covariance from last update
    bool initialized_ = false;

    MotionModel motionModel_;
    MeasurementModel measModel_;

    // Protected default constructor
    FilterBase() : innovation_(arma::zeros(kMeasDim)), S_(arma::zeros(kMeasDim, kMeasDim)) {}

    // Constructor for Derived classes
    FilterBase(const MotionModel& motion_model, const MeasurementModel& meas_model)
        : innovation_(arma::zeros(kMeasDim)), S_(arma::zeros(kMeasDim, kMeasDim)),
          motionModel_(motion_model), measModel_(meas_model) {}

    // Enforce symmetry: P_ = (P_ + P_.t()) / 2
    void enforceSymmetry(arma::mat& P) {
        P = (P + P.t()) / 2.0;
    }
};

}  // namespace stt

#endif  // STT_FILTERS_FILTER_BASE_HPP

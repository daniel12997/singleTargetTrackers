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
//   Bar-Shalom, Li & Kirubarajan (2001) (spec:L1054)

#include <stt/platform/none_platform.hpp>
#include <stt/platform/truth_platform.hpp>
#include <stt/utils/angle_wrap.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

template <typename Derived, typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class FilterBase {
public:
    FilterBase() = delete;

    // Move semantics: move-only class
    FilterBase(FilterBase&&) = default;
    FilterBase& operator=(FilterBase&&) = default;

    // Deleted copy semantics
    FilterBase(const FilterBase&) = delete;
    FilterBase& operator=(const FilterBase&) = delete;

    virtual ~FilterBase() = default;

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
        if (innovation_.is_empty() || S_.is_empty()) {
            return 0.0;
        }
        arma::mat S_inv = arma::inv_sympd(S_);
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

    // Gate measurement: returns true if innovation distance <= threshold²
    template <typename Platform>
    bool gate(const arma::vec& z, const arma::mat& R, const Platform& platform,
              double threshold) {
        // Compute innovation for gating
        arma::vec z_pred = measModel_.template h<MotionModel>(x_, platform);
        arma::vec innov = z - z_pred;

        // Wrap angular components
        auto isAngular = measModel_.isAngularComponent();
        for (size_t i = 0; i < innov.n_rows && i < isAngular.size(); ++i) {
            if (isAngular[i]) {
                innov(i) = AngleWrap<double>(innov(i)) - AngleWrap<double>(0.0);
            }
        }

        // Compute innovation covariance
        arma::mat H = measModel_.template H<MotionModel>(x_, platform);
        arma::mat S = H * P_ * H.t() + R;

        // Compute Mahalanobis distance squared
        arma::mat S_inv = arma::inv_sympd(S);
        double d2 = arma::as_scalar(innov.t() * S_inv * innov);

        return d2 <= (threshold * threshold);
    }

    // Gated update: calls updateImpl only if measurement passes gate
    template <typename Platform>
    bool gatedUpdate(const arma::vec& z, const arma::mat& R, const Platform& platform,
                     double threshold) {
        if (!gate(z, R, platform, threshold)) {
            return false;
        }
        static_cast<Derived*>(this)->updateImpl(z, R, platform);
        return true;
    }

protected:
    arma::vec x_;          // State estimate
    arma::mat P_;          // State covariance
    arma::vec innovation_; // Innovation from last update
    arma::mat S_;          // Innovation covariance from last update

    MotionModel motionModel_;
    MeasurementModel measModel_;

    // Constructor for Derived classes
    FilterBase(const MotionModel& motion_model, const MeasurementModel& meas_model)
        : motionModel_(motion_model), measModel_(meas_model) {}

    // Enforce symmetry: P_ = (P_ + P_.t()) / 2
    void enforceSymmetry(arma::mat& P) {
        P = (P + P.t()) / 2.0;
    }
};

}  // namespace stt

#endif  // STT_FILTERS_FILTER_BASE_HPP

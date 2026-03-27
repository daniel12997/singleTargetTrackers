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
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/covariance_platform.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <stt/models/motion/state_traits.hpp>
#include <stt/smoothers/track_history.hpp>
#include <typeinfo>
#include <string>
#ifdef __GNUG__
#include <cxxabi.h>
#endif

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

// Forward declaration of PDAF wrapper
template <typename BaseFilter>
class PDAF;

template <typename Derived, typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class FilterBase {
public:
    // State dimension and measurement dimension
    static constexpr int kStateDim = state_traits<MotionModel>::kStateDim;
    static constexpr int kMeasDim = MeasurementModel::kMeasDim;

    // Friend declarations for wrapper classes
    // (Using template<> to allow any PDAF instantiation)
    template <typename>
    friend class PDAF;

    // Mutual exclusivity check
    static_assert(!(is_augmented_state<PlatformPolicy>::value && is_considered_state<PlatformPolicy>::value),
        "AugmentedState and ConsideredState are mutually exclusive (spec:L329)");

    // AngleSpaceState + AugmentedState<6> is not supported (spec:L756)
    static_assert(!(state_traits<MotionModel>::kIsAngleSpace
                    && is_augmented_state<PlatformPolicy>::value
                    && augmented_state_dim<PlatformPolicy>::value == 6),
        "AngleSpaceState + AugmentedState<6> is not supported (spec:L756)");

    // NOTE: spec:L47 requires static_assert preventing CovariancePlatform<AugmentedState>
    // with NonePlatform trackers. In C++11, the Platform type is deduced at the call site
    // and cannot be constrained against PlatformPolicy at class level. Users must ensure
    // platform type matches the filter's policy. A C++17 if-constexpr or C++20 concepts
    // solution would enable proper enforcement.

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
        initialized_ = true;
        // For IMM motion models, distribute common state to sub-models
        initSubModelsIfIMM(x, P, is_imm<MotionModel>{});
    }

    // Get state estimate (target-only for AugmentedState, full state otherwise)
    arma::vec getState() const {
        return getStateImpl(is_augmented_state<PlatformPolicy>{});
    }

    // Get state estimate covariance (target-only for AugmentedState, full covariance otherwise)
    arma::mat getCovariance() const {
        return getCovarianceImpl(is_augmented_state<PlatformPolicy>{});
    }

    // Get sensor state (only for AugmentedState)
    arma::vec getSensorState() const {
        return getSensorStateImpl(is_augmented_state<PlatformPolicy>{});
    }

    // Get sensor covariance (only for AugmentedState)
    arma::mat getSensorCovariance() const {
        return getSensorCovarianceImpl(is_augmented_state<PlatformPolicy>{});
    }

    // Get innovation from last update (zero if no update yet)
    const arma::vec& getInnovation() const { return innovation_; }

    // Get innovation covariance from last update
    const arma::mat& getInnovationCovariance() const { return S_; }

    // Get innovation distance (Mahalanobis distance squared) from last update
    double getInnovationDistance() const {
        if (innovation_.n_rows == 0) return 0.0;
        arma::vec d = arma::solve(S_, innovation_);
        return arma::dot(innovation_, d);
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
        return arma::dot(innov, arma::solve(S, innov));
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

    // Get model probabilities (for IMM motion models only)
    arma::vec getModelProbabilities() const {
        return getModelProbabilitiesImpl(is_imm<MotionModel>{});
    }

    // Get track history for smoothing (spec:L462-465)
    // Returns empty when enableSmoothing=false
    // Forces deep copy of all history points to avoid Armadillo copy-on-write issues
    TrackHistory getTrackHistory() const {
        TrackHistory copy;
        copy.points.reserve(history_.points.size());
        for (const auto& pt : history_.points) {
            TrackPoint deep_pt;
            deep_pt.timestamp = pt.timestamp;
            // Force deep copies of Armadillo matrices/vectors by using + 0.0
            // This forces evaluation and breaks Armadillo's copy-on-write semantics
            deep_pt.x_filtered = pt.x_filtered + 0.0;
            deep_pt.P_filtered = pt.P_filtered + 0.0;
            deep_pt.x_predicted = pt.x_predicted + 0.0;
            deep_pt.P_predicted = pt.P_predicted + 0.0;
            deep_pt.F = pt.F + 0.0;
            deep_pt.P_cross = pt.P_cross + 0.0;
            deep_pt.hasJacobian = pt.hasJacobian;
            deep_pt.hasCrossCovariance = pt.hasCrossCovariance;
            copy.push_back(deep_pt);
        }
        return copy;
    }

    // Describe the configuration: filter type and parameters (spec:L844-852)
    std::string describeConfig() const {
        std::string result;

        // Get filter type name using typeid
        std::string filterName = typeid(Derived).name();
        // Demangle if available (GCC/Clang)
        #ifdef __GNUG__
        int status;
        char* demangled = abi::__cxa_demangle(filterName.c_str(), nullptr, nullptr, &status);
        if (status == 0) {
            filterName = std::string(demangled);
            free(demangled);
        }
        #endif

        result = filterName;

        // Add key parameters
        if (initialized_) {
            result += " initialized=true";
        } else {
            result += " initialized=false";
        }

        result += " stateSize=" + std::to_string(x_.n_rows);
        result += " measSize=" + std::to_string(innovation_.n_rows);
        result += " traceP=" + std::to_string(arma::trace(P_));

        return result;
    }

protected:
    arma::vec x_;          // State estimate
    arma::mat P_;          // State covariance
    arma::vec innovation_; // Innovation from last update
    arma::mat S_;          // Innovation covariance from last update
    bool initialized_ = false;

    TrackHistory history_;  // Track history for smoothing (stored when enableSmoothing=true)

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

    // Helper: initSubModels for IMM motion models — distribute common state to sub-models
    // Protected so derived filters (EKF) can call it from their setState overrides
    void initSubModelsIfIMM(const arma::vec& x, const arma::mat& P, std::true_type) {
        motionModel_.initSubModels(x, P);
    }

    // Helper: initSubModels for non-IMM motion models — no-op
    void initSubModelsIfIMM(const arma::vec& /*x*/, const arma::mat& /*P*/, std::false_type) {}

private:
    // Helper: getModelProbabilities implementation for IMM motion models
    arma::vec getModelProbabilitiesImpl(std::true_type) const {
        return motionModel_.getModelProbabilities();
    }

    // Helper: getModelProbabilities implementation for non-IMM motion models (returns empty vector)
    arma::vec getModelProbabilitiesImpl(std::false_type) const {
        return arma::vec();  // Not an IMM; return empty vector
    }

    // Helper: getState implementation for AugmentedState (returns target-only portion)
    arma::vec getStateImpl(std::true_type) const {
        return x_.subvec(0, kStateDim - 1);
    }

    // Helper: getState implementation for non-AugmentedState and ConsideredState (returns full state)
    arma::vec getStateImpl(std::false_type) const {
        return x_;
    }

    // Helper: getCovariance implementation for AugmentedState (returns target-only portion)
    arma::mat getCovarianceImpl(std::true_type) const {
        return P_.submat(0, 0, kStateDim - 1, kStateDim - 1);
    }

    // Helper: getCovariance implementation for non-AugmentedState and ConsideredState (returns full covariance)
    arma::mat getCovarianceImpl(std::false_type) const {
        return P_;
    }

    // Helper: getSensorState implementation for AugmentedState
    arma::vec getSensorStateImpl(std::true_type) const {
        const int augDim = PlatformPolicy::kAugDim;
        return x_.subvec(kStateDim, kStateDim + augDim - 1);
    }

    // Helper: getSensorState implementation for non-AugmentedState (returns empty vector)
    arma::vec getSensorStateImpl(std::false_type) const {
        return arma::vec();
    }

    // Helper: getSensorCovariance implementation for AugmentedState
    arma::mat getSensorCovarianceImpl(std::true_type) const {
        const arma::uword n = kStateDim;
        const arma::uword total = P_.n_rows;
        if (total <= n) return arma::mat();
        return P_.submat(n, n, total-1, total-1);
    }

    // Helper: getSensorCovariance implementation for non-AugmentedState (returns empty matrix)
    arma::mat getSensorCovarianceImpl(std::false_type) const {
        return arma::mat();
    }
};

}  // namespace stt

#endif  // STT_FILTERS_FILTER_BASE_HPP

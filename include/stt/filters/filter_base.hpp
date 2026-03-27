#ifndef STT_FILTERS_FILTER_BASE_HPP
#define STT_FILTERS_FILTER_BASE_HPP

// FilterBase — CRTP base class for Kalman-like filters.
//
// Provides state management, predict/update interface, innovation statistics,
// and gating. Delegates core predict/update operations to Derived via CRTP.
//
// All state/covariance members use fixed-size Armadillo types (arma::fixed)
// for zero heap allocation on the hot path. Dimensions are resolved at
// compile time via effective_dims<MotionModel, PlatformPolicy>.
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

#include <stt/types.hpp>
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
#include <memory>
#include <array>
#ifdef __GNUG__
#include <cxxabi.h>
#include <cstdlib>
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
    // -----------------------------------------------------------------------
    // Compile-time dimension constants
    // -----------------------------------------------------------------------

    // Effective state dimension (includes augmentation if applicable)
    static constexpr arma::uword N =
        effective_dims<MotionModel, PlatformPolicy>::N;

    // Measurement dimension
    static constexpr arma::uword Nz =
        static_cast<arma::uword>(MeasurementModel::kMeasDim);

    // Target-only dimension (for getState() extraction when augmented)
    static constexpr arma::uword N_target =
        static_cast<arma::uword>(state_traits<MotionModel>::kStateDim);

    // Legacy aliases for downstream compatibility during transition
    static constexpr int kStateDim = state_traits<MotionModel>::kStateDim;
    static constexpr int kMeasDim = MeasurementModel::kMeasDim;

    // Friend declarations for wrapper classes
    template <typename>
    friend class PDAF;

    // Mutual exclusivity check
    static_assert(!(is_augmented_state<PlatformPolicy>::value
                     && is_considered_state<PlatformPolicy>::value),
        "AugmentedState and ConsideredState are mutually exclusive (spec:L329)");

    // AngleSpaceState + AugmentedState<6> is not supported (spec:L756)
    static_assert(!(state_traits<MotionModel>::kIsAngleSpace
                    && is_augmented_state<PlatformPolicy>::value
                    && augmented_state_dim<PlatformPolicy>::value == 6),
        "AngleSpaceState + AugmentedState<6> is not supported (spec:L756)");

    // Move semantics: move-only class
    FilterBase(FilterBase&&) = default;
    FilterBase& operator=(FilterBase&&) = default;

    // Deleted copy semantics
    FilterBase(const FilterBase&) = delete;
    FilterBase& operator=(const FilterBase&) = delete;

    ~FilterBase() = default;

    // -----------------------------------------------------------------------
    // State access
    // -----------------------------------------------------------------------

    // Set state and covariance.
    // Accepts the full effective state (N), including augmentation portion.
    void setState(const StateVec<N>& x, const StateMat<N>& P) {
        x_ = x;
        P_ = P;
        enforceSymmetry(P_);
        initialized_ = true;
        // For IMM motion models, distribute common state to sub-models
        // Convert fixed -> dynamic for legacy IMM interface
        arma::vec x_dyn(x.memptr(), N);
        arma::mat P_dyn(P.memptr(), N, N);
        initSubModelsIfIMM(x_dyn, P_dyn, is_imm<MotionModel>{});
    }

    // Get state estimate (target-only for AugmentedState, full state otherwise).
    // Returns by value — for non-augmented case N == N_target, so the subvec
    // is a copy of the entire vector. For augmented, extracts target portion.
    StateVec<N_target> getState() const {
        StateVec<N_target> result;
        result = x_.subvec(0, N_target - 1);
        return result;
    }

    // Get full state including augmented portion — zero-copy const ref.
    const StateVec<N>& getFullState() const { return x_; }

    // Get state covariance (full effective covariance, including augmentation).
    const StateMat<N>& getCovariance() const { return P_; }

    // Get target-only covariance (extracts top-left N_target x N_target block).
    StateMat<N_target> getTargetCovariance() const {
        StateMat<N_target> result;
        result = P_.submat(0, 0, N_target - 1, N_target - 1);
        return result;
    }

    // Get sensor state (only meaningful for AugmentedState)
    arma::vec getSensorState() const {
        return getSensorStateImpl(is_augmented_state<PlatformPolicy>{});
    }

    // Get sensor covariance (only meaningful for AugmentedState)
    arma::mat getSensorCovariance() const {
        return getSensorCovarianceImpl(is_augmented_state<PlatformPolicy>{});
    }

    // -----------------------------------------------------------------------
    // Innovation access — zero-copy const refs
    // -----------------------------------------------------------------------

    const MeasVec<Nz>& getInnovation() const { return innovation_; }
    const MeasMat<Nz>& getInnovationCovariance() const { return S_; }

    // Innovation distance (Mahalanobis distance squared) from last update.
    // Uses fixed types directly — arma::solve works with arma::fixed,
    // avoiding heap-allocated copies (fix: opus-1/opus-2 quality reviews).
    // GCC false-positive maybe-uninitialized for arma::fixed types at -O3.
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
    double getInnovationDistance() const {
        MeasVec<Nz> d = arma::solve(S_, innovation_);
        return arma::dot(innovation_, d);
    }
    #pragma GCC diagnostic pop

    // -----------------------------------------------------------------------
    // Predict
    // -----------------------------------------------------------------------

    // Predict with default platform (NonePlatform)
    void predict(double dt) {
        currentTime_ += dt;
        static_cast<Derived*>(this)->predictImpl(dt, PlatformPolicy{});
    }

    // Predict with specified platform
    template <typename Platform>
    void predict(double dt, const Platform& platform) {
        currentTime_ += dt;
        static_cast<Derived*>(this)->predictImpl(dt, platform);
    }

    // -----------------------------------------------------------------------
    // Update — platform required (no platform-less overload)
    // -----------------------------------------------------------------------

    template <typename Platform>
    void update(const MeasVec<Nz>& z, const MeasMat<Nz>& R,
                const Platform& platform) {
        static_cast<Derived*>(this)->updateImpl(z, R, platform);
    }

    // -----------------------------------------------------------------------
    // Gating
    // -----------------------------------------------------------------------

    // Gate measurement: returns d^2 (Mahalanobis distance squared).
    // Uses P_ and R directly — Armadillo handles fixed x dynamic products
    // without heap-allocated copies (fix: opus-2 spec review).
    template <typename Platform>
    double gate(const MeasVec<Nz>& z, const MeasMat<Nz>& R,
                const Platform& platform) {
        auto H = measModel_.template H<MotionModel>(x_, platform);
        MeasVec<Nz> z_pred = measModel_.template h<MotionModel>(x_, platform);
        MeasVec<Nz> innov = z - z_pred;
        wrapInnovation(innov, z, z_pred);

        MeasMat<Nz> S = H * P_ * H.t() + R;
        return arma::dot(innov, arma::solve(S, innov));
    }

    // Gated update: calls updateImpl only if measurement passes gate
    template <typename Platform>
    bool gatedUpdate(const MeasVec<Nz>& z, const MeasMat<Nz>& R,
                     const Platform& platform, double threshold) {
        double d2 = gate(z, R, platform);
        if (d2 < threshold) {
            static_cast<Derived*>(this)->updateImpl(z, R, platform);
            return true;
        }
        return false;
    }

    // -----------------------------------------------------------------------
    // Model probabilities (IMM only)
    // -----------------------------------------------------------------------

    arma::vec getModelProbabilities() const {
        return getModelProbabilitiesImpl(is_imm<MotionModel>{});
    }

    // -----------------------------------------------------------------------
    // Track history for smoothing
    // -----------------------------------------------------------------------

    // Returns deep copy of all history points.
    // Uses memptr constructors for explicit deep copy — the documented way
    // to break Armadillo COW semantics (fix: multiple quality reviews).
    TrackHistory getTrackHistory() const {
        TrackHistory copy;
        copy.points.reserve(history_.points.size());
        for (const auto& pt : history_.points) {
            TrackPoint deep_pt;
            deep_pt.timestamp = pt.timestamp;
            // Force deep copies via memptr constructors to break Armadillo COW
            deep_pt.x_filtered = arma::vec(pt.x_filtered.memptr(), pt.x_filtered.n_elem);
            deep_pt.P_filtered = arma::mat(pt.P_filtered.memptr(), pt.P_filtered.n_rows, pt.P_filtered.n_cols);
            deep_pt.x_predicted = arma::vec(pt.x_predicted.memptr(), pt.x_predicted.n_elem);
            deep_pt.P_predicted = arma::mat(pt.P_predicted.memptr(), pt.P_predicted.n_rows, pt.P_predicted.n_cols);
            deep_pt.F = arma::mat(pt.F.memptr(), pt.F.n_rows, pt.F.n_cols);
            deep_pt.P_cross = arma::mat(pt.P_cross.memptr(), pt.P_cross.n_rows, pt.P_cross.n_cols);
            deep_pt.hasJacobian = pt.hasJacobian;
            deep_pt.hasCrossCovariance = pt.hasCrossCovariance;
            copy.push_back(deep_pt);
        }
        return copy;
    }

    // -----------------------------------------------------------------------
    // Configuration description
    // -----------------------------------------------------------------------

    std::string describeConfig() const {
        std::string result;

        std::string filterName = typeid(Derived).name();
        #ifdef __GNUG__
        int status;
        // Wrap in unique_ptr so free() is called even if std::string throws
        // (fix: sonnet-1 quality review — potential memory leak).
        std::unique_ptr<char, decltype(&free)> demangled_ptr(
            abi::__cxa_demangle(filterName.c_str(), nullptr, nullptr, &status),
            free);
        if (status == 0) {
            filterName = std::string(demangled_ptr.get());
        }
        #endif

        result = filterName;

        if (initialized_) {
            result += " initialized=true";
        } else {
            result += " initialized=false";
        }

        // N and Nz are compile-time constants; n_rows confirms
        result += " stateSize=" + std::to_string(x_.n_rows);
        result += " measSize=" + std::to_string(innovation_.n_rows);
        result += " traceP=" + std::to_string(arma::trace(P_));

        return result;
    }

protected:
    // -----------------------------------------------------------------------
    // Fixed-size state members — zero heap allocation
    // -----------------------------------------------------------------------
    StateVec<N> x_;             // State estimate
    StateMat<N> P_;             // State covariance
    MeasVec<Nz> innovation_;    // Innovation from last update
    MeasMat<Nz> S_;             // Innovation covariance from last update
    StateMat<N> I_N_;           // Identity matrix, set once in constructor
    bool initialized_ = false;
    double currentTime_ = 0.0;  // Incremented by dt in predict()

    // Smoothing support
    bool enableSmoothing_ = false;
    TrackHistory history_;      // std::vector — dynamic, single alloc OK

    MotionModel motionModel_;
    MeasurementModel measModel_;

    // -----------------------------------------------------------------------
    // Constructors
    // -----------------------------------------------------------------------

    FilterBase() {
        innovation_.zeros();
        S_.zeros();
        x_.zeros();
        P_.zeros();
        I_N_.eye();
    }

    FilterBase(const MotionModel& motion_model, const MeasurementModel& meas_model)
        : motionModel_(motion_model), measModel_(meas_model) {
        innovation_.zeros();
        S_.zeros();
        x_.zeros();
        P_.zeros();
        I_N_.eye();
    }

    // -----------------------------------------------------------------------
    // Helpers — extracted from per-filter duplication
    // -----------------------------------------------------------------------

    // Wrap angular innovation components in-place.
    // Replaces 15-20 duplicated angle-wrapping loops across all filters.
    //
    // CONTRACT: The caller must pre-fill innov = z - z_pred before calling.
    // This method only overwrites the angular components; non-angular
    // components remain as the caller set them (fix: opus-1 quality review).
    void wrapInnovation(MeasVec<Nz>& innov, const MeasVec<Nz>& z,
                        const MeasVec<Nz>& z_pred) {
        auto isAngle = measModel_.isAngularComponent();
        for (arma::uword i = 0; i < Nz; ++i) {
            if (isAngle[i]) {
                innov(i) = AngleWrap<double>(z(i)) - AngleWrap<double>(z_pred(i));
            }
        }
    }

    // Store a predict-phase track point for smoothing.
    // Converts fixed -> dynamic for type-erased TrackHistory storage.
    // FMat is either StateMat<N> (Jacobian F) or some cross-covariance matrix.
    template <typename FMat>
    void storePredictPoint(const StateVec<N>& x_pre, const StateMat<N>& P_pre,
                           const FMat& F_or_Pcross, bool isJacobian) {
        if (!enableSmoothing_) return;
        TrackPoint pt;
        pt.timestamp = currentTime_;
        // Convert fixed -> dynamic for type-erased storage
        pt.x_filtered = arma::vec(x_pre.memptr(), N);
        pt.P_filtered = arma::mat(P_pre.memptr(), N, N);
        pt.x_predicted = arma::vec(x_.memptr(), N);
        pt.P_predicted = arma::mat(P_.memptr(), N, N);
        if (isJacobian) {
            pt.F = arma::mat(F_or_Pcross.memptr(),
                             F_or_Pcross.n_rows, F_or_Pcross.n_cols);
            pt.hasJacobian = true;
        } else {
            pt.P_cross = arma::mat(F_or_Pcross.memptr(),
                                   F_or_Pcross.n_rows, F_or_Pcross.n_cols);
            pt.hasCrossCovariance = true;
        }
        history_.push_back(pt);
    }

    // Update the most recent track point with post-update filtered state.
    void storeUpdatePoint() {
        if (!enableSmoothing_ || history_.empty()) return;
        auto& pt = history_[history_.size() - 1];
        pt.x_filtered = arma::vec(x_.memptr(), N);
        pt.P_filtered = arma::mat(P_.memptr(), N, N);
        pt.timestamp = currentTime_;
    }

    // Enforce symmetry of a covariance matrix.
    // Uses averaging of both triangles: (P + P') / 2
    // This is more numerically correct than arma::symmatu/symmatl, which
    // copies one triangle to the other and discards floating-point drift
    // in the overwritten triangle. Averaging preserves information from both.
    void enforceSymmetry(StateMat<N>& P) {
        P = 0.5 * (P + P.t());
    }

    // -----------------------------------------------------------------------
    // IMM sub-model initialization dispatch
    // -----------------------------------------------------------------------

    void initSubModelsIfIMM(const arma::vec& x, const arma::mat& P,
                            std::true_type) {
        motionModel_.initSubModels(x, P);
    }

    void initSubModelsIfIMM(const arma::vec& /*x*/, const arma::mat& /*P*/,
                            std::false_type) {}

private:
    // -----------------------------------------------------------------------
    // Private implementation helpers
    // -----------------------------------------------------------------------

    arma::vec getModelProbabilitiesImpl(std::true_type) const {
        return motionModel_.getModelProbabilities();
    }

    arma::vec getModelProbabilitiesImpl(std::false_type) const {
        return arma::vec();
    }

    // Sensor state extraction (AugmentedState only)
    arma::vec getSensorStateImpl(std::true_type) const {
        const int augDim = PlatformPolicy::kAugDim;
        return arma::vec(x_.subvec(N_target, N_target +
                         static_cast<arma::uword>(augDim) - 1));
    }

    arma::vec getSensorStateImpl(std::false_type) const {
        return arma::vec();
    }

    // Sensor covariance extraction (AugmentedState only)
    arma::mat getSensorCovarianceImpl(std::true_type) const {
        return arma::mat(P_.submat(N_target, N_target, N - 1, N - 1));
    }

    arma::mat getSensorCovarianceImpl(std::false_type) const {
        return arma::mat();
    }
};

}  // namespace stt

#endif  // STT_FILTERS_FILTER_BASE_HPP

#ifndef STT_TYPES_HPP
#define STT_TYPES_HPP

// Fixed-size type aliases and compile-time dimension helpers.
//
// All non-type template parameters use arma::uword to match Armadillo's
// internal type and avoid implicit conversion warnings.
//
// effective_dims<MotionModel, PlatformPolicy>::N gives the effective state
// dimension including any AugmentedState expansion.

#include <stt/models/motion/state_traits.hpp>
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/none_platform.hpp>
#include <stt/platform/covariance_platform.hpp>
#include <stt/platform/considered_state.hpp>
#include <type_traits>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

// ---------------------------------------------------------------------------
// Fixed-size type aliases — zero heap allocation
// ---------------------------------------------------------------------------

template <arma::uword N>
using StateVec = arma::vec::fixed<N>;

template <arma::uword N>
using StateMat = arma::mat::fixed<N, N>;

template <arma::uword Nz>
using MeasVec = arma::vec::fixed<Nz>;

template <arma::uword Nz>
using MeasMat = arma::mat::fixed<Nz, Nz>;

template <arma::uword N, arma::uword Nz>
using GainMat = arma::mat::fixed<N, Nz>;

template <arma::uword Nz, arma::uword N>
using ObsMat = arma::mat::fixed<Nz, N>;

template <arma::uword R, arma::uword C>
using FixedMat = arma::mat::fixed<R, C>;

// ---------------------------------------------------------------------------
// effective_dims — compile-time effective state dimension
// ---------------------------------------------------------------------------
//
// Primary template: dimension is just the motion model's kStateDim.
// Applies to NonePlatform, TruthPlatform, ConsideredState, and
// CovariancePlatform<MeasNoiseProp>.
//
// Only AugmentedState<M> changes the effective dimension (adds M).
// CovariancePlatform<AugmentedState<M>> as a *PlatformPolicy* also triggers
// augmentation — handled via a dedicated specialization.

template <typename MotionModel, typename PlatformPolicy>
struct effective_dims {
    static constexpr arma::uword N =
        static_cast<arma::uword>(state_traits<MotionModel>::kStateDim);
};

// AugmentedState<M> directly as PlatformPolicy
template <typename MotionModel, int M>
struct effective_dims<MotionModel, AugmentedState<M>> {
    static constexpr arma::uword N =
        static_cast<arma::uword>(state_traits<MotionModel>::kStateDim) +
        static_cast<arma::uword>(M);
};

// CovariancePlatform<AugmentedState<M>> as PlatformPolicy —
// the augmentation still applies; the covariance wrapper doesn't remove it.
template <typename MotionModel, int M>
struct effective_dims<MotionModel, CovariancePlatform<AugmentedState<M>>> {
    static constexpr arma::uword N =
        static_cast<arma::uword>(state_traits<MotionModel>::kStateDim) +
        static_cast<arma::uword>(M);
};

// ---------------------------------------------------------------------------
// is_variable_measurement — trait to detect VariableMeasurement
// ---------------------------------------------------------------------------
// Specialized in variable_measurement.hpp. Filters use this to gate
// fixed vs dynamic code paths.

template <typename T>
struct is_variable_measurement : std::false_type {};

}  // namespace stt

#endif  // STT_TYPES_HPP

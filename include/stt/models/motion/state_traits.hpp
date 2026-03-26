#ifndef STT_MODELS_MOTION_STATE_TRAITS_HPP
#define STT_MODELS_MOTION_STATE_TRAITS_HPP

// state_traits<MotionModel> — compile-time trait bridging motion and measurement models.
//
// Each motion model specializes this trait with:
//   kStateDim        — total state dimension (spec:L108)
//   positionIndices() — indices of primary position triple (spec:L109)
//   velocity(x)      — extract/compute [vx, vy, vz] from state (spec:L110)
//   velocityJacobian(x) — 3×n Jacobian of velocity(x) (spec:L111)
//   kIsCartesianVelocity — true for CV/CA/Singer, false for CTRV/AngleSpaceState (spec:L112)
//   kIsAngleSpace    — true only for AngleSpaceState variants (spec:L113)
//   angularStateIndices() — indices of angular state components needing circular averaging (spec:L232)
//
// Reference: spec lines 104-117

// Required by motion model specializations (Stage 2+)
// Suppress Armadillo's internal conversion warnings
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop
#include <array>
#include <vector>
#include <type_traits>

namespace stt {

// Primary template — intentionally incomplete.
// Each motion model must provide a specialization.
template <typename MotionModel>
struct state_traits;

// Helper type trait to detect if a motion model is IMM
template <typename T>
struct is_imm : std::false_type {};

}  // namespace stt

#endif  // STT_MODELS_MOTION_STATE_TRAITS_HPP

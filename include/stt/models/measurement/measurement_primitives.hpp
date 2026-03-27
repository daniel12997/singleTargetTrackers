#ifndef STT_MODELS_MEASUREMENT_MEASUREMENT_PRIMITIVES_HPP
#define STT_MODELS_MEASUREMENT_MEASUREMENT_PRIMITIVES_HPP

// Measurement primitive functions for the four observables: Az, El, R, Rr.
//
// Each measurement model header composes these primitives to build its
// h(x, platform) and H(x, platform). All functions are templated on
// MotionModel (for state_traits access) and Frame (for coordinate conventions).
//
// Angle definitions (spec:L535):
//   NED: azimuth = atan2(east, north), elevation = atan2(-down, horizontal_range)
//   ENU: azimuth = atan2(north, east), elevation = atan2(up, horizontal_range)
//   ECEF: converted to local NED tangent plane at platform position
//
// Range rate (spec:L762-766):
//   h_rr = (v_target - v_platform) . (x_target - x_platform) / ||x_target - x_platform||
//
// References:
//   Blackman & Popoli (1999) (spec:L1120)
//   Crouse (2014) (spec:L1122)

#include <stt/models/motion/state_traits.hpp>
#include <stt/platform/truth_platform.hpp>
#include <stt/frames/ned.hpp>
#include <stt/frames/enu.hpp>
#include <stt/frames/ecef.hpp>
#include <stt/utils/angle_wrap.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

#include <cmath>

namespace stt {
namespace meas {

// IMPORTANT IMPLEMENTATION NOTES:
//
// 1. All primitive functions must be templated on BOTH MotionModel AND Platform
//    (not hardcoded to TruthPlatform). Both TruthPlatform and CovariancePlatform
//    have .position and .velocity fields.
//
// 2. FRAME DISPATCH (spec:L774-784): Measurement primitives dispatch on the Frame
//    tag type to handle different coordinate conventions:
//    - NED: az = atan2(east, north), el = atan2(-down, horizontal_range)
//    - ENU: az = atan2(north, east) (spec:L535 — counterclockwise from East)
//           el = atan2(up, horizontal_range)
//    - ECEF: Convert relative position to local NED tangent plane at platform
//            position (using ecefToNedRotation from transforms.hpp), then compute
//            NED observables. Jacobian includes the chain rule through the rotation.
//    - FSD<P>: Convert state from parent frame P to FSD using platform attitude
//              (heading, pitch, roll from platform object), then compute observables
//              in the FSD frame. State tracking remains in parent frame P.
//    - Sensor<P>: Convert from parent frame P -> FSD -> Sensor using platform
//                 attitude + mounting angles, then compute observables.
//
//    Frame dispatch is implemented via template specialization on the Frame tag
//    or via tag dispatch helpers (e.g., computeRelativeInFrame<Frame>()).
//    The explicit specializations below show the NED case. ENU, ECEF, FSD, and
//    Sensor frame implementations follow the same patterns with the appropriate
//    rotations applied before computing angles/range.
//
// 3. The generic template implementations below work for any Cartesian-state
//    motion model via state_traits.

// ── Helper: extract relative position and velocity ──
// All helpers are generic templates on MotionModel and Platform (C++11 valid).

// GCC false-positive: initializer-list construction of arma::vec3 (fixed<3>)
// triggers -Wmaybe-uninitialized at -O3 due to inlining heuristics.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
template <typename MotionModel, typename Platform>
inline arma::vec3 relativePosition(const arma::vec& x, const Platform& platform) {
    auto idx = state_traits<MotionModel>::positionIndices();
    arma::vec3 target_pos = {x(idx[0]), x(idx[1]), x(idx[2])};
    return target_pos - platform.position;
}
#pragma GCC diagnostic pop

template <typename MotionModel, typename Platform>
inline arma::vec3 relativeVelocity(const arma::vec& x, const Platform& platform) {
    arma::vec3 v_target = state_traits<MotionModel>::velocity(x);
    return v_target - platform.velocity;
}

// ── Azimuth ──

// Generic azimuth for NED frame with any Cartesian-state motion model
// NED: az = atan2(east, north) = atan2(dp.y, dp.x) where x=North, y=East
template <typename MotionModel, typename Platform>
inline double azimuthNED(const arma::vec& x, const Platform& platform) {
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    return std::atan2(dp(1), dp(0));  // atan2(east, north)
}

// Azimuth Jacobian row (1 × N) — fixed size
template <typename MotionModel, typename Platform>
inline arma::rowvec::fixed<static_cast<arma::uword>(state_traits<MotionModel>::kStateDim)>
azimuthJacobianNED(const arma::vec& x, const Platform& platform) {
    static constexpr arma::uword N =
        static_cast<arma::uword>(state_traits<MotionModel>::kStateDim);
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    const double dx = dp(0), dy = dp(1);
    const double r_horiz2 = dx * dx + dy * dy;
    auto idx = state_traits<MotionModel>::positionIndices();

    arma::rowvec::fixed<N> H;
    H.zeros();
    // d(atan2(y,x))/dx = -y/(x²+y²), d/dy = x/(x²+y²)
    H(idx[0]) = -dy / r_horiz2;  // d_az/d_px (north)
    H(idx[1]) = dx / r_horiz2;   // d_az/d_py (east)
    // H(idx[2]) = 0 (no dependence on down)
    return H;
}

// ── Elevation ──

// NED: el = atan2(-dz, sqrt(dx²+dy²))  (positive up, z is down in NED)
template <typename MotionModel, typename Platform>
inline double elevationNED(const arma::vec& x, const Platform& platform) {
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    double r_horiz = std::sqrt(dp(0) * dp(0) + dp(1) * dp(1));
    return std::atan2(-dp(2), r_horiz);  // -dz because NED z is down
}

// Elevation Jacobian row (1 × N) — fixed size
template <typename MotionModel, typename Platform>
inline arma::rowvec::fixed<static_cast<arma::uword>(state_traits<MotionModel>::kStateDim)>
elevationJacobianNED(const arma::vec& x, const Platform& platform) {
    static constexpr arma::uword N =
        static_cast<arma::uword>(state_traits<MotionModel>::kStateDim);
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    const double dx = dp(0), dy = dp(1), dz = dp(2);
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r_horiz = std::sqrt(dx * dx + dy * dy);
    auto idx = state_traits<MotionModel>::positionIndices();

    arma::rowvec::fixed<N> H;
    H.zeros();
    // el = atan2(-dz, r_horiz)
    // d_el/d_px = dz*dx / (r²*r_horiz)
    // d_el/d_py = dz*dy / (r²*r_horiz)
    // d_el/d_pz = -r_horiz / r²
    if (r_horiz > 1e-10) {
        H(idx[0]) = dz * dx / (r2 * r_horiz);   // Note: dz is positive-down in NED
        H(idx[1]) = dz * dy / (r2 * r_horiz);
        H(idx[2]) = -r_horiz / r2;
    }
    return H;
}

// ── Range ──

// Generic range for any Cartesian-state motion model
template <typename MotionModel, typename Frame, typename Platform>
inline double range(const arma::vec& x, const Platform& platform) {
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    return arma::norm(dp);
}

// Range Jacobian row (1 × N) — fixed size
template <typename MotionModel, typename Frame, typename Platform>
inline arma::rowvec::fixed<static_cast<arma::uword>(state_traits<MotionModel>::kStateDim)>
rangeJacobian(const arma::vec& x, const Platform& platform) {
    static constexpr arma::uword N =
        static_cast<arma::uword>(state_traits<MotionModel>::kStateDim);
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    const double r = arma::norm(dp);
    auto idx = state_traits<MotionModel>::positionIndices();

    arma::rowvec::fixed<N> H;
    H.zeros();
    if (r > 1e-10) {
        H(idx[0]) = dp(0) / r;
        H(idx[1]) = dp(1) / r;
        H(idx[2]) = dp(2) / r;
    }
    return H;
}

// ── Range Rate ──
// h_rr = (v_target - v_platform) . los  where los = (x_t - x_p) / ||x_t - x_p||
// (spec:L762-766)

template <typename MotionModel, typename Frame, typename Platform>
inline double rangeRate(const arma::vec& x, const Platform& platform) {
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    arma::vec3 dv = relativeVelocity<MotionModel>(x, platform);
    const double r = arma::norm(dp);
    if (r < 1e-10) return 0.0;
    return arma::dot(dv, dp) / r;
}

// Range Rate Jacobian row (1 × N) — fixed size
template <typename MotionModel, typename Frame, typename Platform>
inline arma::rowvec::fixed<static_cast<arma::uword>(state_traits<MotionModel>::kStateDim)>
rangeRateJacobian(const arma::vec& x, const Platform& platform) {
    static constexpr arma::uword N =
        static_cast<arma::uword>(state_traits<MotionModel>::kStateDim);
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    arma::vec3 dv = relativeVelocity<MotionModel>(x, platform);
    const double r = arma::norm(dp);
    auto posIdx = state_traits<MotionModel>::positionIndices();

    arma::rowvec::fixed<N> H;
    H.zeros();
    if (r < 1e-10) return H;

    const double rr = arma::dot(dv, dp) / r;
    arma::vec3 los = dp / r;

    // d(rr)/d(pos) = (dv - rr*los) / r  (for each position component)
    for (arma::uword i = 0; i < 3; ++i) {
        H(posIdx[i]) = (dv(i) - rr * los(i)) / r;
    }

    // d(rr)/d(vel) via chain rule through velocityJacobian
    arma::mat velJac = state_traits<MotionModel>::velocityJacobian(x);
    H += (los.t() * velJac);

    return H;
}

// Note: Angle wrapping for innovation is done INLINE in each filter's update method
// using AngleWrap<double>(z(i)) - AngleWrap<double>(z_pred(i)) (spec:L720-731).
// A helper wrapping a pre-computed difference is incorrect near ±pi boundaries.
// Do NOT use a wrapper on the raw innovation — always wrap the two angles separately.

}  // namespace meas
}  // namespace stt

#endif  // STT_MODELS_MEASUREMENT_MEASUREMENT_PRIMITIVES_HPP

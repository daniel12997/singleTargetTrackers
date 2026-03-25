# Stage 3: EKF & Nonlinear Measurement Models

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the Extended Kalman Filter, Iterated EKF, all 15 nonlinear measurement model subsets of {Az, El, R, Rr}, and the VariableMeasurement model. This is the most commonly used filter configuration.

**Architecture:** EKF uses first-order linearization via Jacobians (spec:L220-222). Each measurement model provides `h(x, platform)` and `H(x, platform)` mapping state to measurement space. All angular observables use angle wrapping in the innovation (spec:L720-731). IEKF re-linearizes at the updated state until convergence (spec:L240-260).

**Tech Stack:** C++11, Armadillo, Google Test

**Spec Reference:** `docs/superpowers/specs/2026-03-22-single-target-trackers-design.md`

**Depends on:** Stage 2 (Linear Baseline)

---

## File Structure

| File | Responsibility |
|------|---------------|
| `include/stt/filters/extended_kalman_filter.hpp` | EKF (spec:L220-222) |
| `include/stt/filters/iterated_ekf.hpp` | IEKF (spec:L240-260) |
| `include/stt/models/measurement/azimuth.hpp` | Az (1D) |
| `include/stt/models/measurement/elevation.hpp` | El (1D) |
| `include/stt/models/measurement/range.hpp` | R (1D) |
| `include/stt/models/measurement/range_rate.hpp` | Rr (1D) |
| `include/stt/models/measurement/azimuth_elevation.hpp` | Az+El (2D) |
| `include/stt/models/measurement/azimuth_range.hpp` | Az+R (2D) |
| `include/stt/models/measurement/azimuth_range_rate.hpp` | Az+Rr (2D) |
| `include/stt/models/measurement/elevation_range.hpp` | El+R (2D) |
| `include/stt/models/measurement/elevation_range_rate.hpp` | El+Rr (2D) |
| `include/stt/models/measurement/range_range_rate.hpp` | R+Rr (2D) |
| `include/stt/models/measurement/azimuth_elevation_range.hpp` | Az+El+R (3D) |
| `include/stt/models/measurement/azimuth_elevation_range_rate.hpp` | Az+El+Rr (3D) |
| `include/stt/models/measurement/azimuth_range_range_rate.hpp` | Az+R+Rr (3D) |
| `include/stt/models/measurement/elevation_range_range_rate.hpp` | El+R+Rr (3D) |
| `include/stt/models/measurement/azimuth_elevation_range_range_rate.hpp` | Az+El+R+Rr (4D) |
| `include/stt/models/measurement/variable_measurement.hpp` | Runtime-selectable subsets (spec:L675-718) |
| `tests/unit/test_ekf.cpp` | EKF unit tests |
| `tests/unit/test_iekf.cpp` | IEKF unit tests |

---

## Task 1: Measurement Model Primitives

**Files:**
- Create: `include/stt/models/measurement/measurement_primitives.hpp`

Before building the 15 measurement model headers, create shared primitive functions for the four observables (Az, El, R, Rr). Each measurement model header will compose these primitives. This avoids duplicating the `h()` and `H()` math across 15+ files.

The primitive functions compute per-observable `h_i(x, platform)` and `H_i(x, platform)` (the row of the Jacobian). All are templated on the motion model so they can use `state_traits` for state vector access.

- [ ] **Step 1: Write the failing test for primitives**

Add to `tests/unit/test_measurement_models.cpp`:

```cpp
// Add to existing test_measurement_models.cpp
#include <stt/models/measurement/measurement_primitives.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/platform/truth_platform.hpp>

using namespace stt;
using namespace stt::meas;

// Helper: numerical Jacobian for measurement functions
template <typename Func>
arma::mat numJac(Func f, const arma::vec& x, double eps = 1e-7) {
    arma::vec f0 = f(x);
    arma::mat J(f0.n_rows, x.n_rows);
    for (arma::uword i = 0; i < x.n_rows; ++i) {
        arma::vec xp = x, xm = x;
        xp(i) += eps;
        xm(i) -= eps;
        J.col(i) = (f(xp) - f(xm)) / (2.0 * eps);
    }
    return J;
}

TEST(MeasPrimitivesTest, AzimuthComputation) {
    // Target at [1000, 1000, 0], sensor at origin, NED frame
    // azimuth = atan2(east, north) = atan2(1000, 1000) = pi/4
    arma::vec x = {1000, 1000, 0, 0, 0, 0};
    TruthPlatform platform({0, 0, 0});
    double az = azimuthNED<ConstantVelocity3D<>>(x, platform);
    EXPECT_NEAR(az, M_PI / 4.0, 1e-10);
}

TEST(MeasPrimitivesTest, ElevationComputation) {
    // Target at [1000, 0, -500], sensor at origin, NED
    // In NED: down is positive z, so target is above (z=-500)
    // elevation = atan2(-(-500), 1000) = atan2(500, 1000)
    arma::vec x = {1000, 0, -500, 0, 0, 0};
    TruthPlatform platform({0, 0, 0});
    double el = elevationNED<ConstantVelocity3D<>>(x, platform);
    EXPECT_NEAR(el, std::atan2(500.0, 1000.0), 1e-10);
}

TEST(MeasPrimitivesTest, RangeComputation) {
    arma::vec x = {3000, 4000, 0, 0, 0, 0};
    TruthPlatform platform({0, 0, 0});
    double r = range<ConstantVelocity3D<>, NED>(x, platform);
    EXPECT_NEAR(r, 5000.0, 1e-10);
}

TEST(MeasPrimitivesTest, RangeRateComputation) {
    // Target moving directly away from sensor at 100 m/s (spec:L762-766)
    // h_rr = (v_target - v_platform) . (x_target - x_platform) / ||x - x_p||
    arma::vec x = {1000, 0, 0, 100, 0, 0};  // moving along x
    TruthPlatform platform({0, 0, 0});
    double rr = rangeRate<ConstantVelocity3D<>, NED>(x, platform);
    EXPECT_NEAR(rr, 100.0, 1e-10);
}

TEST(MeasPrimitivesTest, RangeRateWithMovingSensor) {
    // Target stationary, sensor moving toward it (spec:L762-766)
    arma::vec x = {1000, 0, 0, 0, 0, 0};
    TruthPlatform platform({0, 0, 0}, {50, 0, 0});  // sensor moving at 50 m/s toward target
    double rr = rangeRate<ConstantVelocity3D<>, NED>(x, platform);
    // Range rate = (v_target - v_platform) . los = (0 - 50) * 1 = -50
    EXPECT_NEAR(rr, -50.0, 1e-10);
}

TEST(MeasPrimitivesTest, AzimuthJacobianNumerical) {
    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0});
    arma::vec Hrow = azimuthJacobianNED<ConstantVelocity3D<>>(x, platform);

    auto f = [&](const arma::vec& xs) -> arma::vec {
        return {azimuthNED<ConstantVelocity3D<>>(xs, platform)};
    };
    arma::mat Jnum = numJac(f, x);
    EXPECT_NEAR(arma::norm(Hrow.t() - Jnum, "fro"), 0.0, 1e-4);
}

TEST(MeasPrimitivesTest, ElevationJacobianNumerical) {
    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0});
    arma::vec Hrow = elevationJacobianNED<ConstantVelocity3D<>>(x, platform);

    auto f = [&](const arma::vec& xs) -> arma::vec {
        return {elevationNED<ConstantVelocity3D<>>(xs, platform)};
    };
    arma::mat Jnum = numJac(f, x);
    EXPECT_NEAR(arma::norm(Hrow.t() - Jnum, "fro"), 0.0, 1e-4);
}

TEST(MeasPrimitivesTest, RangeJacobianNumerical) {
    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0});
    arma::vec Hrow = rangeJacobian<ConstantVelocity3D<>, NED>(x, platform);

    auto f = [&](const arma::vec& xs) -> arma::vec {
        return {range<ConstantVelocity3D<>, NED>(xs, platform)};
    };
    arma::mat Jnum = numJac(f, x);
    EXPECT_NEAR(arma::norm(Hrow.t() - Jnum, "fro"), 0.0, 1e-4);
}

TEST(MeasPrimitivesTest, RangeRateJacobianNumerical) {
    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0}, {5, -3, 1});
    arma::vec Hrow = rangeRateJacobian<ConstantVelocity3D<>, NED>(x, platform);

    auto f = [&](const arma::vec& xs) -> arma::vec {
        return {rangeRate<ConstantVelocity3D<>, NED>(xs, platform)};
    };
    arma::mat Jnum = numJac(f, x);
    EXPECT_NEAR(arma::norm(Hrow.t() - Jnum, "fro"), 0.0, 1e-3);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd build && cmake .. && cmake --build . --target test_measurement_models 2>&1 | head -20`
Expected: FAIL — `measurement_primitives.hpp` not found

- [ ] **Step 3: Write measurement primitives implementation**

```cpp
// include/stt/models/measurement/measurement_primitives.hpp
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
#include <armadillo>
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
// 3. The explicit specializations shown below for ConstantVelocity3D + NED are
//    illustrative — the actual implementation must use generic template parameters.

// ── Helper: extract relative position and velocity ──
// All helpers are generic templates on MotionModel and Platform (C++11 valid).

template <typename MotionModel, typename Platform>
inline arma::vec3 relativePosition(const arma::vec& x, const Platform& platform) {
    auto idx = state_traits<MotionModel>::positionIndices();
    arma::vec3 target_pos = {x(idx[0]), x(idx[1]), x(idx[2])};
    return target_pos - platform.position;
}

template <typename MotionModel, typename Platform>
inline arma::vec3 relativeVelocity(const arma::vec& x, const Platform& platform) {
    arma::vec3 v_target = state_traits<MotionModel>::velocity(x);
    return v_target - platform.velocity;
}

// ── Azimuth ──

// NED: az = atan2(east, north) = atan2(dy, dx)
// Generic for any MotionModel with Cartesian position at indices {0,1,2}
// ── Frame-dispatched azimuth ──
// Primary template dispatches on Frame tag. Each frame specialization
// applies the correct convention (spec:L535).

// NED: az = atan2(east, north) = atan2(dp.y, dp.x) where x=North, y=East
template <typename MotionModel, typename Frame, typename Platform>
inline double azimuth(const arma::vec& x, const Platform& platform);

template <typename MotionModel, typename Platform>
inline double azimuth_impl_ned(const arma::vec& x, const Platform& platform) {
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    return std::atan2(dp(1), dp(0));  // atan2(east, north)
}

// ENU: az = atan2(north, east) = atan2(dp.y, dp.x) where x=East, y=North (spec:L535)
template <typename MotionModel, typename Platform>
inline double azimuth_impl_enu(const arma::vec& x, const Platform& platform) {
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    return std::atan2(dp(1), dp(0));  // atan2(north, east) — same formula, different axis meanings
}

// ECEF: convert relative position to local NED tangent plane at platform, then NED azimuth
// FSD<P>: rotate from parent frame to body frame using platform attitude, then compute
// Sensor<P>: FSD + mounting angles
// (These use transforms from Stage 1's transforms.hpp)

// Tag dispatch: the primary template selects the right implementation based on Frame
// Implementation detail: use template specialization or overload on Frame tag.
// For the plan, we show the NED path; ENU/ECEF/FSD/Sensor follow the same pattern.

// Convenience alias used by NED-only tests (backward compatible):
template <typename MotionModel, typename Platform>
inline double azimuthNED(const arma::vec& x, const Platform& platform) {
    return azimuth_impl_ned<MotionModel>(x, platform);
}

// Azimuth Jacobian row (1 × n)
template <typename MotionModel, typename Frame>
inline arma::rowvec azimuthJacobian(const arma::vec& x, const TruthPlatform& platform);

template <>
inline arma::rowvec azimuthJacobianNED<ConstantVelocity3D<>>(const arma::vec& x, const TruthPlatform& platform) {
    arma::vec3 dp = relativePosition<ConstantVelocity3D>(x, platform);
    const double dx = dp(0), dy = dp(1);
    const double r_horiz2 = dx * dx + dy * dy;

    arma::rowvec H = arma::zeros<arma::rowvec>(state_traits<ConstantVelocity3D<>>::kStateDim);
    // d(atan2(y,x))/dx = -y/(x²+y²), d/dy = x/(x²+y²)
    H(0) = -dy / r_horiz2;  // d_az/d_px (north)
    H(1) = dx / r_horiz2;   // d_az/d_py (east)
    // H(2) = 0 (no dependence on down)
    return H;
}

// ── Elevation ──

// NED: el = atan2(-dz, sqrt(dx²+dy²))  (positive up, z is down in NED)
template <typename MotionModel, typename Frame>
inline double elevation(const arma::vec& x, const TruthPlatform& platform);

template <>
inline double elevationNED<ConstantVelocity3D<>>(const arma::vec& x, const TruthPlatform& platform) {
    arma::vec3 dp = relativePosition<ConstantVelocity3D>(x, platform);
    double r_horiz = std::sqrt(dp(0) * dp(0) + dp(1) * dp(1));
    return std::atan2(-dp(2), r_horiz);  // -dz because NED z is down
}

template <>
inline arma::rowvec elevationJacobianNED<ConstantVelocity3D<>>(const arma::vec& x, const TruthPlatform& platform) {
    arma::vec3 dp = relativePosition<ConstantVelocity3D>(x, platform);
    const double dx = dp(0), dy = dp(1), dz = dp(2);
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r_horiz = std::sqrt(dx * dx + dy * dy);
    const double r = std::sqrt(r2);

    arma::rowvec H = arma::zeros<arma::rowvec>(state_traits<ConstantVelocity3D<>>::kStateDim);
    // el = atan2(-dz, r_horiz)
    // d_el/d_px = dz*dx / (r²*r_horiz)
    // d_el/d_py = dz*dy / (r²*r_horiz)
    // d_el/d_pz = -r_horiz / r²
    if (r_horiz > 1e-10) {
        H(0) = dz * dx / (r2 * r_horiz);   // Note: dz is positive-down in NED
        H(1) = dz * dy / (r2 * r_horiz);
        H(2) = -r_horiz / r2;
    }
    return H;
}

// ── Range ──

template <typename MotionModel, typename Frame>
inline double range(const arma::vec& x, const TruthPlatform& platform) {
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    return arma::norm(dp);
}

template <typename MotionModel, typename Frame>
inline arma::rowvec rangeJacobian(const arma::vec& x, const TruthPlatform& platform) {
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    const double r = arma::norm(dp);
    auto idx = state_traits<MotionModel>::positionIndices();

    arma::rowvec H = arma::zeros<arma::rowvec>(state_traits<MotionModel>::kStateDim);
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

template <typename MotionModel, typename Frame>
inline double rangeRate(const arma::vec& x, const TruthPlatform& platform) {
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    arma::vec3 dv = relativeVelocity<MotionModel>(x, platform);
    const double r = arma::norm(dp);
    if (r < 1e-10) return 0.0;
    return arma::dot(dv, dp) / r;
}

template <typename MotionModel, typename Frame>
inline arma::rowvec rangeRateJacobian(const arma::vec& x, const TruthPlatform& platform) {
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    arma::vec3 dv = relativeVelocity<MotionModel>(x, platform);
    const double r = arma::norm(dp);
    auto posIdx = state_traits<MotionModel>::positionIndices();

    arma::rowvec H = arma::zeros<arma::rowvec>(state_traits<MotionModel>::kStateDim);
    if (r < 1e-10) return H;

    const double rr = arma::dot(dv, dp) / r;
    arma::vec3 los = dp / r;

    // d(rr)/d(pos) = (dv - rr*los) / r  (for each position component)
    for (arma::uword i = 0; i < 3; ++i) {
        H(posIdx[i]) = (dv(i) - rr * los(i)) / r;
    }

    // d(rr)/d(vel) = los  (for Cartesian velocity models)
    if (state_traits<MotionModel>::kIsCartesianVelocity) {
        // Velocity indices are posIdx + 3 for CV (6-state), posIdx + 3 for CA (9-state)
        arma::mat velJac = state_traits<MotionModel>::velocityJacobian(x);
        // d(rr)/d(state_vel_components) = los^T * velJac
        H += (los.t() * velJac);
    } else {
        // For non-Cartesian velocity (CTRV), use chain rule through velocityJacobian
        arma::mat velJac = state_traits<MotionModel>::velocityJacobian(x);
        H += (los.t() * velJac);
    }

    return H;
}

// Note: Angle wrapping for innovation is done INLINE in each filter's update method
// using AngleWrap<double>(z(i)) - AngleWrap<double>(z_pred(i)) (spec:L720-731).
// A helper wrapping a pre-computed difference is incorrect near ±pi boundaries.
// Do NOT use a wrapper on the raw innovation — always wrap the two angles separately.

}  // namespace meas
}  // namespace stt

#endif  // STT_MODELS_MEASUREMENT_MEASUREMENT_PRIMITIVES_HPP
```

**Note:** The template specializations above are for `ConstantVelocity3D + NED` only. When adding more motion models (CA, Singer, etc.) in Stage 4, additional specializations will be added — or, more practically, the primitives will be generalized to work with any Cartesian-state motion model by using `state_traits` throughout. The generic versions for all Cartesian models will be added in this step; the `ConstantVelocity3D`-specific specializations above are shown for clarity. The actual implementation should use `state_traits` generically:

Replace the per-model specializations with generic versions using `state_traits`:

```cpp
// Generic azimuth for NED frame with any Cartesian-state motion model
template <typename MotionModel>
inline double azimuthNED(const arma::vec& x, const TruthPlatform& platform) {
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    return std::atan2(dp(1), dp(0));
}

template <typename MotionModel>
inline arma::rowvec azimuthJacobianNED(const arma::vec& x, const TruthPlatform& platform) {
    arma::vec3 dp = relativePosition<MotionModel>(x, platform);
    const double dx = dp(0), dy = dp(1);
    const double r_horiz2 = dx * dx + dy * dy;
    auto idx = state_traits<MotionModel>::positionIndices();

    arma::rowvec H = arma::zeros<arma::rowvec>(state_traits<MotionModel>::kStateDim);
    H(idx[0]) = -dy / r_horiz2;
    H(idx[1]) = dx / r_horiz2;
    return H;
}

// ... similar for elevation, range, rangeRate
```

The full implementation should use frame-dispatched helpers that work with any motion model via `state_traits`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd build && cmake .. && cmake --build . --target test_measurement_models && ctest -R test_measurement_models -V`
Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add include/stt/models/measurement/measurement_primitives.hpp tests/unit/test_measurement_models.cpp
git commit -m "feat: add measurement primitive functions (Az, El, R, Rr) with Jacobians"
```

---

## Task 2: AzElRange Measurement Model (the primary nonlinear model)

**Files:**
- Create: `include/stt/models/measurement/azimuth_elevation_range.hpp`
- Modify: `tests/unit/test_measurement_models.cpp`

`AzElRange` is the most commonly used measurement model. It maps state to `[az, el, r]` (spec:L651). The measurement vector follows the header name ordering (spec:L673).

- [ ] **Step 1: Write the failing test**

Add to `tests/unit/test_measurement_models.cpp`:

```cpp
#include <stt/models/measurement/azimuth_elevation_range.hpp>

TEST(AzElRangeTest, MeasurementDimension) {
    using MeasModel = AzElRange<NED>;
    EXPECT_EQ(MeasModel::kMeasDim, 3);
}

TEST(AzElRangeTest, ObservationFunction) {
    AzElRange<NED> meas;
    // Target at [3000, 4000, -500] in NED, sensor at origin
    arma::vec x = {3000, 4000, -500, 0, 0, 0};
    TruthPlatform platform({0, 0, 0});
    arma::vec z = meas.template h<ConstantVelocity3D<>>(x, platform);

    EXPECT_EQ(z.n_rows, 3u);
    // az = atan2(4000, 3000) ≈ 0.9273
    EXPECT_NEAR(z(0), std::atan2(4000.0, 3000.0), 1e-10);
    // el = atan2(500, sqrt(3000²+4000²)) = atan2(500, 5000) ≈ 0.0997
    EXPECT_NEAR(z(1), std::atan2(500.0, 5000.0), 1e-10);
    // range = sqrt(3000²+4000²+500²) ≈ 5024.94
    EXPECT_NEAR(z(2), std::sqrt(3000*3000 + 4000*4000 + 500*500), 1e-6);
}

TEST(AzElRangeTest, JacobianNumerical) {
    AzElRange<NED> meas;
    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0});

    arma::mat Hanalytic = meas.template H<ConstantVelocity3D<>>(x, platform);

    auto f = [&](const arma::vec& xs) -> arma::vec {
        return meas.template h<ConstantVelocity3D<>>(xs, platform);
    };
    arma::mat Hnum = numJac(f, x);  // reuse helper from earlier tests
    EXPECT_NEAR(arma::norm(Hanalytic - Hnum, "fro"), 0.0, 1e-4);
}

TEST(AzElRangeTest, InnovationAngleWrapping) {
    // Verify that angle wrapping is indicated for az and el
    AzElRange<NED> meas;
    auto isAngle = meas.isAngularComponent();
    EXPECT_TRUE(isAngle[0]);   // azimuth
    EXPECT_TRUE(isAngle[1]);   // elevation
    EXPECT_FALSE(isAngle[2]);  // range
}
```

- [ ] **Step 2: Run test to verify it fails**

- [ ] **Step 3: Write AzElRange implementation**

```cpp
// include/stt/models/measurement/azimuth_elevation_range.hpp
#ifndef STT_MODELS_MEASUREMENT_AZIMUTH_ELEVATION_RANGE_HPP
#define STT_MODELS_MEASUREMENT_AZIMUTH_ELEVATION_RANGE_HPP

// Az+El+Range measurement model (3D).
//
// z = [azimuth, elevation, range]^T (spec:L651, L673)
// Angle wrapping applies to azimuth and elevation components (spec:L720-731).
//
// References:
//   Blackman & Popoli (1999) (spec:L1120)
//   Crouse (2014) (spec:L1122)

#include <stt/models/measurement/measurement_primitives.hpp>
#include <armadillo>
#include <vector>

namespace stt {

// Measurement model templated on Frame only (spec:L33-35).
// h()/H() are template member functions taking MotionModel as a template
// parameter — the filter provides MotionModel when calling these methods.
template <typename Frame>
struct AzElRange {
    static constexpr int kMeasDim = 3;

    // MotionModel is a template parameter on the member functions, provided by
    // the filter when calling: measModel_.template h<MotionModel>(x, platform)
    //
    // Frame dispatch: calls frame-aware primitives that dispatch on Frame tag.
    // - NED: az=atan2(east,north), el=atan2(-down,horiz)
    // - ENU: az=atan2(north,east), el=atan2(up,horiz) (spec:L535)
    // - ECEF: rotate to local NED tangent plane at platform, then NED formula
    // - FSD<P>/Sensor<P>: rotate from parent frame to body frame, then compute
    //
    // The azimuth/elevation/range/rangeRate primitives are overloaded on Frame:
    //   meas::azimuth<MotionModel, Frame>(x, platform)
    //   meas::elevation<MotionModel, Frame>(x, platform)
    // etc. Each frame specialization applies the correct convention.
    template <typename MotionModel, typename Platform>
    arma::vec h(const arma::vec& x, const Platform& platform) const {
        return arma::vec({
            meas::azimuth<MotionModel, Frame>(x, platform),
            meas::elevation<MotionModel, Frame>(x, platform),
            meas::range<MotionModel, Frame>(x, platform)
        });
    }

    template <typename MotionModel, typename Platform>
    arma::mat H(const arma::vec& x, const Platform& platform) const {
        arma::mat Hmat(3, state_traits<MotionModel>::kStateDim);
        Hmat.row(0) = meas::azimuthJacobian<MotionModel, Frame>(x, platform);
        Hmat.row(1) = meas::elevationJacobian<MotionModel, Frame>(x, platform);
        Hmat.row(2) = meas::rangeJacobian<MotionModel, Frame>(x, platform);
        return Hmat;
    }

    template <typename MotionModel, typename Platform>
    arma::mat Jp(const arma::vec& x, const Platform& platform) const {
        // Platform Jacobian for MeasNoiseProp (implemented in Stage 5)
        return arma::zeros(3, 3);  // placeholder
    }

    std::vector<bool> isAngularComponent() const {
        return {true, true, false};  // az, el are angular; range is not
    }
};

}  // namespace stt

#endif  // STT_MODELS_MEASUREMENT_AZIMUTH_ELEVATION_RANGE_HPP
```

- [ ] **Step 4: Run test to verify it passes**

- [ ] **Step 5: Commit**

```bash
git add include/stt/models/measurement/azimuth_elevation_range.hpp
git commit -m "feat: add AzElRange measurement model"
```

---

## Task 3: Remaining 14 Measurement Models

**Files:**
- Create: All remaining measurement model headers (spec:L645-668)

Each model follows the same pattern as `AzElRange`, composing the primitives from `measurement_primitives.hpp`. The measurement vector ordering follows the header name (spec:L673).

- [ ] **Step 1: Write tests for all 14 models**

Add to `tests/unit/test_measurement_models.cpp` — for each model, verify:
1. `kMeasDim` is correct
2. `h(x, platform)` returns the expected values for a known geometry
3. `H(x, platform)` matches numerical Jacobian
4. `isAngularComponent()` correctly identifies angular observables

Write one parametrized test pattern and instantiate for each model. Example structure:

```cpp
// Test each 1D model
TEST(AzimuthTest, Dimension) { EXPECT_EQ((Azimuth<NED>::kMeasDim), 1); }
TEST(ElevationTest, Dimension) { EXPECT_EQ((Elevation<NED>::kMeasDim), 1); }
TEST(RangeTest, Dimension) { EXPECT_EQ((Range<NED>::kMeasDim), 1); }
TEST(RangeRateTest, Dimension) { EXPECT_EQ((RangeRate<NED>::kMeasDim), 1); }

// Test each 2D model
TEST(AzElTest, Dimension) { EXPECT_EQ((AzEl<NED>::kMeasDim), 2); }
TEST(AzRangeTest, Dimension) { EXPECT_EQ((AzRange<NED>::kMeasDim), 2); }
// ... etc for all 15 combinations

// Jacobian numerical verification for each model
template <typename MeasModel>
void verifyJacobian() {
    MeasModel meas;
    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0}, {5, -3, 1});
    arma::mat Hanalytic = meas.template H<ConstantVelocity3D<>>(x, platform);
    auto f = [&](const arma::vec& xs) -> arma::vec { return meas.template h<ConstantVelocity3D<>>(xs, platform); };
    arma::mat Hnum = numJac(f, x);
    EXPECT_NEAR(arma::norm(Hanalytic - Hnum, "fro"), 0.0, 1e-3);
}

TEST(MeasModelsTest, AllJacobians) {
    verifyJacobian<Azimuth<NED>>();
    verifyJacobian<Elevation<NED>>();
    verifyJacobian<Range<NED>>();
    verifyJacobian<RangeRate<NED>>();
    verifyJacobian<AzEl<NED>>();
    verifyJacobian<AzRange<NED>>();
    verifyJacobian<AzRangeRate<NED>>();
    verifyJacobian<ElRange<NED>>();
    verifyJacobian<ElRangeRate<NED>>();
    verifyJacobian<RangeRangeRate<NED>>();
    verifyJacobian<AzElRange<NED>>();
    verifyJacobian<AzElRangeRate<NED>>();
    verifyJacobian<AzRangeRangeRate<NED>>();
    verifyJacobian<ElRangeRangeRate<NED>>();
    verifyJacobian<AzElRangeRangeRate<NED>>();
}
```

- [ ] **Step 2: Write all 14 measurement model headers**

Each follows the same pattern as AzElRange — compose `h()` and `H()` from the primitives. The file names match the spec (spec:L645-668):

| File | Observables | `isAngularComponent()` |
|------|------------|----------------------|
| `azimuth.hpp` | Az | `{true}` |
| `elevation.hpp` | El | `{true}` |
| `range.hpp` | R | `{false}` |
| `range_rate.hpp` | Rr | `{false}` |
| `azimuth_elevation.hpp` | Az, El | `{true, true}` |
| `azimuth_range.hpp` | Az, R | `{true, false}` |
| `azimuth_range_rate.hpp` | Az, Rr | `{true, false}` |
| `elevation_range.hpp` | El, R | `{true, false}` |
| `elevation_range_rate.hpp` | El, Rr | `{true, false}` |
| `range_range_rate.hpp` | R, Rr | `{false, false}` |
| `azimuth_elevation_range_rate.hpp` | Az, El, Rr | `{true, true, false}` |
| `azimuth_range_range_rate.hpp` | Az, R, Rr | `{true, false, false}` |
| `elevation_range_range_rate.hpp` | El, R, Rr | `{true, false, false}` |
| `azimuth_elevation_range_range_rate.hpp` | Az, El, R, Rr | `{true, true, false, false}` |

Each header follows this template — templated on Frame only, with MotionModel as a template parameter on member functions (same pattern as AzElRange):

```cpp
template <typename Frame>
struct ModelName {
    static constexpr int kMeasDim = N;

    template <typename MotionModel, typename Platform>
    arma::vec h(const arma::vec& x, const Platform& platform) const {
        return { /* compose from primitives using MotionModel */ };
    }

    template <typename MotionModel, typename Platform>
    arma::mat H(const arma::vec& x, const Platform& platform) const {
        arma::mat Hmat(kMeasDim, state_traits<MotionModel>::kStateDim);
        /* compose rows from primitive Jacobians */
        return Hmat;
    }

    template <typename MotionModel, typename Platform>
    arma::mat Jp(const arma::vec& x, const Platform& platform) const {
        return arma::zeros(kMeasDim, 3);  // placeholder for Stage 5
    }

    std::vector<bool> isAngularComponent() const { return { /* ... */ }; }
};
```

- [ ] **Step 3: Run all tests to verify they pass**

Run: `cd build && cmake .. && cmake --build . --target test_measurement_models && ctest -R test_measurement_models -V`
Expected: All tests PASS

- [ ] **Step 4: Commit**

```bash
git add include/stt/models/measurement/*.hpp tests/unit/test_measurement_models.cpp
git commit -m "feat: add all 15 measurement model subsets of {Az, El, R, Rr}"
```

---

## Task 4: Extended Kalman Filter

**Files:**
- Create: `include/stt/filters/extended_kalman_filter.hpp`
- Create: `tests/unit/test_ekf.cpp`
- Modify: `tests/CMakeLists.txt`

EKF uses first-order linearization via Jacobians (spec:L220-222). Identical structure to KF but uses nonlinear `f(x,dt)` for prediction and nonlinear `h(x,platform)` for innovation, with Jacobians `F` and `H` for covariance propagation. Uses Joseph form (spec:L805). Angle wrapping on innovation (spec:L725).

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_ekf.cpp
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>

using namespace stt;

using EKF_CV_AzElR = EKF<ConstantVelocity3D<>, AzElRange<NED>>;

TEST(EKFTest, Construction) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    EKF_CV_AzElR tracker(params);
}

TEST(EKFTest, PredictMatchesKF) {
    // EKF predict with linear model should match KF predict exactly
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    EKF_CV_AzElR tracker(params);

    arma::vec x0 = {1000, 2000, -500, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    tracker.predict(1.0);

    arma::vec xp = tracker.getState();
    EXPECT_NEAR(xp(0), 1010.0, 1e-10);
    EXPECT_NEAR(xp(1), 2020.0, 1e-10);
    EXPECT_NEAR(xp(2), -470.0, 1e-10);
}

TEST(EKFTest, UpdateWithNonlinearMeasurement) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    EKF_CV_AzElR tracker(params);

    arma::vec x0 = {1000, 0, 0, 10, 0, 0};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    tracker.predict(1.0);

    // Measurement: target at [1010, 0, 0] -> az=0, el=0, r=1010
    arma::vec z = {0.0, 0.0, 1010.0};
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    TruthPlatform platform({0, 0, 0});
    tracker.update(z, R, platform);

    arma::vec x = tracker.getState();
    // Position should be near [1010, 0, 0]
    EXPECT_NEAR(x(0), 1010.0, 5.0);
}

TEST(EKFTest, CovarianceSymmetryAndPD) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    EKF_CV_AzElR tracker(params);
    tracker.setState({1000, 2000, -500, 10, 20, 30}, arma::eye(6, 6) * 100.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    for (arma::uword i = 0; i < 50; ++i) {
        tracker.predict(0.1);
        arma::vec x = tracker.getState();
        arma::vec z_true = tracker.getState().subvec(0, 2);
        // Generate az/el/r from state
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        double r = arma::norm(x.subvec(0, 2));
        tracker.update({az, el, r}, R, platform);
    }

    arma::mat P = tracker.getCovariance();
    EXPECT_NEAR(arma::norm(P - P.t(), "fro"), 0.0, 1e-10);
    arma::mat L;
    EXPECT_TRUE(arma::chol(L, P, "lower"));
}

TEST(EKFTest, InnovationAngleWrapping) {
    // Test that innovation wraps azimuth near ±pi boundary (spec:L725)
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    EKF_CV_AzElR tracker(params);

    // Target at az ≈ pi (nearly due south in NED)
    arma::vec x0 = {-1000, 1, 0, 0, 0, 0};
    tracker.setState(x0, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);

    // Measurement at az ≈ -pi (also nearly due south, other side of boundary)
    arma::vec z = {-M_PI + 0.01, 0.0, 1000.0};
    arma::mat R = arma::diagmat(arma::vec({0.01, 0.01, 100.0}));
    TruthPlatform platform({0, 0, 0});
    tracker.update(z, R, platform);

    // Innovation azimuth should be small (wrapped), not ~2*pi
    arma::vec innov = tracker.getInnovation();
    EXPECT_LT(std::abs(innov(0)), 1.0);  // should be near 0, not near 2*pi
}
```

- [ ] **Step 2: Add test to CMakeLists.txt**

```cmake
stt_add_test(test_ekf unit/test_ekf.cpp)
```

- [ ] **Step 3: Run test to verify it fails**

- [ ] **Step 4: Write EKF implementation**

```cpp
// include/stt/filters/extended_kalman_filter.hpp
#ifndef STT_FILTERS_EXTENDED_KALMAN_FILTER_HPP
#define STT_FILTERS_EXTENDED_KALMAN_FILTER_HPP

// Extended Kalman Filter (spec:L220-222).
//
// First-order linearization via Jacobians. Measurement models provide
// analytic H(x, platform). Motion models provide f(x, dt) and F(x, dt).
// Joseph form covariance update (spec:L805).
// Innovation angle wrapping (spec:L725).
//
// References:
//   Bar-Shalom, Li & Kirubarajan (2001) (spec:L1054)

#include <stt/filters/filter_base.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>

namespace stt {

// Inherits from MotionModel to surface motion model params at top level (spec:L127).
template <typename MotionModel>
struct EKFParams : public MotionModel {
    double refLat = 0.0;
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;
    // PDAF fields (used when wrapping with PDAF<>, spec:L161)
    double detectionProbability = 0.9;
    double clutterDensity = 1e-6;
    double pdaGateThreshold = 9.21;
    // OOSM fields (used when wrapping with OOSM<>, spec:L162)
    double maxLag = 5.0;
    int historyDepth = 50;
    // AugmentedState fields (spec:L165)
    arma::mat initialSensorCov;  // 3x3 for AugmentedState<3>, 6x6 for AugmentedState<6>
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class EKF
    : public FilterBase<EKF<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    using Base = FilterBase<EKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit EKF(const EKFParams<MotionModel>& params) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);
    }

private:
    void predictImpl(double dt) {
        arma::mat Fmat = Base::motionModel_.F(Base::x_, dt);
        arma::mat Qmat = Base::motionModel_.Q(dt);

        Base::x_ = Base::motionModel_.f(Base::x_, dt);
        Base::P_ = Fmat * Base::P_ * Fmat.t() + Qmat;
        Base::enforceSymmetry();
    }

    template <typename Platform>
    void predictImpl(double dt, const Platform& platform) {
        // For AngleSpaceState models, the platform is needed in the predict step
        // (spec:L96). The motion model's f() and F() must receive the platform.
        // For Cartesian-state models, the platform is ignored by f()/F().
        // The motion model interface must support f(x, dt, platform) for
        // AngleSpaceState variants. This is handled in Stage 7 (AngleSpaceState).
        predictImpl(dt);  // default: ignore platform (Cartesian models)
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        // Pass MotionModel as template arg to measurement model (spec:L636-638)
        arma::mat H = Base::measModel_.template H<MotionModel>(Base::x_, platform);
        arma::vec z_pred = Base::measModel_.template h<MotionModel>(Base::x_, platform);

        // Innovation with angle wrapping (spec:L725)
        Base::innovation_ = z - z_pred;
        auto isAngle = Base::measModel_.isAngularComponent();
        for (size_t i = 0; i < isAngle.size(); ++i) {
            if (isAngle[i]) {
                Base::innovation_(i) = AngleWrap<double>(z(i)) - AngleWrap<double>(z_pred(i));
            }
        }

        // Innovation covariance
        Base::S_ = H * Base::P_ * H.t() + R;

        // Kalman gain
        arma::mat K = arma::solve(Base::S_, H * Base::P_).t();

        // State update
        Base::x_ = Base::x_ + K * Base::innovation_;

        // Joseph form covariance update (spec:L805)
        const arma::uword n = Base::x_.n_rows;
        arma::mat I = arma::eye(n, n);
        arma::mat IKH = I - K * H;
        Base::P_ = IKH * Base::P_ * IKH.t() + K * R * K.t();
        Base::enforceSymmetry();
    }
};

}  // namespace stt

#endif  // STT_FILTERS_EXTENDED_KALMAN_FILTER_HPP
```

- [ ] **Step 5: Run test to verify it passes**

- [ ] **Step 6: Commit**

```bash
git add include/stt/filters/extended_kalman_filter.hpp tests/unit/test_ekf.cpp tests/CMakeLists.txt
git commit -m "feat: add Extended Kalman Filter with angle-wrapped innovation"
```

---

## Task 5: Iterated Extended Kalman Filter

**Files:**
- Create: `include/stt/filters/iterated_ekf.hpp`
- Create: `tests/unit/test_iekf.cpp`
- Modify: `tests/CMakeLists.txt`

IEKF re-linearizes the measurement model at the updated state until convergence (spec:L240-260). Predict is identical to EKF. Convergence test uses `dx^T * P_predicted^{-1} * dx < convergenceTol` (spec:L252, L260).

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_iekf.cpp
#include <stt/filters/iterated_ekf.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

using IEKF_CV_AzElR = IEKF<ConstantVelocity3D<>, AzElRange<NED>>;

TEST(IEKFTest, Construction) {
    IEKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxIterations = 10;
    params.convergenceTol = 1e-6;
    IEKF_CV_AzElR tracker(params);
}

TEST(IEKFTest, ConvergesToEKFForLinearMeasurement) {
    // With CartesianPosition (linear), IEKF should match EKF exactly
    // (one iteration sufficient for linear H)
    // Test with AzElRange — IEKF should converge in a few iterations
    IEKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxIterations = 10;
    params.convergenceTol = 1e-10;
    IEKF_CV_AzElR tracker(params);

    arma::vec x0 = {1000, 0, 0, 10, 0, 0};
    tracker.setState(x0, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);

    arma::vec z = {0.0, 0.0, 1010.0};
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    TruthPlatform platform({0, 0, 0});
    tracker.update(z, R, platform);

    arma::vec x = tracker.getState();
    EXPECT_NEAR(x(0), 1010.0, 5.0);
}

TEST(IEKFTest, BetterThanEKFForHighNonlinearity) {
    // Close range with large angular innovation — IEKF should be more accurate
    IEKFParams<ConstantVelocity3D<>> params_iekf;
    params_iekf.q = 1.0;
    params_iekf.maxIterations = 20;
    params_iekf.convergenceTol = 1e-10;

    EKFParams<ConstantVelocity3D<>> params_ekf;
    params_ekf.q = 1.0;

    // True target at [100, 100, 0]
    arma::vec x_true = {100, 100, 0, 0, 0, 0};
    // Initial estimate has significant error
    arma::vec x0 = {150, 50, 0, 0, 0, 0};
    arma::mat P0 = arma::eye(6, 6) * 2500.0;

    IEKF_CV_AzElR iekf(params_iekf);
    iekf.setState(x0, P0);
    iekf.predict(1.0);

    EKF<ConstantVelocity3D<>, AzElRange<NED>> ekf(params_ekf);
    ekf.setState(x0, P0);
    ekf.predict(1.0);

    // True measurement
    double az = std::atan2(100.0, 100.0);
    double el = 0.0;
    double r = std::sqrt(2.0) * 100.0;
    arma::vec z = {az, el, r};
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 1.0}));
    TruthPlatform platform({0, 0, 0});

    iekf.update(z, R, platform);
    ekf.update(z, R, platform);

    double iekf_err = arma::norm(iekf.getState().subvec(0, 2) - x_true.subvec(0, 2));
    double ekf_err = arma::norm(ekf.getState().subvec(0, 2) - x_true.subvec(0, 2));

    // IEKF should be at least as good as EKF
    EXPECT_LE(iekf_err, ekf_err + 1.0);
}

TEST(IEKFTest, MaxIterationsRespected) {
    IEKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxIterations = 1;  // Only 1 iteration = same as EKF
    params.convergenceTol = 1e-20;  // impossibly tight
    IEKF_CV_AzElR tracker(params);

    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);
    tracker.update({0.0, 0.0, 1010.0}, arma::diagmat(arma::vec({0.001, 0.001, 10.0})),
                   TruthPlatform({0, 0, 0}));

    // Should not crash even with impossibly tight tolerance
    EXPECT_TRUE(tracker.getState().is_finite());
}
```

- [ ] **Step 2: Add test to CMakeLists.txt**

```cmake
stt_add_test(test_iekf unit/test_iekf.cpp)
```

- [ ] **Step 3: Run test to verify it fails**

- [ ] **Step 4: Write IEKF implementation**

```cpp
// include/stt/filters/iterated_ekf.hpp
#ifndef STT_FILTERS_ITERATED_EKF_HPP
#define STT_FILTERS_ITERATED_EKF_HPP

// Iterated Extended Kalman Filter (spec:L240-260).
//
// Predict identical to EKF. Update iteratively re-linearizes H(x) at the
// updated state until convergence (spec:L246-253):
//   x_{i+1} = x_pred + K_i * (z - h(x_i) - H_i * (x_pred - x_i))
//   Convergence: dx^T * P_pred^{-1} * dx < convergenceTol
//
// Final covariance uses Joseph form with last iteration's Jacobian (spec:L253).
//
// References:
//   Bell & Cathey (1993) (spec:L1070)

#include <stt/filters/filter_base.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>

namespace stt {

template <typename MotionModel>
struct IEKFParams : public MotionModel {
    int maxIterations = 10;       // (spec:L259)
    double convergenceTol = 1e-6; // (spec:L260)
    double refLat = 0.0;
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class IEKF
    : public FilterBase<IEKF<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    using Base = FilterBase<IEKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit IEKF(const IEKFParams<MotionModel>& params)
        : maxIterations_(params.maxIterations)
        , convergenceTol_(params.convergenceTol) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);
    }

private:
    int maxIterations_;
    double convergenceTol_;

    void predictImpl(double dt) {
        arma::mat Fmat = Base::motionModel_.F(Base::x_, dt);
        arma::mat Qmat = Base::motionModel_.Q(dt);
        Base::x_ = Base::motionModel_.f(Base::x_, dt);
        Base::P_ = Fmat * Base::P_ * Fmat.t() + Qmat;
        Base::enforceSymmetry();
    }

    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        predictImpl(dt);
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        const arma::vec x_pred = Base::x_;
        const arma::mat P_pred = Base::P_;
        auto isAngle = Base::measModel_.isAngularComponent();

        arma::vec x_i = x_pred;
        arma::mat H_i, K_i;
        arma::mat S_i;

        for (arma::uword iter = 0; iter < maxIterations_; ++iter) {
            H_i = Base::measModel_.template H<MotionModel>(x_i, platform);
            S_i = H_i * P_pred * H_i.t() + R;
            K_i = arma::solve(S_i, H_i * P_pred).t();  // spec:L807 — use solve, not inv

            // Innovation with angle wrapping, including re-linearization offset (spec:L250)
            arma::vec innov = z - Base::measModel_.template h<MotionModel>(x_i, platform);
            for (size_t j = 0; j < isAngle.size(); ++j) {
                if (isAngle[j]) {
                    innov(j) = AngleWrap<double>(z(j)) - AngleWrap<double>(
                        Base::measModel_.template h<MotionModel>(x_i, platform)(j));
                }
            }
            arma::vec x_next = x_pred + K_i * (innov - H_i * (x_pred - x_i));

            // Convergence check (spec:L252)
            arma::vec dx = x_next - x_i;
            double conv = arma::dot(dx, arma::solve(P_pred, dx));
            x_i = x_next;
            if (conv < convergenceTol_) break;
        }

        Base::x_ = x_i;

        // Store innovation from final iteration
        Base::innovation_ = z - Base::measModel_.template h<MotionModel>(x_i, platform);
        for (size_t j = 0; j < isAngle.size(); ++j) {
            if (isAngle[j]) {
                Base::innovation_(j) = AngleWrap<double>(z(j)) -
                    AngleWrap<double>(Base::measModel_.template h<MotionModel>(x_i, platform)(j));
            }
        }
        Base::S_ = S_i;

        // Joseph form with final iteration Jacobian and gain (spec:L253)
        const arma::uword n = Base::x_.n_rows;
        arma::mat I = arma::eye(n, n);
        arma::mat IKH = I - K_i * H_i;
        Base::P_ = IKH * P_pred * IKH.t() + K_i * R * K_i.t();
        Base::enforceSymmetry();
    }
};

}  // namespace stt

#endif  // STT_FILTERS_ITERATED_EKF_HPP
```

- [ ] **Step 5: Run test to verify it passes**

- [ ] **Step 6: Commit**

```bash
git add include/stt/filters/iterated_ekf.hpp tests/unit/test_iekf.cpp tests/CMakeLists.txt
git commit -m "feat: add Iterated Extended Kalman Filter"
```

---

## Task 6: VariableMeasurement Model

**Files:**
- Create: `include/stt/models/measurement/variable_measurement.hpp`
- Modify: `tests/unit/test_measurement_models.cpp`

`VariableMeasurement<Frame, Observables...>` allows runtime selection of active observables via an `ObservableMask` bitfield (spec:L675-718).

- [ ] **Step 1: Write the failing test**

Add to `tests/unit/test_measurement_models.cpp`:

```cpp
#include <stt/models/measurement/variable_measurement.hpp>

TEST(VariableMeasurementTest, FullMaskMatchesFixed) {
    // VariableMeasurement with all observables active should match AzElRange
    VariableMeasurement<NED, ConstantVelocity3D, Az, El, R> varMeas;
    AzElRange<NED> fixedMeas;

    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0});

    arma::vec h_var = varMeas.h(x, platform, Az | El | R);
    arma::vec h_fixed = fixedMeas.h(x, platform);
    EXPECT_NEAR(arma::norm(h_var - h_fixed), 0.0, 1e-12);

    arma::mat H_var = varMeas.H(x, platform, Az | El | R);
    arma::mat H_fixed = fixedMeas.H(x, platform);
    EXPECT_NEAR(arma::norm(H_var - H_fixed, "fro"), 0.0, 1e-12);
}

TEST(VariableMeasurementTest, SubsetSelection) {
    VariableMeasurement<NED, ConstantVelocity3D, Az, El, R, Rr> varMeas;

    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0}, {5, -3, 1});

    // Az+El only (2D)
    arma::vec h_azel = varMeas.h(x, platform, Az | El);
    EXPECT_EQ(h_azel.n_rows, 2u);

    arma::mat H_azel = varMeas.H(x, platform, Az | El);
    EXPECT_EQ(H_azel.n_rows, 2u);

    // R only (1D)
    arma::vec h_r = varMeas.h(x, platform, R);
    EXPECT_EQ(h_r.n_rows, 1u);
}

TEST(VariableMeasurementTest, ObservableOrdering) {
    // Elements follow canonical order Az, El, R, Rr (spec:L703)
    VariableMeasurement<NED, ConstantVelocity3D, Az, El, R, Rr> varMeas;
    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0}, {5, -3, 1});

    arma::vec h_full = varMeas.h(x, platform, Az | El | R | Rr);
    arma::vec h_skip_el = varMeas.h(x, platform, Az | R | Rr);

    // Az|R|Rr should be [az, r, rr] (3D, skipping El)
    EXPECT_EQ(h_skip_el.n_rows, 3u);
    EXPECT_NEAR(h_skip_el(0), h_full(0), 1e-12);  // az
    EXPECT_NEAR(h_skip_el(1), h_full(2), 1e-12);  // r
    EXPECT_NEAR(h_skip_el(2), h_full(3), 1e-12);  // rr
}
```

- [ ] **Step 2: Run test to verify it fails**

- [ ] **Step 3: Write VariableMeasurement implementation**

The implementation selects rows from the full superset's `h()` and `H()` based on the active mask (spec:L704-705). The `ObservableMask` enum is a bitfield (spec:L694-700).

```cpp
// include/stt/models/measurement/variable_measurement.hpp
#ifndef STT_MODELS_MEASUREMENT_VARIABLE_MEASUREMENT_HPP
#define STT_MODELS_MEASUREMENT_VARIABLE_MEASUREMENT_HPP

// VariableMeasurement — runtime-selectable observable subsets (spec:L675-718).
//
// Template params define the superset of possible observables.
// Runtime ObservableMask selects the active subset per update.
// z and R dimensions must match the number of active observables.
//
// References:
//   Blackman & Popoli (1999) (spec:L1120)

#include <stt/models/measurement/measurement_primitives.hpp>
#include <armadillo>
#include <vector>

namespace stt {

// ObservableMask bitfield (spec:L694-700)
enum ObservableMask : uint8_t {
    Az = 1 << 0,
    El = 1 << 1,
    R  = 1 << 2,
    Rr = 1 << 3
};

inline ObservableMask operator|(ObservableMask a, ObservableMask b) {
    return static_cast<ObservableMask>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}

inline bool operator&(ObservableMask a, ObservableMask b) {
    return (static_cast<uint8_t>(a) & static_cast<uint8_t>(b)) != 0;
}

// C++11 compatible: Observables are type tags, not non-type enum values.
// Usage: VariableMeasurement<NED, ObsAz, ObsEl, ObsR, ObsRr>
// The ObservableMask enum is used at runtime only (for the mask argument).
struct ObsAz {};
struct ObsEl {};
struct ObsR {};
struct ObsRr {};

template <typename Frame, typename... Observables>
struct VariableMeasurement {
    // kMeasDim = superset size (spec:L718)
    static constexpr int kMeasDim = sizeof...(Observables);

    template <typename Platform>
    arma::vec h(const arma::vec& x, const Platform& platform, ObservableMask mask) const {
        // Compute all observables, then select active ones
        std::vector<double> all_h;
        std::vector<bool> active;
        computeAll(x, platform, mask, all_h, active);

        int dim = 0;
        for (bool a : active) if (a) ++dim;
        arma::vec result(dim);
        int idx = 0;
        for (size_t i = 0; i < active.size(); ++i) {
            if (active[i]) result(idx++) = all_h[i];
        }
        return result;
    }

    template <typename Platform>
    arma::mat H(const arma::vec& x, const Platform& platform, ObservableMask mask) const {
        // Compute all Jacobian rows, then select active ones
        std::vector<arma::rowvec> all_H;
        std::vector<bool> active;
        computeAllJacobian(x, platform, mask, all_H, active);

        int dim = 0;
        for (bool a : active) if (a) ++dim;
        arma::mat result(dim, state_traits<MotionModel>::kStateDim);
        int idx = 0;
        for (size_t i = 0; i < active.size(); ++i) {
            if (active[i]) result.row(idx++) = all_H[i];
        }
        return result;
    }

    std::vector<bool> isAngularComponent(ObservableMask mask) const {
        std::vector<bool> result;
        // Canonical order: Az, El, R, Rr
        if (mask & Az) result.push_back(true);
        if (mask & El) result.push_back(true);
        if (mask & R)  result.push_back(false);
        if (mask & Rr) result.push_back(false);
        return result;
    }

private:
    template <typename Platform>
    void computeAll(const arma::vec& x, const Platform& platform, ObservableMask mask,
                    std::vector<double>& values, std::vector<bool>& active) const {
        values.clear();
        active.clear();
        // Canonical order: Az, El, R, Rr
        values.push_back(meas::azimuthNED<MotionModel>(x, platform));
        active.push_back(mask & Az);
        values.push_back(meas::elevationNED<MotionModel>(x, platform));
        active.push_back(mask & El);
        values.push_back(meas::range<MotionModel, Frame>(x, platform));
        active.push_back(mask & R);
        values.push_back(meas::rangeRate<MotionModel, Frame>(x, platform));
        active.push_back(mask & Rr);
    }

    template <typename Platform>
    void computeAllJacobian(const arma::vec& x, const Platform& platform, ObservableMask mask,
                            std::vector<arma::rowvec>& rows, std::vector<bool>& active) const {
        rows.clear();
        active.clear();
        rows.push_back(meas::azimuthJacobianNED<MotionModel>(x, platform));
        active.push_back(mask & Az);
        rows.push_back(meas::elevationJacobianNED<MotionModel>(x, platform));
        active.push_back(mask & El);
        rows.push_back(meas::rangeJacobian<MotionModel, Frame>(x, platform));
        active.push_back(mask & R);
        rows.push_back(meas::rangeRateJacobian<MotionModel, Frame>(x, platform));
        active.push_back(mask & Rr);
    }
};

}  // namespace stt

#endif  // STT_MODELS_MEASUREMENT_VARIABLE_MEASUREMENT_HPP
```

- [ ] **Step 4: Run test to verify it passes**

- [ ] **Step 5: Commit**

```bash
git add include/stt/models/measurement/variable_measurement.hpp tests/unit/test_measurement_models.cpp
git commit -m "feat: add VariableMeasurement model with runtime observable selection"
```

---

## Task 7: Update Integration Test

**Files:**
- Modify: `tests/integration/test_ekf_cv_azelr_ned.cpp`

Expand the integration test to use EKF + CV + AzElRange in NED frame — the canonical use case.

- [ ] **Step 1: Add EKF integration test**

```cpp
// Add to tests/integration/test_ekf_cv_azelr_ned.cpp
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>

TEST(IntegrationEKFCVAzElRNED, TrackConverges) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;

    EKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    arma::vec x_true = {5000, 3000, -1000, 10, 5, -2};
    arma::vec x0 = {5100, 2900, -1050, 8, 7, 0};
    arma::mat P0 = arma::diagmat(arma::vec({500, 500, 500, 50, 50, 50}));
    tracker.setState(x0, P0);

    double dt = 1.0;
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));  // ~1mrad, 10m range
    TruthPlatform platform({0, 0, 0});

    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 60; ++k) {
        x_true(0) += x_true(3) * dt;
        x_true(1) += x_true(4) * dt;
        x_true(2) += x_true(5) * dt;

        double range = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0) + x_true(1)*x_true(1)));

        arma::vec z = {az + arma::randn() * 0.001,
                       el + arma::randn() * 0.001,
                       range + arma::randn() * 10.0};

        tracker.predict(dt);
        tracker.update(z, R, platform);
    }

    arma::vec x_est = tracker.getState();
    double pos_err = arma::norm(x_est.subvec(0, 2) - x_true.subvec(0, 2));
    double vel_err = arma::norm(x_est.subvec(3, 5) - x_true.subvec(3, 5));

    EXPECT_LT(pos_err, 50.0);
    EXPECT_LT(vel_err, 5.0);
}
```

- [ ] **Step 2: Run integration test**

Run: `cd build && cmake .. && cmake --build . --target test_ekf_cv_azelr_ned && ctest -R test_ekf_cv_azelr_ned -V`
Expected: PASS

- [ ] **Step 3: Commit**

```bash
git add tests/integration/test_ekf_cv_azelr_ned.cpp
git commit -m "test: add EKF + CV + AzElRange NED integration test"
```

---

## End of Stage 3

After completing all tasks, the project should:
1. Have the EKF with angle-wrapped innovations
2. Have the IEKF with iterative re-linearization
3. Have all 15 nonlinear measurement models covering every subset of {Az, El, R, Rr}
4. Have the VariableMeasurement model for runtime observable selection
5. Have shared measurement primitives for DRY observable computations
6. Pass unit tests for all measurement models (dimension, h(), H() vs numerical Jacobian)
7. Pass integration test for EKF + CV + AzElRange in NED

# Stage 2: Linear Kalman Filter Baseline

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the CRTP filter base, Kalman Filter, Constant Velocity motion model, and Cartesian Position measurement model — the simplest end-to-end tracking path. This establishes the core API and patterns all subsequent filters/models follow.

**Architecture:** The filter CRTP base provides `predict()`, `update()`, `getState()`, `getCovariance()`, and innovation statistics. Motion models provide `f(x,dt)`, `F(x,dt)`, `Q(dt)`. Measurement models provide `h(x,platform)`, `H(x,platform)`, `kMeasDim`. The Kalman Filter implements the standard linear predict/update with Joseph-form covariance update (spec:L805).

**Tech Stack:** C++11, Armadillo, Google Test

**Spec Reference:** `docs/superpowers/specs/2026-03-22-single-target-trackers-design.md`

**Depends on:** Stage 1 (Foundation)

---

## File Structure

| File | Responsibility |
|------|---------------|
| `include/stt/filters/filter_base.hpp` | CRTP base class with predict/update/getters (spec:L28-31, L169-183) |
| `include/stt/filters/kalman_filter.hpp` | Linear Kalman filter (spec:L216-218) |
| `include/stt/models/motion/constant_velocity.hpp` | CV 3D motion model (spec:L506-517) |
| `include/stt/models/measurement/cartesian_position.hpp` | Linear position extraction (spec:L663-671) |
| `tests/unit/test_kalman_filter.cpp` | KF unit tests |
| `tests/unit/test_motion_models.cpp` | CV motion model tests |
| `tests/unit/test_measurement_models.cpp` | CartesianPosition tests |

---

## Task 1: Constant Velocity 3D Motion Model

**Files:**
- Create: `include/stt/models/motion/constant_velocity.hpp`
- Create: `tests/unit/test_motion_models.cpp`
- Modify: `tests/CMakeLists.txt`

CV state: `[px, py, pz, vx, vy, vz]` (spec:L65-68). Linear transition, process noise from scalar `q` (spec:L511-517).

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_motion_models.cpp
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/motion/state_traits.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>

using namespace stt;

// ── Constant Velocity Tests ──

TEST(ConstantVelocityTest, StateDimension) {
    // 6-state: [px, py, pz, vx, vy, vz] (spec:L65-68)
    EXPECT_EQ(state_traits<ConstantVelocity3D<>>::kStateDim, 6);
}

TEST(ConstantVelocityTest, PositionIndices) {
    auto idx = state_traits<ConstantVelocity3D<>>::positionIndices();
    EXPECT_EQ(idx[0], 0);
    EXPECT_EQ(idx[1], 1);
    EXPECT_EQ(idx[2], 2);
}

TEST(ConstantVelocityTest, VelocityExtraction) {
    arma::vec x = {1, 2, 3, 4, 5, 6};
    arma::vec3 v = state_traits<ConstantVelocity3D<>>::velocity(x);
    EXPECT_DOUBLE_EQ(v(0), 4.0);
    EXPECT_DOUBLE_EQ(v(1), 5.0);
    EXPECT_DOUBLE_EQ(v(2), 6.0);
}

TEST(ConstantVelocityTest, IsCartesianVelocity) {
    EXPECT_TRUE(state_traits<ConstantVelocity3D<>>::kIsCartesianVelocity);
    EXPECT_FALSE(state_traits<ConstantVelocity3D<>>::kIsAngleSpace);
}

TEST(ConstantVelocityTest, TransitionFunction) {
    ConstantVelocity3D model;
    arma::vec x = {100, 200, 300, 10, 20, 30};
    double dt = 0.5;
    arma::vec xp = model.f(x, dt);
    // pos += vel * dt
    EXPECT_DOUBLE_EQ(xp(0), 105.0);
    EXPECT_DOUBLE_EQ(xp(1), 210.0);
    EXPECT_DOUBLE_EQ(xp(2), 315.0);
    // vel unchanged
    EXPECT_DOUBLE_EQ(xp(3), 10.0);
    EXPECT_DOUBLE_EQ(xp(4), 20.0);
    EXPECT_DOUBLE_EQ(xp(5), 30.0);
}

TEST(ConstantVelocityTest, TransitionJacobian) {
    ConstantVelocity3D model;
    arma::vec x = {100, 200, 300, 10, 20, 30};
    double dt = 0.5;
    arma::mat F = model.F(x, dt);

    // F should be [I dt*I; 0 I] for CV
    arma::mat Fexpected = arma::eye(6, 6);
    Fexpected(0, 3) = dt;
    Fexpected(1, 4) = dt;
    Fexpected(2, 5) = dt;
    EXPECT_NEAR(arma::norm(F - Fexpected, "fro"), 0.0, 1e-12);
}

TEST(ConstantVelocityTest, TransitionIsLinear) {
    // f(x, dt) = F(x, dt) * x for linear models (spec:L222)
    ConstantVelocity3D model;
    arma::vec x = {100, 200, 300, 10, 20, 30};
    double dt = 0.5;
    arma::vec fp = model.f(x, dt);
    arma::vec Fx = model.F(x, dt) * x;
    EXPECT_NEAR(arma::norm(fp - Fx), 0.0, 1e-12);
}

TEST(ConstantVelocityTest, ProcessNoise) {
    // Q from scalar q (acceleration PSD, m²/s³) (spec:L511-517)
    // Q_1d(dt) = q * [dt³/3  dt²/2; dt²/2  dt]
    ConstantVelocity3D model;
    model.q = 2.0;
    double dt = 1.0;
    arma::mat Q = model.Q(dt);

    EXPECT_EQ(Q.n_rows, 6u);
    EXPECT_EQ(Q.n_cols, 6u);

    double q = 2.0;
    // Check first axis block [0,0], [0,3], [3,0], [3,3]
    EXPECT_NEAR(Q(0, 0), q * dt * dt * dt / 3.0, 1e-12);
    EXPECT_NEAR(Q(0, 3), q * dt * dt / 2.0, 1e-12);
    EXPECT_NEAR(Q(3, 0), q * dt * dt / 2.0, 1e-12);
    EXPECT_NEAR(Q(3, 3), q * dt, 1e-12);

    // Second axis block [1,1], [1,4], [4,1], [4,4]
    EXPECT_NEAR(Q(1, 1), q * dt * dt * dt / 3.0, 1e-12);
    EXPECT_NEAR(Q(1, 4), q * dt * dt / 2.0, 1e-12);

    // Off-diagonal between axes should be zero
    EXPECT_DOUBLE_EQ(Q(0, 1), 0.0);
    EXPECT_DOUBLE_EQ(Q(0, 4), 0.0);
    EXPECT_DOUBLE_EQ(Q(3, 1), 0.0);
}

TEST(ConstantVelocityTest, ProcessNoiseSymmetric) {
    ConstantVelocity3D model;
    model.q = 1.5;
    arma::mat Q = model.Q(0.3);
    EXPECT_NEAR(arma::norm(Q - Q.t(), "fro"), 0.0, 1e-15);
}
```

- [ ] **Step 2: Add test to CMakeLists.txt**

Add to `tests/CMakeLists.txt`:
```cmake
stt_add_test(test_motion_models unit/test_motion_models.cpp)
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cd build && cmake .. && cmake --build . --target test_motion_models 2>&1 | head -20`
Expected: FAIL — `stt/models/motion/constant_velocity.hpp` not found

- [ ] **Step 4: Write CV implementation**

```cpp
// include/stt/models/motion/constant_velocity.hpp
#ifndef STT_MODELS_MOTION_CONSTANT_VELOCITY_HPP
#define STT_MODELS_MOTION_CONSTANT_VELOCITY_HPP

// Constant Velocity 3D motion model.
//
// State: [px, py, pz, vx, vy, vz] (6-state) (spec:L65-68)
// Assumes zero acceleration with process noise modeling acceleration uncertainty.
//
// Process noise from scalar q (acceleration PSD, m²/s³) (spec:L511-517):
//   Q_1d(dt) = q * [dt³/3  dt²/2]
//                   [dt²/2  dt   ]
// Applied independently per axis, yielding 6×6 block-diagonal Q.
//
// References:
//   Li & Jilkov (2003) "Survey of Maneuvering Target Tracking. Part I" (spec:L1104)
//   Bar-Shalom, Li & Kirubarajan (2001) "Estimation with Applications" (spec:L1054)

#include <stt/models/motion/state_traits.hpp>
#include <armadillo>

namespace stt {

// Motion models are class templates with a default Tag parameter (void = Cartesian).
// AngleSpaceState is passed as the Tag: ConstantVelocity3D<AngleSpaceState> (spec:L82).
// The Tag parameter enables state_traits specialization and predict-step dispatch.
template <typename Tag = void>
struct ConstantVelocity3D {
    double q = 1.0;  // acceleration PSD (m²/s³)

    // State transition: x_{k+1} = f(x_k, dt) = F * x_k (linear)
    arma::vec f(const arma::vec& x, double dt) const {
        arma::vec xp = x;
        xp(0) += x(3) * dt;
        xp(1) += x(4) * dt;
        xp(2) += x(5) * dt;
        return xp;
    }

    // Transition Jacobian: F = [I dt*I; 0 I]
    arma::mat F(const arma::vec& /*x*/, double dt) const {
        arma::mat Fmat = arma::eye(6, 6);
        Fmat(0, 3) = dt;
        Fmat(1, 4) = dt;
        Fmat(2, 5) = dt;
        return Fmat;
    }

    // Process noise (spec:L511-517)
    arma::mat Q(double dt) const {
        const double dt2 = dt * dt;
        const double dt3 = dt2 * dt;

        // Per-axis 2x2 block
        arma::mat22 Q1d;
        Q1d(0, 0) = q * dt3 / 3.0;
        Q1d(0, 1) = q * dt2 / 2.0;
        Q1d(1, 0) = q * dt2 / 2.0;
        Q1d(1, 1) = q * dt;

        // Block-diagonal 6x6
        arma::mat Qmat = arma::zeros(6, 6);
        // Axis 0: rows/cols {0, 3}
        Qmat(0, 0) = Q1d(0, 0);  Qmat(0, 3) = Q1d(0, 1);
        Qmat(3, 0) = Q1d(1, 0);  Qmat(3, 3) = Q1d(1, 1);
        // Axis 1: rows/cols {1, 4}
        Qmat(1, 1) = Q1d(0, 0);  Qmat(1, 4) = Q1d(0, 1);
        Qmat(4, 1) = Q1d(1, 0);  Qmat(4, 4) = Q1d(1, 1);
        // Axis 2: rows/cols {2, 5}
        Qmat(2, 2) = Q1d(0, 0);  Qmat(2, 5) = Q1d(0, 1);
        Qmat(5, 2) = Q1d(1, 0);  Qmat(5, 5) = Q1d(1, 1);

        return Qmat;
    }
};

// state_traits specialization for ConstantVelocity3D (Cartesian, Tag=void)
template <>
struct state_traits<ConstantVelocity3D<>> {
    static constexpr int kStateDim = 6;
    static constexpr bool kIsCartesianVelocity = true;
    static constexpr bool kIsAngleSpace = false;

    static std::array<arma::uword, 3> positionIndices() { return {{0, 1, 2}}; }

    static arma::vec3 velocity(const arma::vec& x) {
        return x.subvec(3, 5);
    }

    static arma::mat velocityJacobian(const arma::vec& /*x*/) {
        // Identity rows for Cartesian: [0 0 0 1 0 0; 0 0 0 0 1 0; 0 0 0 0 0 1]
        arma::mat J = arma::zeros(3, 6);
        J(0, 3) = 1.0;
        J(1, 4) = 1.0;
        J(2, 5) = 1.0;
        return J;
    }
};

}  // namespace stt

#endif  // STT_MODELS_MOTION_CONSTANT_VELOCITY_HPP
```

- [ ] **Step 5: Run test to verify it passes**

Run: `cd build && cmake .. && cmake --build . --target test_motion_models && ctest -R test_motion_models -V`
Expected: All tests PASS

- [ ] **Step 6: Commit**

```bash
git add include/stt/models/motion/constant_velocity.hpp tests/unit/test_motion_models.cpp tests/CMakeLists.txt
git commit -m "feat: add ConstantVelocity3D motion model with state_traits"
```

---

## Task 2: Cartesian Position Measurement Model

**Files:**
- Create: `include/stt/models/measurement/cartesian_position.hpp`
- Create: `tests/unit/test_measurement_models.cpp`
- Modify: `tests/CMakeLists.txt`

`CartesianPosition` is the only linear measurement model (spec:L663-671). `h(x) = Hx` where `H = [I_3, 0]`. Frame template parameter accepted for API consistency but has no effect.

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_measurement_models.cpp
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

// ── CartesianPosition Tests ──

TEST(CartesianPositionTest, MeasurementDimension) {
    // 3D: [x, y, z] (spec:L667)
    using MeasModel = CartesianPosition<NED>;
    EXPECT_EQ(MeasModel::kMeasDim, 3);
}

TEST(CartesianPositionTest, ObservationFunction) {
    // h(x) = [px, py, pz] — linear extraction (spec:L663-671)
    CartesianPosition<NED> meas;
    arma::vec x = {100, 200, 300, 10, 20, 30};
    TruthPlatform platform({0, 0, 0});
    arma::vec z = meas.template h<ConstantVelocity3D<>>(x, platform);
    EXPECT_EQ(z.n_rows, 3u);
    EXPECT_DOUBLE_EQ(z(0), 100.0);
    EXPECT_DOUBLE_EQ(z(1), 200.0);
    EXPECT_DOUBLE_EQ(z(2), 300.0);
}

TEST(CartesianPositionTest, Jacobian) {
    // H = [I_3, 0_{3x3}] (spec:L671)
    CartesianPosition<NED> meas;
    arma::vec x = {100, 200, 300, 10, 20, 30};
    TruthPlatform platform({0, 0, 0});
    arma::mat H = meas.template H<ConstantVelocity3D<>>(x, platform);
    EXPECT_EQ(H.n_rows, 3u);
    EXPECT_EQ(H.n_cols, 6u);

    arma::mat Hexpected = arma::zeros(3, 6);
    Hexpected(0, 0) = 1.0;
    Hexpected(1, 1) = 1.0;
    Hexpected(2, 2) = 1.0;
    EXPECT_NEAR(arma::norm(H - Hexpected, "fro"), 0.0, 1e-12);
}

TEST(CartesianPositionTest, IsLinear) {
    // h(x) = H * x for CartesianPosition
    CartesianPosition<NED> meas;
    arma::vec x = {100, 200, 300, 10, 20, 30};
    TruthPlatform platform({0, 0, 0});
    arma::vec hx = meas.template h<ConstantVelocity3D<>>(x, platform);
    arma::vec Hx = meas.template H<ConstantVelocity3D<>>(x, platform) * x;
    EXPECT_NEAR(arma::norm(hx - Hx), 0.0, 1e-12);
}
```

- [ ] **Step 2: Add test to CMakeLists.txt**

Add to `tests/CMakeLists.txt`:
```cmake
stt_add_test(test_measurement_models unit/test_measurement_models.cpp)
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cd build && cmake .. && cmake --build . --target test_measurement_models 2>&1 | head -20`
Expected: FAIL — `stt/models/measurement/cartesian_position.hpp` not found

- [ ] **Step 4: Write CartesianPosition implementation**

```cpp
// include/stt/models/measurement/cartesian_position.hpp
#ifndef STT_MODELS_MEASUREMENT_CARTESIAN_POSITION_HPP
#define STT_MODELS_MEASUREMENT_CARTESIAN_POSITION_HPP

// CartesianPosition — linear position measurement model.
//
// Extracts target Cartesian position: h(x) = Hx where H = [I_3, 0] (spec:L663-671).
// The only measurement model valid with KalmanFilter.
// Frame template parameter accepted for API consistency but has no effect (spec:L671).
//
// For AugmentedState<N>, H = [I_3, 0_{3×(n-3)}] — measurement is absolute position
// in the tracking frame, not relative to sensor (spec:L671).
//
// References:
//   Bar-Shalom, Li & Kirubarajan (2001) (spec:L1054)

#include <stt/models/motion/state_traits.hpp>
#include <armadillo>

namespace stt {

// Measurement model templated on Frame only (spec:L33-35).
// h()/H() are template member functions taking MotionModel as a template
// parameter — the filter provides MotionModel when calling these methods.
// This keeps the user-facing API as `CartesianPosition<NED>` while giving
// h()/H() access to state_traits<MotionModel> at call time.
template <typename Frame>
struct CartesianPosition {
    static constexpr int kMeasDim = 3;

    // h(x, platform) = [px, py, pz] — linear extraction
    // MotionModel template parameter provided by the filter when calling.
    template <typename MotionModel, typename Platform>
    arma::vec h(const arma::vec& x, const Platform& /*platform*/) const {
        auto idx = state_traits<MotionModel>::positionIndices();
        return {x(idx[0]), x(idx[1]), x(idx[2])};
    }

    // H(x, platform) = [I_3, 0] selection matrix
    template <typename MotionModel, typename Platform>
    arma::mat H(const arma::vec& x, const Platform& /*platform*/) const {
        const arma::uword n = x.n_rows;
        arma::mat Hmat = arma::zeros(3, n);
        auto idx = state_traits<MotionModel>::positionIndices();
        Hmat(0, idx[0]) = 1.0;
        Hmat(1, idx[1]) = 1.0;
        Hmat(2, idx[2]) = 1.0;
        return Hmat;
    }

    // Platform Jacobian — not needed for CartesianPosition (absolute position)
    template <typename MotionModel, typename Platform>
    arma::mat Jp(const arma::vec& /*x*/, const Platform& /*platform*/) const {
        return arma::zeros(3, 3);
    }

    std::vector<bool> isAngularComponent() const {
        return {false, false, false};
    }
};

}  // namespace stt

#endif  // STT_MODELS_MEASUREMENT_CARTESIAN_POSITION_HPP
```

- [ ] **Step 5: Run test to verify it passes**

Run: `cd build && cmake .. && cmake --build . --target test_measurement_models && ctest -R test_measurement_models -V`
Expected: All tests PASS

- [ ] **Step 6: Commit**

```bash
git add include/stt/models/measurement/cartesian_position.hpp tests/unit/test_measurement_models.cpp tests/CMakeLists.txt
git commit -m "feat: add CartesianPosition linear measurement model"
```

---

## Task 3: Filter Base (CRTP) and Kalman Filter

**Files:**
- Create: `include/stt/filters/filter_base.hpp`
- Create: `include/stt/filters/kalman_filter.hpp`
- Create: `tests/unit/test_kalman_filter.cpp`
- Modify: `tests/CMakeLists.txt`

The filter base provides the common API: `setState()`, `getState()`, `getCovariance()`, `predict()`, `update()`, innovation statistics (spec:L169-183, L808). The Kalman Filter is the standard linear predict/update with Joseph-form covariance update (spec:L216-218, L805).

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_kalman_filter.cpp
#include <stt/filters/kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>

using namespace stt;

using KF_CV_Cart = KalmanFilter<ConstantVelocity3D<>, CartesianPosition<NED>>;

TEST(KalmanFilterTest, Construction) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);
    // Should construct without error
}

TEST(KalmanFilterTest, SetAndGetState) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);

    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);

    EXPECT_NEAR(arma::norm(tracker.getState() - x0), 0.0, 1e-12);
    EXPECT_NEAR(arma::norm(tracker.getCovariance() - P0, "fro"), 0.0, 1e-12);
}

TEST(KalmanFilterTest, PredictUpdatesState) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);

    arma::vec x0 = {0, 0, 0, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);

    tracker.predict(1.0);
    arma::vec xp = tracker.getState();
    // Position should advance by velocity * dt
    EXPECT_NEAR(xp(0), 10.0, 1e-12);
    EXPECT_NEAR(xp(1), 20.0, 1e-12);
    EXPECT_NEAR(xp(2), 30.0, 1e-12);
    // Velocity unchanged
    EXPECT_NEAR(xp(3), 10.0, 1e-12);
    EXPECT_NEAR(xp(4), 20.0, 1e-12);
    EXPECT_NEAR(xp(5), 30.0, 1e-12);
}

TEST(KalmanFilterTest, PredictGrowsCovariance) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);

    arma::vec x0 = {0, 0, 0, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);

    arma::mat P_before = tracker.getCovariance();
    tracker.predict(1.0);
    arma::mat P_after = tracker.getCovariance();

    // Covariance should grow (trace increases with Q addition)
    EXPECT_GT(arma::trace(P_after), arma::trace(P_before));
}

TEST(KalmanFilterTest, CovarianceSymmetryAfterPredict) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6) * 100.0);
    tracker.predict(0.5);
    arma::mat P = tracker.getCovariance();
    EXPECT_NEAR(arma::norm(P - P.t(), "fro"), 0.0, 1e-12);
}

TEST(KalmanFilterTest, UpdateReducesCovariance) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);

    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    tracker.predict(1.0);

    arma::mat P_before = tracker.getCovariance();

    arma::vec z = {110, 220, 330};
    arma::mat R = arma::eye(3, 3) * 10.0;
    TruthPlatform platform({0, 0, 0});
    tracker.update(z, R, platform);

    arma::mat P_after = tracker.getCovariance();
    // Update should reduce uncertainty
    EXPECT_LT(arma::trace(P_after), arma::trace(P_before));
}

TEST(KalmanFilterTest, CovarianceSymmetryAfterUpdate) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);

    arma::vec z = {1, 2, 3};
    arma::mat R = arma::eye(3, 3) * 10.0;
    TruthPlatform platform({0, 0, 0});
    tracker.update(z, R, platform);

    arma::mat P = tracker.getCovariance();
    // Joseph form guarantees symmetry (spec:L805)
    EXPECT_NEAR(arma::norm(P - P.t(), "fro"), 0.0, 1e-12);
}

TEST(KalmanFilterTest, InnovationStatistics) {
    // Innovation = z - H*x_predicted, S = H*P*H' + R (spec:L808)
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);

    arma::vec x0 = {100, 200, 300, 0, 0, 0};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    tracker.predict(1.0);

    arma::vec z = {110, 210, 310};
    arma::mat R = arma::eye(3, 3) * 10.0;
    TruthPlatform platform({0, 0, 0});
    tracker.update(z, R, platform);

    arma::vec innov = tracker.getInnovation();
    EXPECT_EQ(innov.n_rows, 3u);
    // Innovation should be z - h(x_pred) = [110-100, 210-200, 310-300] = [10, 10, 10]
    EXPECT_NEAR(innov(0), 10.0, 1e-10);
    EXPECT_NEAR(innov(1), 10.0, 1e-10);
    EXPECT_NEAR(innov(2), 10.0, 1e-10);

    arma::mat S = tracker.getInnovationCovariance();
    EXPECT_EQ(S.n_rows, 3u);
    EXPECT_EQ(S.n_cols, 3u);
    // S should be symmetric
    EXPECT_NEAR(arma::norm(S - S.t(), "fro"), 0.0, 1e-12);

    double d2 = tracker.getInnovationDistance();
    // d² = innov' * S^{-1} * innov, should be positive
    EXPECT_GT(d2, 0.0);
}

TEST(KalmanFilterTest, InnovationBeforeFirstUpdate) {
    // Before first update, returns zero (spec:L808)
    KFParams<ConstantVelocity3D<>> params;
    KF_CV_Cart tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6));

    arma::vec innov = tracker.getInnovation();
    EXPECT_NEAR(arma::norm(innov), 0.0, 1e-12);
}

TEST(KalmanFilterTest, UpdateAtOriginSensor) {
    // update(z, R) without platform assumes sensor at origin (spec:L176)
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);

    arma::vec z = {1, 2, 3};
    arma::mat R = arma::eye(3, 3) * 10.0;
    tracker.update(z, R);

    // Should work without error, state should move toward measurement
    arma::vec x = tracker.getState();
    EXPECT_GT(x(0), 0.0);  // moved toward z
}

TEST(KalmanFilterTest, MultiplePredictUpdateCycles) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);

    arma::vec x0 = {0, 0, 0, 10, 0, 0};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 1.0;

    for (arma::uword i = 1; i <= 10; ++i) {
        tracker.predict(1.0);
        arma::vec z = {10.0 * i, 0, 0};  // true position along x-axis
        tracker.update(z, R, platform);
    }

    arma::vec x = tracker.getState();
    // Should converge near true trajectory
    EXPECT_NEAR(x(0), 100.0, 10.0);
    EXPECT_NEAR(x(3), 10.0, 5.0);  // velocity estimate near 10

    // Covariance should be much smaller than initial
    arma::mat P = tracker.getCovariance();
    EXPECT_LT(arma::trace(P), arma::trace(P0));
}

TEST(KalmanFilterTest, CovariancePositiveDefiniteAfterManyCycles) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 0.1;
    KF_CV_Cart tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6) * 1000.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 1.0;

    for (arma::uword i = 0; i < 100; ++i) {
        tracker.predict(0.1);
        tracker.update({1.0 * i, 0, 0}, R, platform);
    }

    // Verify PD via Cholesky
    arma::mat P = tracker.getCovariance();
    arma::mat L;
    EXPECT_TRUE(arma::chol(L, P, "lower"));
}
```

- [ ] **Step 2: Add test to CMakeLists.txt**

Add to `tests/CMakeLists.txt`:
```cmake
stt_add_test(test_kalman_filter unit/test_kalman_filter.cpp)
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cd build && cmake .. && cmake --build . --target test_kalman_filter 2>&1 | head -20`
Expected: FAIL — `stt/filters/kalman_filter.hpp` not found

- [ ] **Step 4: Write filter_base CRTP implementation**

```cpp
// include/stt/filters/filter_base.hpp
#ifndef STT_FILTERS_FILTER_BASE_HPP
#define STT_FILTERS_FILTER_BASE_HPP

// CRTP filter base class.
//
// Provides the common API: setState(), getState(), getCovariance(),
// predict(), update(), innovation statistics (spec:L169-183).
//
// The Derived class provides:
//   predictImpl(dt) — state prediction
//   updateImpl(z, R, platform) — measurement update
//   predictImpl(dt, platform) — prediction with platform (for AngleSpaceState)
//
// References:
//   Kalman (1960) (spec:L1052)
//   Bar-Shalom, Li & Kirubarajan (2001) (spec:L1054)

#include <stt/models/motion/state_traits.hpp>
#include <stt/platform/truth_platform.hpp>
#include <stt/platform/none_platform.hpp>
#include <armadillo>
#include <stdexcept>

namespace stt {

template <typename Derived, typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class FilterBase {
public:
    static constexpr int kStateDim = state_traits<MotionModel>::kStateDim;
    static constexpr int kMeasDim = MeasurementModel::kMeasDim;

    // State access (spec:L181-183)
    void setState(const arma::vec& x, const arma::mat& P) {
        x_ = x;
        P_ = P;
        initialized_ = true;
    }

    const arma::vec& getState() const { return x_; }
    const arma::mat& getCovariance() const { return P_; }

    // Predict (spec:L173-174)
    void predict(double dt) {
        static_cast<Derived*>(this)->predictImpl(dt);
    }

    template <typename Platform>
    void predict(double dt, const Platform& platform) {
        static_cast<Derived*>(this)->predictImpl(dt, platform);
    }

    // Update — with platform (spec:L176)
    template <typename Platform>
    void update(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        static_cast<Derived*>(this)->updateImpl(z, R, platform);
    }

    // Update — sensor at origin (spec:L175)
    void update(const arma::vec& z, const arma::mat& R) {
        TruthPlatform origin;
        update(z, R, origin);
    }

    // Innovation statistics (spec:L808)
    const arma::vec& getInnovation() const { return innovation_; }
    const arma::mat& getInnovationCovariance() const { return S_; }

    double getInnovationDistance() const {
        if (innovation_.n_rows == 0) return 0.0;
        arma::vec d = arma::solve(S_, innovation_);
        return arma::dot(innovation_, d);
    }

    // Innovation gating (spec:L813-821)
    template <typename Platform>
    double gate(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        // MotionModel passed as template arg to measurement model methods
        arma::mat H = measModel_.template H<MotionModel>(x_, platform);
        arma::vec z_pred = measModel_.template h<MotionModel>(x_, platform);
        arma::vec innov = z - z_pred;
        // Wrap angular components of innovation (spec:L720-731)
        auto isAngle = measModel_.isAngularComponent();
        for (size_t i = 0; i < isAngle.size(); ++i) {
            if (isAngle[i]) {
                innov(i) = AngleWrap<double>(z(i)) - AngleWrap<double>(z_pred(i));
            }
        }
        arma::mat S = H * P_ * H.t() + R;
        return arma::dot(innov, arma::solve(S, innov));
    }

    template <typename Platform>
    bool gatedUpdate(const arma::vec& z, const arma::mat& R,
                     const Platform& platform, double threshold) {
        double d2 = gate(z, R, platform);
        if (d2 < threshold) {
            update(z, R, platform);
            return true;
        }
        return false;
    }

protected:
    arma::vec x_;
    arma::mat P_;
    bool initialized_ = false;

    // Innovation storage
    arma::vec innovation_;
    arma::mat S_;

    // Motion model instance
    MotionModel motionModel_;

    // Measurement model instance
    MeasurementModel measModel_;

    // Symmetry enforcement (spec:L806)
    void enforceSymmetry() {
        P_ = (P_ + P_.t()) / 2.0;
    }

    FilterBase() : innovation_(arma::zeros(kMeasDim)), S_(arma::zeros(kMeasDim, kMeasDim)) {}

    // Movable but not copyable (spec:L24 — particle filters hold large state)
    FilterBase(const FilterBase&) = delete;
    FilterBase& operator=(const FilterBase&) = delete;
    FilterBase(FilterBase&&) = default;
    FilterBase& operator=(FilterBase&&) = default;
};

}  // namespace stt

#endif  // STT_FILTERS_FILTER_BASE_HPP
```

- [ ] **Step 5: Write Kalman Filter implementation**

```cpp
// include/stt/filters/kalman_filter.hpp
#ifndef STT_FILTERS_KALMAN_FILTER_HPP
#define STT_FILTERS_KALMAN_FILTER_HPP

// Standard linear Kalman filter (spec:L216-218).
//
// Requires both linear motion and linear measurement models.
// Uses Joseph stabilized covariance update: P = (I-KH)P(I-KH)' + KRK' (spec:L805).
// Symmetry enforcement after predict and update (spec:L806).
//
// References:
//   Kalman (1960) "A New Approach to Linear Filtering and Prediction Problems" (spec:L1052)

#include <stt/filters/filter_base.hpp>
#include <armadillo>

namespace stt {

// Params struct for KF, templated on motion model (spec:L123-166).
// Design: Inherits from MotionModel to surface motion model parameter fields
// at the top level, matching the spec API: `params.q = 1.0` (spec:L127).
// The filter constructor copies this into motionModel_ via static_cast.
// All XxxParams structs (KFParams, EKFParams, UKFParams, etc.) follow this pattern.
// Also holds filter-level and frame-level params.
template <typename MotionModel>
struct KFParams : public MotionModel {
    double refLat = 0.0;   // NED/ENU reference point (spec:L164)
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;  // (spec:L163)
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class KalmanFilter
    : public FilterBase<KalmanFilter<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    using Base = FilterBase<KalmanFilter, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit KalmanFilter(const KFParams<MotionModel>& params) {
        // KFParams inherits from MotionModel, so we can copy-assign directly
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
    void predictImpl(double dt, const Platform& /*platform*/) {
        // For linear Cartesian models, platform is ignored (spec:L174)
        predictImpl(dt);
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        // Pass MotionModel as template arg to measurement model (spec:L636-638)
        arma::mat H = Base::measModel_.template H<MotionModel>(Base::x_, platform);
        arma::vec z_pred = Base::measModel_.template h<MotionModel>(Base::x_, platform);

        // Innovation (spec:L808)
        Base::innovation_ = z - z_pred;

        // Innovation covariance
        Base::S_ = H * Base::P_ * H.t() + R;

        // Kalman gain via arma::solve (spec:L807 — no explicit inversion)
        // K = P * H^T * S^{-1}  computed as  K = (S \ (H * P^T))^T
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

#endif  // STT_FILTERS_KALMAN_FILTER_HPP
```

- [ ] **Step 6: Run test to verify it passes**

Run: `cd build && cmake .. && cmake --build . --target test_kalman_filter && ctest -R test_kalman_filter -V`
Expected: All tests PASS

- [ ] **Step 7: Commit**

```bash
git add include/stt/filters/filter_base.hpp include/stt/filters/kalman_filter.hpp tests/unit/test_kalman_filter.cpp tests/CMakeLists.txt
git commit -m "feat: add CRTP filter base and Kalman filter with Joseph-form update"
```

---

## Task 4: End-to-End KF Integration Test

**Files:**
- Create: `tests/integration/test_ekf_cv_azelr_ned.cpp` (placeholder — this will be expanded in Stage 3; for now we test the linear path)

Actually, this integration test will use the KF + CV + CartesianPosition path since that's all we have.

- Modify: `tests/CMakeLists.txt`

- [ ] **Step 1: Write a small integration test**

```cpp
// tests/integration/test_ekf_cv_azelr_ned.cpp
// This file will be expanded in Stage 3 with EKF + AzElRange.
// For now, verify KF + CV + CartesianPosition end-to-end.
#include <stt/filters/kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>

using namespace stt;

TEST(IntegrationKFCVCartNED, TrackConverges) {
    // Simulate a target moving at constant velocity in NED
    // KF should converge to true trajectory
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;

    KalmanFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    // True initial state: pos=[0,0,0], vel=[10,5,-2] m/s
    arma::vec x_true = {0, 0, 0, 10, 5, -2};

    // Initialize tracker with noisy estimate
    arma::vec x0 = {5, -3, 2, 8, 7, 0};  // noisy initial
    arma::mat P0 = arma::eye(6, 6) * 500.0;
    tracker.setState(x0, P0);

    double dt = 0.1;
    arma::mat R = arma::eye(3, 3) * 25.0;  // 5m std dev
    TruthPlatform platform({0, 0, 0});

    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 100; ++k) {
        // Propagate truth
        x_true(0) += x_true(3) * dt;
        x_true(1) += x_true(4) * dt;
        x_true(2) += x_true(5) * dt;

        // Noisy measurement
        arma::vec z = x_true.subvec(0, 2) + arma::randn(3) * 5.0;

        tracker.predict(dt);
        tracker.update(z, R, platform);
    }

    arma::vec x_est = tracker.getState();

    // Position error should be small (< 10m)
    double pos_err = arma::norm(x_est.subvec(0, 2) - x_true.subvec(0, 2));
    EXPECT_LT(pos_err, 10.0);

    // Velocity error should be small (< 3 m/s)
    double vel_err = arma::norm(x_est.subvec(3, 5) - x_true.subvec(3, 5));
    EXPECT_LT(vel_err, 3.0);
}
```

- [ ] **Step 2: Add integration test to CMakeLists.txt**

Add to `tests/CMakeLists.txt`:
```cmake
stt_add_test(test_integration_kf_cv unit/test_kalman_filter.cpp)
# Integration tests
stt_add_test(test_ekf_cv_azelr_ned integration/test_ekf_cv_azelr_ned.cpp)
```

Wait — the integration test target should be separate. Fix:
```cmake
stt_add_test(test_ekf_cv_azelr_ned integration/test_ekf_cv_azelr_ned.cpp)
```

- [ ] **Step 3: Run integration test**

Run: `cd build && cmake .. && cmake --build . --target test_ekf_cv_azelr_ned && ctest -R test_ekf_cv_azelr_ned -V`
Expected: PASS — KF converges on constant velocity target

- [ ] **Step 4: Commit**

```bash
git add tests/integration/test_ekf_cv_azelr_ned.cpp tests/CMakeLists.txt
git commit -m "test: add KF + CV + CartesianPosition integration test"
```

---

## End of Stage 2

After completing all tasks, the project should:
1. Have a working CRTP filter base with predict/update/getters
2. Have a working Kalman Filter with Joseph-form covariance update
3. Have the ConstantVelocity3D motion model with state_traits
4. Have the CartesianPosition linear measurement model
5. Pass unit tests for KF, CV, CartesianPosition
6. Pass an integration test showing KF convergence on a simulated target
7. All innovation statistics (innovation, S, Mahalanobis distance) working

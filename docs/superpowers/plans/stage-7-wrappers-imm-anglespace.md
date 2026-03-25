# Stage 7: Filter Wrappers, IMM & AngleSpaceState

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the PDAF and OOSM filter wrappers, the IMM meta-motion-model, and the AngleSpaceState tracking variants. This adds the most complex components in the library.

**Architecture:** PDAF wraps any base filter for single-target tracking in clutter (spec:L392-429). OOSM wraps any Kalman-family filter for out-of-sequence measurements (spec:L431-454). IMM is a meta-motion-model running multiple sub-models with Markov switching (spec:L586-631). AngleSpaceState is a tag that transforms motion models to operate in sensor-relative angle/range coordinates (spec:L82-102).

**Tech Stack:** C++11, Armadillo, Google Test

**Spec Reference:** `docs/superpowers/specs/2026-03-22-single-target-trackers-design.md`

**Depends on:** Stage 6 (Particle Filters)

---

## File Structure

| File | Responsibility |
|------|---------------|
| `include/stt/filters/pdaf.hpp` | PDAF wrapper (spec:L392-429) |
| `include/stt/filters/oosm.hpp` | OOSM wrapper (spec:L431-454) |
| `include/stt/models/motion/imm.hpp` | IMM<Models...> meta-motion-model (spec:L586-631) |
| `include/stt/models/motion/angle_space_state.hpp` | AngleSpaceState tag + predict transforms (spec:L82-102) |
| `tests/unit/test_pdaf.cpp` | PDAF tests |
| `tests/unit/test_oosm.cpp` | OOSM tests |
| `tests/integration/test_pdaf_clutter.cpp` | PDAF integration in clutter |
| `tests/integration/test_oosm_delayed.cpp` | OOSM integration with delayed measurements |
| `tests/integration/test_ukf_imm_azel_ecef.cpp` | IMM integration |

---

## Task 1: PDAF (Probabilistic Data Association Filter)

**Files:**
- Create: `include/stt/filters/pdaf.hpp`
- Create: `tests/unit/test_pdaf.cpp`
- Create: `tests/integration/test_pdaf_clutter.cpp`
- Modify: `tests/CMakeLists.txt`

PDAF wraps any base filter type (spec:L392-397). Provides `update()` (single measurement, certainty association) and `updatePDA()` (multiple candidates with association probabilities, spec:L399-401). Association probabilities `beta_i` computed from Gaussian likelihoods and missed-detection hypothesis (spec:L422-429).

Combined update (spec:L410-416):
```
innovation_combined = sum(beta_i * nu_i)
x_updated = x_predicted + K * innovation_combined
P_updated = beta_0 * P_predicted + (1-beta_0) * P_kf + P_spread
```

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_pdaf.cpp
#include <stt/filters/pdaf.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

using PDAF_EKF = PDAF<EKF<ConstantVelocity3D<>, AzElRange<NED>>>;

TEST(PDAFTest, Construction) {
    // PDAF/OOSM use the base filter's params struct with additional fields
    // for wrapper-specific parameters (spec:L161-162). The params struct is
    // EKFParams<MotionModel> with PDAF fields added (detectionProbability,
    // clutterDensity, pdaGateThreshold).
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.detectionProbability = 0.9;
    params.clutterDensity = 1e-6;
    params.pdaGateThreshold = 9.21;
    PDAF_EKF tracker(params);
}

TEST(PDAFTest, SingleMeasurementUpdate) {
    // update(z, R, platform) should work as standard filter update (spec:L400)
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.detectionProbability = 0.9;
    params.clutterDensity = 1e-6;
    params.pdaGateThreshold = 9.21;
    PDAF_EKF tracker(params);

    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    tracker.predict(1.0);

    arma::vec x = tracker.getState();
    double r = arma::norm(x.subvec(0, 2));
    double az = std::atan2(x(1), x(0));
    double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
    tracker.update({az, el, r}, arma::diagmat(arma::vec({0.001, 0.001, 10.0})),
                   TruthPlatform({0, 0, 0}));

    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(PDAFTest, MultipleCandidates) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.detectionProbability = 0.9;
    params.clutterDensity = 1e-6;
    params.pdaGateThreshold = 16.0;
    PDAF_EKF tracker(params);

    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    tracker.predict(1.0);

    arma::vec x = tracker.getState();
    double r = arma::norm(x.subvec(0, 2));
    double az = std::atan2(x(1), x(0));
    double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));

    std::vector<arma::vec> candidates = {
        {az + 0.001, el + 0.001, r + 5.0},    // close to predicted
        {az + 0.05, el - 0.03, r + 50.0},     // clutter
        {az - 0.02, el + 0.01, r - 20.0},     // another candidate
    };

    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    tracker.updatePDA(candidates, R, TruthPlatform({0, 0, 0}));

    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(PDAFTest, EmptyCandidatesMissedDetection) {
    // Empty candidates = missed detection: state unchanged, P unchanged (spec:L401)
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.detectionProbability = 0.9;
    params.clutterDensity = 1e-6;
    PDAF_EKF tracker(params);

    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    tracker.predict(1.0);

    arma::vec x_before = tracker.getState();
    arma::mat P_before = tracker.getCovariance();

    std::vector<arma::vec> candidates;  // empty
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    tracker.updatePDA(candidates, R, TruthPlatform({0, 0, 0}));

    EXPECT_NEAR(arma::norm(tracker.getState() - x_before), 0.0, 1e-12);
    EXPECT_NEAR(arma::norm(tracker.getCovariance() - P_before, "fro"), 0.0, 1e-12);
}

TEST(PDAFTest, GateMethod) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.pdaGateThreshold = 9.21;
    PDAF_EKF tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    tracker.predict(1.0);

    arma::vec x = tracker.getState();
    double r = arma::norm(x.subvec(0, 2));
    double az = std::atan2(x(1), x(0));
    double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));

    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    // Close measurement should pass gate
    double d2_close = tracker.gate({az + 0.0001, el + 0.0001, r + 1.0}, R, TruthPlatform({0, 0, 0}));
    EXPECT_LT(d2_close, 9.21);

    // Far measurement should fail gate
    double d2_far = tracker.gate({az + 1.0, el + 1.0, r + 1000.0}, R, TruthPlatform({0, 0, 0}));
    EXPECT_GT(d2_far, 9.21);
}
```

- [ ] **Step 2: Write PDAF implementation**

Following spec:L392-429. Key components:
- `updatePDA()`: compute `beta_i` association probabilities, combined innovation, spread-of-means
- Association probabilities require `P_G` — the gate probability computed as the chi-squared CDF at `pdaGateThreshold` with `kMeasDim` degrees of freedom (spec:L420,L427). This enters the `b_0` missed-detection term.
- `P_kf` in the combined covariance update must use the Joseph-stabilized form (spec:L416): `P_kf = (I-K*H)*P_pred*(I-K*H)^T + K*R*K^T`
- Gate method delegates to base filter's `gate()`
- `getGateVolume()`: `c_d * gamma^{d/2} * sqrt(det(S))` (spec:L420)

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

```bash
git add include/stt/filters/pdaf.hpp tests/unit/test_pdaf.cpp tests/integration/test_pdaf_clutter.cpp tests/CMakeLists.txt
git commit -m "feat: add PDAF wrapper for single-target tracking in clutter"
```

---

## Task 2: OOSM (Out-of-Sequence Measurement Handler)

**Files:**
- Create: `include/stt/filters/oosm.hpp`
- Create: `tests/unit/test_oosm.cpp`
- Create: `tests/integration/test_oosm_delayed.cpp`
- Modify: `tests/CMakeLists.txt`

OOSM wraps any Kalman-family base filter (spec:L431-454). Stores sliding window of state predictions. `updateOOSM(z_late, R_late, t_late, platform_late)` applies measurements retroactively using ASD method (spec:L438-443). Cross-covariance `P_{k+1,k}` stored per history entry for retrodiction (spec:L448).

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_oosm.cpp
#include <stt/filters/oosm.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>

using namespace stt;

using OOSM_EKF = OOSM<EKF<ConstantVelocity3D<>, AzElRange<NED>>>;

TEST(OOSMTest, Construction) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxLag = 5.0;
    params.historyDepth = 50;
    OOSM_EKF tracker(params);
}

TEST(OOSMTest, NormalUpdateStillWorks) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxLag = 5.0;
    params.historyDepth = 50;
    OOSM_EKF tracker(params);

    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    tracker.predict(1.0);

    arma::vec x = tracker.getState();
    double r = arma::norm(x.subvec(0, 2));
    double az = std::atan2(x(1), x(0));
    double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
    tracker.update({az, el, r}, arma::diagmat(arma::vec({0.001, 0.001, 10.0})),
                   TruthPlatform({0, 0, 0}));
    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(OOSMTest, LateMessageRetroactive) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxLag = 10.0;
    params.historyDepth = 100;
    OOSM_EKF tracker(params);

    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    // Advance to t=5
    for (arma::uword i = 0; i < 5; ++i) {
        tracker.predict(1.0);
        arma::vec x = tracker.getState();
        double r = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        tracker.update({az, el, r}, R, platform);
    }

    arma::vec x_before = tracker.getState();

    // Late measurement from t=2
    tracker.updateOOSM({0.5, -0.2, 5800.0}, R, 2.0, platform);

    // State should have changed (retroactive correction propagated forward)
    EXPECT_GT(arma::norm(tracker.getState() - x_before), 1e-6);
    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(OOSMTest, TooOldMessageDiscarded) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxLag = 3.0;
    params.historyDepth = 50;
    OOSM_EKF tracker(params);

    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    for (arma::uword i = 0; i < 10; ++i) tracker.predict(1.0);

    arma::vec x_before = tracker.getState();

    // Measurement from t=2, but maxLag=3 and current time=10 -> too old, discarded
    tracker.updateOOSM({0.5, -0.2, 5800.0}, R, 2.0, platform);

    // State should be unchanged
    EXPECT_NEAR(arma::norm(tracker.getState() - x_before), 0.0, 1e-12);
}
```

- [ ] **Step 2: Write OOSM implementation**

Following spec:L431-454. Key components:
- Internal clock, advanced by `predict(dt)`
- History window storing pre/post predict state, covariance, Jacobians/cross-covariance
- `updateOOSM()`: find history entry, sub-interval predict, apply ASD retrodiction
- Multi-step cross-covariance chaining (spec:L450)
- Compatibility static_asserts (spec:L452-454)

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

```bash
git add include/stt/filters/oosm.hpp tests/unit/test_oosm.cpp tests/integration/test_oosm_delayed.cpp tests/CMakeLists.txt
git commit -m "feat: add OOSM wrapper for out-of-sequence measurements"
```

---

## Task 3: IMM (Interacting Multiple Model)

**Files:**
- Create: `include/stt/models/motion/imm.hpp`
- Modify: `tests/unit/test_motion_models.cpp`
- Create: `tests/integration/test_ukf_imm_azel_ecef.cpp`
- Modify: `tests/CMakeLists.txt`

IMM is a meta-motion-model (spec:L586-631). Variadic template `IMM<Models...>`. Manages sub-models and mixing weights. Follows the Blom & Bar-Shalom algorithm: interact, filter, update weights, combine (spec:L599-623).

State dimension mismatch handled via projection matrices and `immDefaultVariance` (spec:L625). CTRV uses nonlinear conversion at interaction boundaries (spec:L627). `getModelProbabilities()` returns current weights (spec:L631).

- [ ] **Step 1: Write the failing test**

```cpp
// tests/integration/test_ukf_imm_azel_ecef.cpp
#include <stt/filters/unscented_kalman_filter.hpp>
#include <stt/models/motion/imm.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/motion/constant_acceleration.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

// IMM takes instantiated model types (with default Tag):
using MyIMM = IMM<ConstantVelocity3D<>, ConstantAcceleration3D<>>;

TEST(IMMTest, Construction) {
    UKFParams<MyIMM> params;
    // Per-sub-model params set via IMM's tuple-like access (spec:L596-598)
    // IMM<CV, CA> inherits from both, each with its own q field.
    // Sub-model params are set individually:
    params.template subModelParams<0>().q = 1.0;   // CV process noise
    params.template subModelParams<1>().q = 0.5;   // CA jerk noise
    params.transitionMatrix = {{0.98, 0.02}, {0.02, 0.98}};
    params.initialProbs = {0.9, 0.1};
    UKF<MyIMM, AzElRange<NED>> tracker(params);
}

TEST(IMMTest, ModelProbabilities) {
    UKFParams<MyIMM> params;
    params.transitionMatrix = {{0.98, 0.02}, {0.02, 0.98}};
    params.initialProbs = {0.9, 0.1};
    UKF<MyIMM, AzElRange<NED>> tracker(params);
    // IMM<CV, CA> common state is 9D (max of CV=6, CA=9) (spec:L625)
    // Unmapped states (acceleration for CV) get immDefaultVariance
    arma::vec x0 = {5000, 3000, -1000, 10, 5, -2, 0, 0, 0};  // 9D with zero accel
    tracker.setState(x0, arma::eye(9, 9) * 500.0);

    arma::vec probs = tracker.getModelProbabilities();
    EXPECT_EQ(probs.n_rows, 2u);
    EXPECT_NEAR(probs(0), 0.9, 1e-12);
    EXPECT_NEAR(probs(1), 0.1, 1e-12);
    EXPECT_NEAR(arma::sum(probs), 1.0, 1e-12);
}

TEST(IMMTest, PredictUpdateCycle) {
    UKFParams<MyIMM> params;
    params.transitionMatrix = {{0.98, 0.02}, {0.02, 0.98}};
    params.initialProbs = {0.9, 0.1};
    UKF<MyIMM, AzElRange<NED>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2, 0, 0, 0}, arma::eye(9, 9) * 500.0);  // 9D for IMM<CV,CA>

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    for (arma::uword i = 0; i < 10; ++i) {
        tracker.predict(1.0);
        arma::vec x = tracker.getState();
        double r = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        tracker.update({az, el, r}, R, platform);
    }

    EXPECT_TRUE(tracker.getState().is_finite());
    arma::vec probs = tracker.getModelProbabilities();
    EXPECT_NEAR(arma::sum(probs), 1.0, 1e-10);
}

TEST(IMMTest, ManeuverDetection) {
    // During constant velocity, CV model should dominate
    // After introducing acceleration, CA model probability should increase
    UKFParams<MyIMM> params;
    params.transitionMatrix = {{0.98, 0.02}, {0.02, 0.98}};
    params.initialProbs = {0.9, 0.1};
    UKF<MyIMM, AzElRange<NED>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, 0, 0, 0, 0}, arma::eye(9, 9) * 500.0);  // 9D for IMM<CV,CA>

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    arma::vec x_true = {5000, 3000, -1000, 10, 5, 0, 0, 0, 0};  // 9D truth

    // Phase 1: constant velocity
    for (arma::uword i = 0; i < 20; ++i) {
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 1.0;
        tracker.predict(1.0);
        double r = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0)+x_true(1)*x_true(1)));
        tracker.update({az, el, r}, R, platform);
    }

    double cv_prob_steady = tracker.getModelProbabilities()(0);
    EXPECT_GT(cv_prob_steady, 0.5);  // CV should dominate during steady state

    // Phase 2: maneuver (add acceleration)
    for (arma::uword i = 0; i < 10; ++i) {
        x_true.subvec(3, 5) += arma::vec({2, -1, 0.5}) * 1.0;  // accelerate
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 1.0;
        tracker.predict(1.0);
        double r = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0)+x_true(1)*x_true(1)));
        tracker.update({az, el, r}, R, platform);
    }

    double ca_prob_maneuver = tracker.getModelProbabilities()(1);
    // CA probability should have increased during maneuver
    EXPECT_GT(ca_prob_maneuver, 0.2);
}
```

- [ ] **Step 2: Write IMM implementation**

**IMM Params Design:** The `IMM<Models...>` struct stores a `std::tuple<Models...>` of sub-model instances. The params struct `UKFParams<IMM<Models...>>` inherits from `IMM<Models...>`, which gives access to the sub-model tuple. A `subModelParams<N>()` accessor returns a reference to the N-th sub-model instance, allowing per-sub-model parameter setting: `params.template subModelParams<0>().q = 1.0`. The IMM also stores `transitionMatrix`, `initialProbs`, and `immDefaultVariance` as direct fields.

The IMM implementation is the most complex component. Key aspects from spec:L599-631:
- Variadic template for sub-models
- Common state space sizing and projection matrices
- Interaction/mixing step with spread-of-means (spec:L600-605)
- Per-sub-model predict/update
- Model probability update via Bayes' rule (spec:L607)
- Combination step (spec:L608)
- CTRV nonlinear conversion at interaction boundaries (spec:L627)
- `ExtraState` for CTRV omega (spec:L627)

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

```bash
git add include/stt/models/motion/imm.hpp tests/unit/test_motion_models.cpp tests/integration/test_ukf_imm_azel_ecef.cpp tests/CMakeLists.txt
git commit -m "feat: add IMM meta-motion-model with Blom & Bar-Shalom algorithm"
```

---

## Task 4: AngleSpaceState

**Files:**
- Create: `include/stt/models/motion/angle_space_state.hpp`
- Modify: `tests/unit/test_motion_models.cpp`
- Modify: `tests/unit/test_measurement_models.cpp`

`AngleSpaceState` is a tag on motion models (e.g., `ConstantVelocity3D<AngleSpaceState>`, spec:L82-102). Switches `f(x, dt)` and `F(x, dt)` to operate in angle-space coordinates: converts to Cartesian, propagates, converts back (spec:L96). Requires platform position for predict (spec:L96).

6-state: `[az, el, r, az_dot, el_dot, r_dot]` (spec:L84-87)
9-state: `[az, el, r, az_dot, el_dot, r_dot, az_ddot, el_ddot, r_ddot]` (spec:L89-92)

Measurement models detect `AngleSpaceState` via `state_traits` and use direct-extraction paths (spec:L735-757). Process noise Q transformed to angle space (spec:L100).

- [ ] **Step 1: Write the failing test**

```cpp
// Add to tests/unit/test_motion_models.cpp
TEST(AngleSpaceTest, CVAngleSpaceDimension) {
    using CV_AS = ConstantVelocity3D<AngleSpaceState>;
    EXPECT_EQ(state_traits<CV_AS>::kStateDim, 6);
    EXPECT_TRUE(state_traits<CV_AS>::kIsAngleSpace);
    EXPECT_FALSE(state_traits<CV_AS>::kIsCartesianVelocity);
}

TEST(AngleSpaceTest, PositionIndicesAreAngles) {
    using CV_AS = ConstantVelocity3D<AngleSpaceState>;
    auto idx = state_traits<CV_AS>::positionIndices();
    EXPECT_EQ(idx[0], 0);  // az
    EXPECT_EQ(idx[1], 1);  // el
    EXPECT_EQ(idx[2], 2);  // r
}

TEST(AngleSpaceTest, PredictRequiresPlatform) {
    // predict(dt) before first update should error (spec:L96)
    using CV_AS = ConstantVelocity3D<AngleSpaceState>;
    EKFParams<CV_AS> params;
    EKF<CV_AS, AzElRange<NED>> tracker(params);
    arma::vec x0 = {0.5, 0.2, 5000.0, 0.01, -0.005, 10.0};
    tracker.setState(x0, arma::eye(6, 6) * 100.0);
    // predict(dt) without platform and without prior update should throw
    EXPECT_THROW(tracker.predict(1.0), std::runtime_error);
}

TEST(AngleSpaceTest, MeasurementDirectExtraction) {
    // AzElRange + AngleSpaceState should directly extract from state (spec:L735-752)
    using CV_AS = ConstantVelocity3D<AngleSpaceState>;
    AzElRange<NED> meas;
    arma::vec x = {0.5, 0.2, 5000.0, 0.01, -0.005, 10.0};  // [az, el, r, rates]
    TruthPlatform platform({0, 0, 0});

    arma::vec z = meas.template h<CV_AS>(x, platform);
    EXPECT_NEAR(z(0), 0.5, 1e-12);   // az direct
    EXPECT_NEAR(z(1), 0.2, 1e-12);   // el direct
    EXPECT_NEAR(z(2), 5000.0, 1e-12); // r direct

    // H should be a selection matrix (spec:L752)
    arma::mat H = meas.template H<CV_AS>(x, platform);
    arma::mat H_expected = arma::zeros(3, 6);
    H_expected(0, 0) = 1.0;  // az
    H_expected(1, 1) = 1.0;  // el
    H_expected(2, 2) = 1.0;  // r
    EXPECT_NEAR(arma::norm(H - H_expected, "fro"), 0.0, 1e-12);
}
```

- [ ] **Step 2: Write AngleSpaceState implementation**

The `AngleSpaceState` tag modifies the motion model's predict step (spec:L96):
1. Convert angle-space state to Cartesian using platform position at time `t`
2. Propagate using the base motion model's Cartesian `f(x, dt)`
3. Convert back to angle-space using platform position at `t+dt` (extrapolated, spec:L96)

**Critical: Platform passthrough in filter predict.** All filters' `predictImpl(dt, platform)` must pass the platform to the motion model for AngleSpaceState. The motion model interface needs `f(x, dt, platform)` and `F(x, dt, platform)` overloads. For Cartesian-state models, these overloads ignore the platform argument. For AngleSpaceState, they use it for the coordinate conversions. The EKF/UKF/CKF `predictImpl(dt, platform)` must call `motionModel_.f(x_, dt, platform)` instead of `motionModel_.f(x_, dt)` when the motion model is AngleSpaceState. This is detected at compile time via `state_traits<MotionModel>::kIsAngleSpace`.

EKF Jacobian is chain rule: `F_as = J_c2s * F_cart * J_s2c` (spec:L98).
Q transformed: `Q_as = J * Q_cart * J^T` at predicted Cartesian state (spec:L100).

Supported models: CV, CA, Singer, OU (spec:L82). Incompatible with CTRV and IMM (spec:L82).

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Add static_assert compatibility checks**

Verify at compile time (throughout the codebase):
- `KF + nonlinear models` -> static_assert (spec:L55)
- `KF + IMM` -> static_assert (spec:L55)
- `AngleSpaceState + CTRV` -> static_assert (spec:L82)
- `AngleSpaceState + IMM` -> static_assert (spec:L82)
- `ConsideredState + AugmentedState` -> mutually exclusive (spec:L329)
- `ConsideredState` only with `SchmidtKF` (spec:L329)
- `ParticleFlowFilter + AugmentedState` -> static_assert (spec:L390)
- `OOSM + PF-family` -> static_assert (spec:L452)
- `enableSmoothing + PF-family` -> static_assert (spec:L470)
- `AngleSpaceState + CartesianPosition` -> static_assert (spec:L741)
- `AngleSpaceState + AugmentedState<6>` -> static_assert (spec:L756)

- [ ] **Step 5: Commit**

```bash
git add include/stt/models/motion/angle_space_state.hpp tests/unit/test_motion_models.cpp tests/unit/test_measurement_models.cpp
git commit -m "feat: add AngleSpaceState tracking with direct-extraction measurement models"
```

---

## End of Stage 7

After completing all tasks, the project should:
1. Have PDAF wrapper for single-target tracking in clutter
2. Have OOSM wrapper for out-of-sequence measurements with ASD retrodiction
3. Have IMM meta-motion-model with interaction/filtering/combination cycle
4. Have AngleSpaceState variants for all applicable motion models
5. All static_assert compatibility checks in place
6. Integration tests for PDAF, OOSM, IMM scenarios

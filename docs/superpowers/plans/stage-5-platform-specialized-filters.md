# Stage 5: Platform Uncertainty & Specialized Filters

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement platform uncertainty handling (MeasNoiseProp and AugmentedState), the Square-Root filter family, the Information Kalman Filter, and the Schmidt-Kalman Filter with ConsideredState. This completes all Kalman-family filters.

**Architecture:** MeasNoiseProp propagates sensor uncertainty into R_effective (spec:L59). AugmentedState enlarges the state vector at compile time (spec:L45-53). Square-root filters operate on Cholesky factors (spec:L331-335). IKF operates in information domain (spec:L275-291). SchmidtKF partitions into estimated and considered parameters (spec:L293-329).

**Tech Stack:** C++11, Armadillo, Google Test

**Spec Reference:** `docs/superpowers/specs/2026-03-22-single-target-trackers-design.md`

**Depends on:** Stage 4 (Sigma-Point Filters & Motion Models)

---

## File Structure

| File | Responsibility |
|------|---------------|
| `include/stt/platform/covariance_platform.hpp` | Full MeasNoiseProp implementation (spec:L59, L207-211) |
| `include/stt/platform/augmented_state.hpp` | Full AugmentedState behavior (spec:L45-53, L185) |
| `include/stt/filters/sqrt_kalman_filter.hpp` | SqrtKF (spec:L331-335) |
| `include/stt/filters/sqrt_ekf.hpp` | SqrtEKF (spec:L331-335) |
| `include/stt/filters/sqrt_ukf.hpp` | SqrtUKF (spec:L331-335, L1080) |
| `include/stt/filters/information_kalman_filter.hpp` | IKF (spec:L275-291) |
| `include/stt/filters/schmidt_kalman_filter.hpp` | SchmidtKF (spec:L293-329) |
| `tests/unit/test_sqrt_filters.cpp` | Sqrt filter tests |
| `tests/unit/test_information_filter.cpp` | IKF tests |
| `tests/unit/test_schmidt_kf.cpp` | SchmidtKF tests |
| `tests/integration/test_platform_covariance.cpp` | Platform uncertainty integration tests |

---

## Task 1: MeasNoiseProp — Sensor Uncertainty into Measurement Noise

**Files:**
- Modify: `include/stt/platform/covariance_platform.hpp`
- Modify: `include/stt/filters/extended_kalman_filter.hpp` (and other filters)
- Modify: `tests/unit/test_measurement_models.cpp`
- Modify: `tests/CMakeLists.txt`

`R_effective = R + Jp * P_platform * Jp^T` (spec:L59) where `Jp` is the measurement Jacobian w.r.t. platform state.

- [ ] **Step 1: Write the failing test**

```cpp
// Add to tests/unit/test_measurement_models.cpp or create new
TEST(MeasNoisePropTest, REffectiveIncludesPlatformUncertainty) {
    // R_eff = R + Jp * P_platform * Jp^T (spec:L59)
    // With zero platform covariance, R_eff should equal R
    // With nonzero platform covariance, R_eff should be larger
    AzElRange<NED> meas;
    arma::vec x = {1000, 500, -200, 10, 20, 30};

    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    // Zero platform uncertainty
    CovariancePlatform<MeasNoiseProp> plat_zero({0, 0, 0}, {0, 0, 0}, arma::zeros(3, 3));
    arma::mat Jp0 = meas.Jp(x, plat_zero);
    arma::mat R_eff0 = R + Jp0 * plat_zero.covariance * Jp0.t();
    EXPECT_NEAR(arma::norm(R_eff0 - R, "fro"), 0.0, 1e-12);

    // Nonzero platform uncertainty
    CovariancePlatform<MeasNoiseProp> plat({0, 0, 0}, {0, 0, 0}, arma::eye(3, 3) * 100.0);
    arma::mat Jp = meas.Jp(x, plat);
    arma::mat R_eff = R + Jp * plat.covariance * Jp.t();
    EXPECT_GT(arma::trace(R_eff), arma::trace(R));
}
```

- [ ] **Step 2: Implement Jp() for all measurement models**

The platform Jacobian `Jp = dh/d(platform_pos)` is the negative of the position Jacobian for range/angle models (since `h` depends on the relative position `x_target - x_platform`):

For each observable:
- `dh_az/d(platform) = -dh_az/d(target_pos)` (azimuth row)
- `dh_el/d(platform) = -dh_el/d(target_pos)` (elevation row)
- `dh_r/d(platform) = -dh_r/d(target_pos)` (range row)
- `dh_rr/d(platform)` requires both position and velocity derivatives (spec:L762-766)

Update all measurement model `Jp()` methods to compute the actual platform Jacobian instead of returning zeros.

- [ ] **Step 3: Update filter update methods to use R_effective when CovariancePlatform<MeasNoiseProp> is passed**

Add template overloads or tag dispatch in the filter update methods to compute `R_effective` when a `CovariancePlatform<MeasNoiseProp>` platform is provided.

- [ ] **Step 4: Run tests to verify**

- [ ] **Step 5: Commit**

```bash
git add include/stt/platform/covariance_platform.hpp include/stt/models/measurement/*.hpp include/stt/filters/*.hpp
git commit -m "feat: implement MeasNoiseProp sensor uncertainty propagation into R_effective"
```

---

## Task 2: AugmentedState — Joint Sensor-Target Estimation

**Files:**
- Modify: `include/stt/platform/augmented_state.hpp`
- Modify: `include/stt/filters/filter_base.hpp`
- Modify: `include/stt/filters/extended_kalman_filter.hpp`
- Create: `tests/integration/test_platform_covariance.cpp`
- Modify: `tests/CMakeLists.txt`

AugmentedState<N> enlarges the state vector by N states (spec:L45-53). `setState(x0, P0)` accepts target-only; sensor portion initialized to zero with `initialSensorCov` (spec:L185). `getState()` returns target-only (spec:L183). Sensor states propagated as constants (identity transition, spec:L58).

- [ ] **Step 1: Write the failing test**

```cpp
// tests/integration/test_platform_covariance.cpp
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/covariance_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

TEST(AugmentedStateTest, StateDimensionIncrease) {
    // AugmentedState<3> should add 3 to state dimension
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.initialSensorCov = arma::eye(3, 3) * 100.0;

    EKF<ConstantVelocity3D<>, AzElRange<NED>, AugmentedState<3>> tracker(params);

    arma::vec x0 = {1000, 0, 0, 10, 0, 0};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);

    // getState() returns target-only (6-state) (spec:L183)
    EXPECT_EQ(tracker.getState().n_rows, 6u);
    // getCovariance() returns target-only (6×6)
    EXPECT_EQ(tracker.getCovariance().n_rows, 6u);
    // getSensorState() returns augmented sensor state (3-state)
    EXPECT_EQ(tracker.getSensorState().n_rows, 3u);
}

TEST(AugmentedStateTest, PredictUpdateCycle) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.initialSensorCov = arma::eye(3, 3) * 100.0;

    EKF<ConstantVelocity3D<>, AzElRange<NED>, AugmentedState<3>> tracker(params);
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);

    CovariancePlatform<AugmentedState<3>> platform({50, 30, -10}, {0, 0, 0}, arma::eye(3, 3) * 25.0);
    tracker.predict(1.0);

    arma::vec z = {0.0, 0.0, 960.0};
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    tracker.update(z, R, platform);

    EXPECT_TRUE(tracker.getState().is_finite());
    EXPECT_TRUE(tracker.getCovariance().is_symmetric(1e-8));
}

TEST(MeasNoisePropTest, IntegrationWithEKF) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;

    EKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);

    CovariancePlatform<MeasNoiseProp> platform({0, 0, 0}, {0, 0, 0}, arma::eye(3, 3) * 25.0);
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    tracker.predict(1.0);
    arma::vec x = tracker.getState();
    double r = arma::norm(x.subvec(0, 2));
    double az = std::atan2(x(1), x(0));
    double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
    tracker.update({az, el, r}, R, platform);

    // Should work without error, covariance should be larger than with TruthPlatform
    EXPECT_TRUE(tracker.getState().is_finite());
}
```

- [ ] **Step 2: Add test to CMakeLists.txt**

```cmake
stt_add_test(test_platform_covariance integration/test_platform_covariance.cpp)
```

- [ ] **Step 3: Implement AugmentedState behavior in filters**

This requires modifying the filter base and EKF to handle augmented state dimensions. Key aspects:
- `setState(x0, P0)` builds the full augmented state internally
- `predict()` propagates sensor states as constants (identity transition)
- `update()` uses the full augmented `H` matrix including sensor columns
- `getState()` / `getCovariance()` return target-only portions

The implementation touches filter_base.hpp and each filter that supports augmentation.

- [ ] **Step 4: Run tests to verify**

- [ ] **Step 5: Commit**

```bash
git add include/stt/filters/*.hpp include/stt/platform/*.hpp tests/integration/test_platform_covariance.cpp tests/CMakeLists.txt
git commit -m "feat: implement AugmentedState joint sensor-target estimation"
```

---

## Task 3: Square-Root Kalman Filter

**Files:**
- Create: `include/stt/filters/sqrt_kalman_filter.hpp`
- Create: `tests/unit/test_sqrt_filters.cpp`
- Modify: `tests/CMakeLists.txt`

SqrtKF operates on the Cholesky factor L of covariance (P = L*L^T, spec:L331-335). Uses QR decomposition and Cholesky up/downdates for predict and update. `getCovarianceCholesky()` returns L directly (spec:L335).

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_sqrt_filters.cpp
#include <stt/filters/sqrt_kalman_filter.hpp>
#include <stt/filters/sqrt_ekf.hpp>
#include <stt/filters/sqrt_ukf.hpp>
#include <stt/filters/kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

TEST(SqrtKFTest, MatchesKFOutput) {
    // SqrtKF should produce the same state and covariance as KF
    KFParams<ConstantVelocity3D<>> kf_params;
    kf_params.q = 1.0;
    SqrtKFParams<ConstantVelocity3D<>> sqrt_params;
    sqrt_params.q = 1.0;

    KalmanFilter<ConstantVelocity3D<>, CartesianPosition<NED>> kf(kf_params);
    SqrtKF<ConstantVelocity3D<>, CartesianPosition<NED>> sqrtKf(sqrt_params);

    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    kf.setState(x0, P0);
    sqrtKf.setState(x0, P0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 10.0;

    for (arma::uword i = 0; i < 20; ++i) {
        kf.predict(0.1);
        sqrtKf.predict(0.1);

        arma::vec z = {100 + i, 200 + i, 300 + i};
        kf.update(z, R, platform);
        sqrtKf.update(z, R, platform);
    }

    EXPECT_NEAR(arma::norm(kf.getState() - sqrtKf.getState()), 0.0, 1e-8);
    EXPECT_NEAR(arma::norm(kf.getCovariance() - sqrtKf.getCovariance(), "fro"), 0.0, 1e-6);
}

TEST(SqrtKFTest, CholeskyFactorAvailable) {
    SqrtKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    SqrtKF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
    tracker.setState({0, 0, 0, 0, 0, 0}, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);

    arma::mat L = tracker.getCovarianceCholesky();
    arma::mat P_reconstructed = L * L.t();
    EXPECT_NEAR(arma::norm(tracker.getCovariance() - P_reconstructed, "fro"), 0.0, 1e-10);
}

TEST(SqrtKFTest, GuaranteedPDAfterManyCycles) {
    SqrtKFParams<ConstantVelocity3D<>> params;
    params.q = 0.01;  // very small process noise
    SqrtKF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6) * 1000.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 0.01;

    for (arma::uword i = 0; i < 500; ++i) {
        tracker.predict(0.1);
        tracker.update({1.0 * i, 0, 0}, R, platform);
    }

    // Should always remain PD (that's the point of sqrt filters)
    arma::mat L;
    EXPECT_TRUE(arma::chol(L, tracker.getCovariance(), "lower"));
}
```

- [ ] **Step 2: Add test to CMakeLists.txt**

```cmake
stt_add_test(test_sqrt_filters unit/test_sqrt_filters.cpp)
```

- [ ] **Step 3: Write SqrtKF implementation**

The SqrtKF maintains `L` such that `P = L * L^T`. Predict uses QR-based update; update uses Cholesky downdate. All operations preserve lower-triangular form.

Predict:
```
L_predicted = cholupdate([F * L, sqrt_Q])  (QR-based)
```
where `sqrt_Q = chol(Q, "lower")`.

Update:
```
S = H * L * L^T * H^T + R  →  L_S = chol(S)
K = L * L^T * H^T * inv(S)
L_updated = choldowndate(L_predicted, K * L_S)
```

The actual implementation uses QR decomposition on compound matrices for numerical stability.

```cpp
// include/stt/filters/sqrt_kalman_filter.hpp
// (implementation sketch — full QR-based predict/update)
```

- [ ] **Step 4: Run test to verify it passes**

- [ ] **Step 5: Commit**

```bash
git add include/stt/filters/sqrt_kalman_filter.hpp tests/unit/test_sqrt_filters.cpp tests/CMakeLists.txt
git commit -m "feat: add Square-Root Kalman Filter"
```

---

## Task 4: Square-Root EKF and Square-Root UKF

**Files:**
- Create: `include/stt/filters/sqrt_ekf.hpp`
- Create: `include/stt/filters/sqrt_ukf.hpp`
- Modify: `tests/unit/test_sqrt_filters.cpp`

Same template composition and API as non-sqrt counterparts (spec:L335). SqrtEKF uses Jacobians for predict (like EKF). SqrtUKF generates sigma points from `L` directly and uses QR updates (spec:L1080, van der Merwe & Wan 2001).

- [ ] **Step 1: Write tests for SqrtEKF and SqrtUKF**

```cpp
TEST(SqrtEKFTest, MatchesEKFOutput) {
    // Similar pattern as SqrtKF vs KF test, but with AzElRange
    EKFParams<ConstantVelocity3D<>> ekf_params;
    ekf_params.q = 1.0;
    SqrtEKFParams<ConstantVelocity3D<>> sqrt_params;
    sqrt_params.q = 1.0;

    EKF<ConstantVelocity3D<>, AzElRange<NED>> ekf(ekf_params);
    SqrtEKF<ConstantVelocity3D<>, AzElRange<NED>> sqrtEkf(sqrt_params);

    arma::vec x0 = {5000, 3000, -1000, 10, 5, -2};
    arma::mat P0 = arma::eye(6, 6) * 500.0;
    ekf.setState(x0, P0);
    sqrtEkf.setState(x0, P0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    for (arma::uword i = 0; i < 20; ++i) {
        ekf.predict(1.0);
        sqrtEkf.predict(1.0);
        arma::vec x = ekf.getState();
        double r = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        arma::vec z = {az, el, r};
        ekf.update(z, R, platform);
        sqrtEkf.update(z, R, platform);
    }

    EXPECT_NEAR(arma::norm(ekf.getState() - sqrtEkf.getState()), 0.0, 1e-4);
}

TEST(SqrtUKFTest, MatchesUKFOutput) {
    // Similar pattern
    UKFParams<ConstantVelocity3D<>> ukf_params;
    ukf_params.q = 1.0;
    SqrtUKFParams<ConstantVelocity3D<>> sqrt_params;
    sqrt_params.q = 1.0;

    // ... (same structure as SqrtEKF test)
}
```

- [ ] **Step 2: Write SqrtEKF and SqrtUKF implementations**

SqrtEKF: same as EKF but predict/update operate on Cholesky factor.
SqrtUKF: sigma points generated from `L` directly (`x ± alpha*sqrt(n+lambda)*L_col_i`), no explicit Cholesky needed (spec:L1080).

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

```bash
git add include/stt/filters/sqrt_ekf.hpp include/stt/filters/sqrt_ukf.hpp tests/unit/test_sqrt_filters.cpp
git commit -m "feat: add SqrtEKF and SqrtUKF filters"
```

---

## Task 5: Information Kalman Filter

**Files:**
- Create: `include/stt/filters/information_kalman_filter.hpp`
- Create: `tests/unit/test_information_filter.cpp`
- Modify: `tests/CMakeLists.txt`

IKF operates in inverse-covariance domain (spec:L275-291). Update is additive: `Y_updated = Y_predicted + H^T*R^{-1}*H` (spec:L279). Predict operates in covariance form (spec:L284-290). Requires linear models (spec:L291). Multiple `update()` calls between predicts accumulate information additively.

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_information_filter.cpp
#include <stt/filters/information_kalman_filter.hpp>
#include <stt/filters/kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

TEST(IKFTest, MatchesKFSingleSensor) {
    // With a single sensor, IKF should match KF exactly
    KFParams<ConstantVelocity3D<>> kf_params;
    kf_params.q = 1.0;
    IKFParams<ConstantVelocity3D<>> ikf_params;
    ikf_params.q = 1.0;

    KalmanFilter<ConstantVelocity3D<>, CartesianPosition<NED>> kf(kf_params);
    IKF<ConstantVelocity3D<>, CartesianPosition<NED>> ikf(ikf_params);

    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    kf.setState(x0, P0);
    ikf.setState(x0, P0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 10.0;

    for (arma::uword i = 0; i < 10; ++i) {
        kf.predict(1.0);
        ikf.predict(1.0);
        arma::vec z = {100 + 10.0 * i, 200 + 20.0 * i, 300 + 30.0 * i};
        kf.update(z, R, platform);
        ikf.update(z, R, platform);
    }

    EXPECT_NEAR(arma::norm(kf.getState() - ikf.getState()), 0.0, 1e-6);
    EXPECT_NEAR(arma::norm(kf.getCovariance() - ikf.getCovariance(), "fro"), 0.0, 1e-4);
}

TEST(IKFTest, MultiSensorFusionAdditive) {
    // Multiple update() calls between predicts should accumulate information (spec:L282)
    IKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    IKF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
    tracker.setState({100, 200, 300, 10, 20, 30}, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 10.0;

    arma::mat P_before = tracker.getCovariance();
    tracker.update({110, 220, 330}, R, platform);
    arma::mat P_after1 = tracker.getCovariance();
    tracker.update({111, 221, 331}, R, platform);  // second sensor
    arma::mat P_after2 = tracker.getCovariance();

    // Each update should further reduce uncertainty
    EXPECT_LT(arma::trace(P_after1), arma::trace(P_before));
    EXPECT_LT(arma::trace(P_after2), arma::trace(P_after1));
}
```

- [ ] **Step 2: Write IKF implementation**

```cpp
// include/stt/filters/information_kalman_filter.hpp
// Key: maintain Y = P^{-1} and y = Y*x internally.
// Update: Y += H^T * R^{-1} * H; y += H^T * R^{-1} * z  (spec:L279-280)
// Predict: convert to covariance form, propagate, convert back (spec:L284-290)
// getState()/getCovariance(): convert from information form (spec:L291)
```

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

```bash
git add include/stt/filters/information_kalman_filter.hpp tests/unit/test_information_filter.cpp tests/CMakeLists.txt
git commit -m "feat: add Information Kalman Filter with additive update"
```

---

## Task 6: Schmidt-Kalman Filter

**Files:**
- Create: `include/stt/filters/schmidt_kalman_filter.hpp`
- Create: `tests/unit/test_schmidt_kf.cpp`
- Modify: `tests/CMakeLists.txt`

SchmidtKF partitions state into estimated and considered parameters (spec:L293-329). Considered parameters contribute to covariance but are never updated. Uses EKF-style linearization. `ConsideredState<N>` policy required (spec:L299-302).

Key equations from spec:L305-327:
- Predict: `P_xx_pred = F*P_xx*F^T + Q`, `P_xc_pred = F*P_xc`, `P_cc_pred = P_cc + Q_considered`
- Update: Innovation covariance includes considered-state contributions via cross-terms in S
- Gain zeroing: K for considered states is zero (spec:L318)

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_schmidt_kf.cpp
#include <stt/filters/schmidt_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <stt/platform/considered_state.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

TEST(SchmidtKFTest, Construction) {
    SchmidtKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.consideredInitialState = arma::zeros(3);
    params.consideredInitialCov = arma::eye(3, 3) * 0.01;

    SchmidtKF<ConstantVelocity3D<>, AzElRange<NED>, ConsideredState<3>> tracker(params);
}

TEST(SchmidtKFTest, ConsideredStatesNeverUpdated) {
    SchmidtKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.consideredInitialState = arma::vec({0.01, -0.005, 0.002});  // sensor biases
    params.consideredInitialCov = arma::eye(3, 3) * 0.001;
    // For simplicity, H_c = I (additive biases on az/el/r)
    params.consideredJacobian = [](const arma::vec&, const arma::vec&, const TruthPlatform&) {
        return arma::eye(3, 3);
    };

    SchmidtKF<ConstantVelocity3D<>, AzElRange<NED>, ConsideredState<3>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);

    arma::vec c_initial = params.consideredInitialState;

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

    // Considered states should be unchanged (spec:L325-326)
    arma::vec c_final = tracker.getConsideredState();
    EXPECT_NEAR(arma::norm(c_final - c_initial), 0.0, 1e-12);
}

TEST(SchmidtKFTest, WiderCovarianceThanEKF) {
    // SchmidtKF should produce wider covariance than EKF (accounts for biases)
    SchmidtKFParams<ConstantVelocity3D<>> skf_params;
    skf_params.q = 1.0;
    skf_params.consideredInitialState = arma::zeros(3);
    skf_params.consideredInitialCov = arma::eye(3, 3) * 0.01;
    skf_params.consideredJacobian = [](const arma::vec&, const arma::vec&, const TruthPlatform&) {
        return arma::eye(3, 3);
    };

    EKFParams<ConstantVelocity3D<>> ekf_params;
    ekf_params.q = 1.0;

    SchmidtKF<ConstantVelocity3D<>, AzElRange<NED>, ConsideredState<3>> skf(skf_params);
    EKF<ConstantVelocity3D<>, AzElRange<NED>> ekf(ekf_params);

    arma::vec x0 = {5000, 3000, -1000, 10, 5, -2};
    arma::mat P0 = arma::eye(6, 6) * 500.0;
    skf.setState(x0, P0);
    ekf.setState(x0, P0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    for (arma::uword i = 0; i < 20; ++i) {
        skf.predict(1.0);
        ekf.predict(1.0);
        arma::vec x = ekf.getState();
        double r = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        arma::vec z = {az, el, r};
        skf.update(z, R, platform);
        ekf.update(z, R, platform);
    }

    // SchmidtKF covariance should be at least as large (wider uncertainty)
    EXPECT_GE(arma::trace(skf.getCovariance()), arma::trace(ekf.getCovariance()) - 1e-6);
}
```

- [ ] **Step 2: Write SchmidtKF implementation**

The SchmidtKF implementation maintains a joint covariance partitioned into `P_xx`, `P_xc`, `P_cc`. Predict and update follow spec:L305-327 exactly.

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

```bash
git add include/stt/filters/schmidt_kalman_filter.hpp tests/unit/test_schmidt_kf.cpp tests/CMakeLists.txt
git commit -m "feat: add Schmidt-Kalman Filter with ConsideredState"
```

---

## End of Stage 5

After completing all tasks, the project should:
1. Have MeasNoiseProp propagating sensor uncertainty into R_effective
2. Have AugmentedState<N> for joint sensor-target estimation
3. Have SqrtKF, SqrtEKF, SqrtUKF with guaranteed PD covariance
4. Have IKF with additive multi-sensor updates
5. Have SchmidtKF with ConsideredState for bias-aware estimation
6. All Kalman-family filters complete (KF, EKF, IEKF, UKF, CKF, SqrtKF, SqrtEKF, SqrtUKF, IKF, SchmidtKF)
7. Platform uncertainty handled via both MeasNoiseProp and AugmentedState paths

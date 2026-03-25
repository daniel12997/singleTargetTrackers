# Stage 8: Smoothers, Operational Features, Benchmarking & Integration

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement smoothers, operational features (gating, covariance intersection, describeConfig), the benchmarking framework, and final integration/e2e tests. Complete the `stt.hpp` include-all header and examples.

**Architecture:** Smoothers run backward passes on stored `TrackHistory` (spec:L456-504). The benchmarking framework uses Monte Carlo simulation with RMSE/NEES/PCRLB metrics (spec:L855-916). Integration tests verify complete filter-model-frame combinations.

**Tech Stack:** C++11, Armadillo, Google Test

**Spec Reference:** `docs/superpowers/specs/2026-03-22-single-target-trackers-design.md`

**Depends on:** Stage 7 (all filters and models complete)

---

## File Structure

| File | Responsibility |
|------|---------------|
| `include/stt/smoothers/track_history.hpp` | TrackHistory + TrackPoint (spec:L460-470) |
| `include/stt/smoothers/kalman_smoother.hpp` | RTS for linear models (spec:L482-490) |
| `include/stt/smoothers/extended_kalman_smoother.hpp` | RTS with Jacobians (spec:L492-494) |
| `include/stt/smoothers/unscented_kalman_smoother.hpp` | RTS with sigma-point cross-cov (spec:L496-498) |
| `include/stt/utils/covariance_intersection.hpp` | CI free function (spec:L825-840) |
| `include/stt/benchmark/metrics.hpp` | RMSE, NEES, ANEES, PCRLB (spec:L875-898) |
| `include/stt/benchmark/monte_carlo.hpp` | MonteCarlo runner + scenarios (spec:L858-916) |
| `include/stt/stt.hpp` | Single include-all header (spec:L927) |
| `tests/unit/test_smoothers.cpp` | Smoother tests |
| `tests/unit/test_covariance_intersection.cpp` | CI tests |
| `tests/unit/test_benchmark.cpp` | Benchmark framework tests |
| `tests/e2e/test_e2e_linear.cpp` | E2E linear tracking |
| `tests/e2e/test_e2e_maneuvering.cpp` | E2E maneuvering target |
| `tests/e2e/test_e2e_sensor_uncertainty.cpp` | E2E sensor uncertainty |
| `tests/e2e/test_e2e_all_frames.cpp` | E2E all coordinate frames |
| `tests/integration/test_smoother_rts.cpp` | Smoother integration |
| `examples/*.cpp` | Example programs (spec:L1031-1037) |

---

## Task 1: TrackHistory

**Files:**
- Create: `include/stt/smoothers/track_history.hpp`

`TrackHistory` is a time-ordered vector of `TrackPoint` structs (spec:L460-470). Each point contains timestamp, filtered state/cov, predicted state/cov, and transition info (Jacobian or cross-covariance). Deep copies for thread safety (spec:L23). Both copyable and movable (spec:L24).

- [ ] **Step 1: Write TrackHistory and TrackPoint**

```cpp
// include/stt/smoothers/track_history.hpp
#ifndef STT_SMOOTHERS_TRACK_HISTORY_HPP
#define STT_SMOOTHERS_TRACK_HISTORY_HPP

// TrackHistory — time-ordered sequence of TrackPoints for post-processing smoothers.
//
// Stored when enableSmoothing=true. Each point contains filtered and predicted
// states/covariances plus transition information (spec:L460-470).
// Deep copies for thread safety (spec:L23). Copyable and movable (spec:L24).
//
// References:
//   Rauch, Tung & Striebel (1965) (spec:L1098)

#include <armadillo>
#include <vector>

namespace stt {

struct TrackPoint {
    double timestamp = 0.0;

    // Filtered (post-update) state and covariance
    arma::vec x_filtered;
    arma::mat P_filtered;

    // Predicted (post-predict, pre-update) state and covariance
    arma::vec x_predicted;
    arma::mat P_predicted;

    // Transition information — one of these is populated:
    arma::mat F;         // Transition Jacobian (KF/EKF/IEKF/SqrtKF/SqrtEKF/SchmidtKF/IKF)
    arma::mat P_cross;   // Sigma/cubature-point cross-covariance (UKF/CKF/SqrtUKF)
    bool hasJacobian = false;
    bool hasCrossCovariance = false;
};

struct TrackHistory {
    std::vector<TrackPoint> points;

    bool empty() const { return points.empty(); }
    size_t size() const { return points.size(); }

    const TrackPoint& operator[](size_t i) const { return points[i]; }
    TrackPoint& operator[](size_t i) { return points[i]; }

    void push_back(const TrackPoint& pt) { points.push_back(pt); }
    void clear() { points.clear(); }
};

}  // namespace stt

#endif  // STT_SMOOTHERS_TRACK_HISTORY_HPP
```

- [ ] **Step 2: Modify filters to store TrackHistory when enableSmoothing=true**

Each filter's predict/update must store TrackPoints when `enableSmoothing` is set. `getTrackHistory()` returns a deep copy (spec:L465). When `enableSmoothing` is false, `getTrackHistory()` returns empty (spec:L462).

**Files to modify** (all Kalman-family filters):
- `include/stt/filters/filter_base.hpp` — add `TrackHistory history_` member, `getTrackHistory()`, `enableSmoothing_` flag
- `include/stt/filters/kalman_filter.hpp` — store `F_k` in TrackPoint at predict
- `include/stt/filters/extended_kalman_filter.hpp` — store `F(x, dt)` Jacobian
- `include/stt/filters/iterated_ekf.hpp` — store `F(x, dt)` Jacobian (same as EKF predict)
- `include/stt/filters/unscented_kalman_filter.hpp` — store `P_cross` (sigma-point cross-covariance)
- `include/stt/filters/cubature_kalman_filter.hpp` — store `P_cross` (cubature cross-covariance)
- `include/stt/filters/sqrt_kalman_filter.hpp`, `sqrt_ekf.hpp`, `sqrt_ukf.hpp` — store appropriate transition info
- `include/stt/filters/information_kalman_filter.hpp` — store converted `(x, P)` form (spec:L291)
- `include/stt/filters/schmidt_kalman_filter.hpp` — store `F_k` plus `P_xc`, `P_cc`

**PDAF wrapper:** Store the combined innovation (individual hypotheses not retained, spec:L470).
**OOSM wrapper:** Retroactive corrections update stored history in place (spec:L470).
**IMM:** Store per-sub-model histories and model probabilities at each step (spec:L472).

Static_asserts for PF, BernoulliPF, ParticleFlowFilter with `enableSmoothing=true` (spec:L470).

- [ ] **Step 3: Commit**

```bash
git add include/stt/smoothers/track_history.hpp
git commit -m "feat: add TrackHistory for smoother post-processing"
```

---

## Task 2: Smoothers

**Files:**
- Create: `include/stt/smoothers/kalman_smoother.hpp`
- Create: `include/stt/smoothers/extended_kalman_smoother.hpp`
- Create: `include/stt/smoothers/unscented_kalman_smoother.hpp`
- Create: `tests/unit/test_smoothers.cpp`
- Create: `tests/integration/test_smoother_rts.cpp`
- Modify: `tests/CMakeLists.txt`

All three smoothers implement the RTS backward pass (spec:L482-498). Compatibility (spec:L476-480):
- KalmanSmoother: KF, SqrtKF, IKF
- ExtendedKalmanSmoother: EKF, IEKF, SqrtEKF, SchmidtKF
- UnscentedKalmanSmoother: UKF, CKF, SqrtUKF

Key RTS equations (spec:L486-489):
```
G_k = P_{k|k} * F_k^T * P_{k+1|k}^{-1}
x_{k|K} = x_{k|k} + G_k * (x_{k+1|K} - x_{k+1|k})
P_{k|K} = P_{k|k} + G_k * (P_{k+1|K} - P_{k+1|k}) * G_k^T
```

Angular wrapping for CTRV heading and AngleSpaceState azimuth in backward innovation (spec:L494).

**IMM smoother:** For IMM, smoothing is applied independently to each sub-model using that sub-model's stored history, then re-combined using the stored model probabilities (spec:L472). This follows the standard IMM smoother approach.

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_smoothers.cpp
#include <stt/smoothers/kalman_smoother.hpp>
#include <stt/smoothers/extended_kalman_smoother.hpp>
#include <stt/smoothers/unscented_kalman_smoother.hpp>
#include <stt/filters/kalman_filter.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>

using namespace stt;

TEST(KalmanSmootherTest, SmoothedBetterThanFiltered) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.enableSmoothing = true;

    KalmanFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
    arma::vec x_true = {0, 0, 0, 10, 0, 0};
    tracker.setState({5, -3, 2, 8, 2, -1}, arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 25.0;
    arma::arma_rng::set_seed(42);
    std::vector<arma::vec> true_states;

    for (arma::uword k = 0; k < 50; ++k) {
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 1.0;
        true_states.push_back(x_true);
        tracker.predict(1.0);
        tracker.update(x_true.subvec(0, 2) + arma::randn(3) * 5.0, R, platform);
    }

    TrackHistory history = tracker.getTrackHistory();
    EXPECT_EQ(history.size(), 50u);

    KalmanSmoother smoother;
    TrackHistory smoothed = smoother.smooth(history);
    EXPECT_EQ(smoothed.size(), 50u);

    // Smoothed estimates should have smaller error than filtered (on average)
    double filtered_err = 0, smoothed_err = 0;
    for (size_t k = 0; k < 50; ++k) {
        filtered_err += arma::norm(history[k].x_filtered.subvec(0, 2) - true_states[k].subvec(0, 2));
        smoothed_err += arma::norm(smoothed[k].x_filtered.subvec(0, 2) - true_states[k].subvec(0, 2));
    }
    EXPECT_LT(smoothed_err, filtered_err);
}

TEST(KalmanSmootherTest, SmoothedCovarianceSmaller) {
    // Smoothed covariance should be <= filtered covariance (trace)
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.enableSmoothing = true;

    KalmanFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 25.0;

    for (arma::uword k = 0; k < 30; ++k) {
        tracker.predict(1.0);
        tracker.update({10.0 * (k + 1), 0, 0}, R, platform);
    }

    TrackHistory history = tracker.getTrackHistory();
    KalmanSmoother smoother;
    TrackHistory smoothed = smoother.smooth(history);

    for (size_t k = 0; k < history.size() - 1; ++k) {
        EXPECT_LE(arma::trace(smoothed[k].P_filtered),
                  arma::trace(history[k].P_filtered) + 1e-6);
    }
}

TEST(ExtendedKalmanSmootherTest, Works) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.enableSmoothing = true;

    EKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    arma::vec x_true = {5000, 3000, -1000, 10, 5, -2};

    for (arma::uword k = 0; k < 30; ++k) {
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 1.0;
        tracker.predict(1.0);
        double r = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0)+x_true(1)*x_true(1)));
        tracker.update({az, el, r}, R, platform);
    }

    TrackHistory history = tracker.getTrackHistory();
    ExtendedKalmanSmoother smoother;
    TrackHistory smoothed = smoother.smooth(history);
    EXPECT_EQ(smoothed.size(), history.size());
}
```

- [ ] **Step 2: Write all three smoother implementations**

Each follows the RTS backward pass pattern with the appropriate transition representation. The `smooth()` method returns a new `TrackHistory` where each `TrackPoint`'s `x_filtered` and `P_filtered` fields hold the smoothed state and covariance (`x_{k|K}` and `P_{k|K}`) — the same fields that held the forward-filtered values in the input. The `x_predicted` and `P_predicted` fields are unchanged from the input.

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

```bash
git add include/stt/smoothers/*.hpp tests/unit/test_smoothers.cpp tests/integration/test_smoother_rts.cpp tests/CMakeLists.txt
git commit -m "feat: add RTS smoothers (Kalman, Extended, Unscented)"
```

---

## Task 3: Innovation Gating Override for Sigma-Point Filters

`gate()` and `gatedUpdate()` were added to FilterBase in Stage 2. However, the base implementation uses `H * P * H^T + R` which requires an explicit Jacobian `H`. For UKF/CKF/SqrtUKF (no explicit `H`), the derived class must override `gate()` to compute `S` from sigma/cubature points. This task adds those overrides.

- [ ] **Step 1: Write the failing test for UKF gate()**

```cpp
TEST(UKFGateTest, GateComputesMahalanobis) {
    UKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    UKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    tracker.predict(1.0);

    arma::vec x = tracker.getState();
    double r = arma::norm(x.subvec(0, 2));
    double az = std::atan2(x(1), x(0));
    double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    double d2 = tracker.gate({az, el, r}, R, TruthPlatform({0, 0, 0}));
    EXPECT_NEAR(d2, 0.0, 1.0);
}
```

- [ ] **Step 2: Override gate() in UKF/CKF using sigma/cubature points**

The override computes `S` from sigma/cubature points (same as the update step) rather than using `H * P * H^T + R`. This is the note from the plan text — original FilterBase gate() code is replaced by:

```cpp
// In FilterBase (EKF-compatible, works for any filter with H):
template <typename Platform>
double gate(const arma::vec& z, const arma::mat& R, const Platform& platform) {
    arma::mat H = measModel_.template H<MotionModel>(x_, platform);
    arma::vec z_pred = measModel_.template h<MotionModel>(x_, platform);
    arma::vec innov = z - z_pred;
    // Wrap angles in innovation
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
bool gatedUpdate(const arma::vec& z, const arma::mat& R, const Platform& platform, double threshold) {
    double d2 = gate(z, R, platform);
    if (d2 < threshold) {
        update(z, R, platform);
        return true;
    }
    return false;
}
```

- [ ] **Step 2: Write test**

- [ ] **Step 3: Commit**

```bash
git add include/stt/filters/filter_base.hpp
git commit -m "feat: add innovation gating (gate, gatedUpdate)"
```

---

## Task 4: Covariance Intersection

**Files:**
- Create: `include/stt/utils/covariance_intersection.hpp`
- Create: `tests/unit/test_covariance_intersection.cpp`
- Modify: `tests/CMakeLists.txt`

Free function for fusing two Gaussian estimates without cross-correlation knowledge (spec:L825-840). Uses Brent's minimization on `trace(P_fused(omega))` (spec:L838).

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_covariance_intersection.cpp
#include <stt/utils/covariance_intersection.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

TEST(CovarianceIntersectionTest, EqualInputs) {
    arma::vec x = {1, 2, 3};
    arma::mat P = arma::eye(3, 3) * 10.0;
    CIResult result = covarianceIntersection(x, P, x, P);
    EXPECT_NEAR(arma::norm(result.x - x), 0.0, 1e-10);
    // Fused covariance should equal each input (optimal omega = 0.5)
    EXPECT_NEAR(arma::norm(result.P - P, "fro"), 0.0, 1e-6);
}

TEST(CovarianceIntersectionTest, FusedSmallerThanInputs) {
    arma::vec x1 = {1, 2, 3}, x2 = {1.5, 2.5, 3.5};
    arma::mat P1 = arma::eye(3, 3) * 10.0, P2 = arma::eye(3, 3) * 20.0;
    CIResult result = covarianceIntersection(x1, P1, x2, P2);
    // Fused covariance trace should be <= min(trace(P1), trace(P2))
    EXPECT_LE(arma::trace(result.P), arma::trace(P1) + 1e-6);
}

TEST(CovarianceIntersectionTest, OptimalOmega) {
    arma::vec x1 = {0, 0}, x2 = {1, 1};
    arma::mat P1 = arma::eye(2, 2) * 1.0, P2 = arma::eye(2, 2) * 100.0;
    CIResult result = covarianceIntersection(x1, P1, x2, P2);
    // P1 is much smaller, so omega should be close to 1.0
    EXPECT_GT(result.omega, 0.8);
}

TEST(CovarianceIntersectionTest, PositiveDefiniteResult) {
    arma::vec x1 = {100, 200, 300, 10, 20, 30};
    arma::vec x2 = {105, 195, 310, 12, 18, 28};
    arma::mat P1 = arma::eye(6, 6) * 50.0;
    arma::mat P2 = arma::eye(6, 6) * 80.0;
    CIResult result = covarianceIntersection(x1, P1, x2, P2);
    arma::mat L;
    EXPECT_TRUE(arma::chol(L, result.P, "lower"));
}
```

- [ ] **Step 2: Write CI implementation**

```cpp
// include/stt/utils/covariance_intersection.hpp
// Brent's minimization of trace(P_fused(omega)) over [0, 1] (spec:L838)
```

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

```bash
git add include/stt/utils/covariance_intersection.hpp tests/unit/test_covariance_intersection.cpp tests/CMakeLists.txt
git commit -m "feat: add covariance intersection with Brent's minimization"
```

---

## Task 5: describeConfig

**Files:**
- Modify: `include/stt/filters/filter_base.hpp`

Add `describeConfig()` method returning a string with template instantiation and runtime parameters (spec:L843-853).

- [ ] **Step 1: Implement describeConfig()**

Format: `"FilterType<MotionModel, MeasurementModel, PlatformPolicy> key=value ..."` (spec:L848-851)

- [ ] **Step 2: Write test**

- [ ] **Step 3: Commit**

```bash
git add include/stt/filters/filter_base.hpp
git commit -m "feat: add describeConfig for logging and debugging"
```

---

## Task 6: Benchmarking Framework

**Files:**
- Create: `include/stt/benchmark/metrics.hpp`
- Create: `include/stt/benchmark/monte_carlo.hpp`
- Create: `tests/unit/test_benchmark.cpp`
- Modify: `tests/CMakeLists.txt`

`MonteCarlo<TrackerType>` generates truth, simulates measurements, runs tracker, collects statistics (spec:L858-870). Metrics: RMSE, NEES, ANEES, track loss rate, PCRLB (spec:L875-898). Built-in scenarios (spec:L900-909). Output as Markdown tables and CSV (spec:L912-916).

PCRLB equations (spec:L888-893):
```
D_0 = P_0
D_{k+1|k} = Q_k + F_k * D_k * F_k^T
D_{k+1} = D_{k+1|k} - D_{k+1|k} * H^T * (H*D_{k+1|k}*H^T + R)^{-1} * H * D_{k+1|k}
```

- [ ] **Step 1: Write metrics implementation**

- [ ] **Step 2: Write Monte Carlo runner with built-in scenarios**

Scenarios (spec:L900-909):
- `Scenario::ConstantVelocity`
- `Scenario::Maneuvering`
- `Scenario::CoordinatedTurn`
- `Scenario::MovingPlatformTruth`
- `Scenario::MovingPlatformUncertain`

- [ ] **Step 3: Write tests for metrics and MC runner**

- [ ] **Step 4: Commit**

```bash
git add include/stt/benchmark/*.hpp tests/unit/test_benchmark.cpp tests/CMakeLists.txt
git commit -m "feat: add benchmarking framework with RMSE/NEES/PCRLB metrics"
```

---

## Task 7: stt.hpp Include-All Header

**Files:**
- Create: `include/stt/stt.hpp`

Single header that includes everything (spec:L927).

- [ ] **Step 1: Write stt.hpp**

```cpp
// include/stt/stt.hpp
#ifndef STT_STT_HPP
#define STT_STT_HPP

// Single Target Trackers — include-all header.
// Include this header to access the entire library.

// Filters
#include <stt/filters/kalman_filter.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/filters/iterated_ekf.hpp>
#include <stt/filters/unscented_kalman_filter.hpp>
#include <stt/filters/cubature_kalman_filter.hpp>
#include <stt/filters/information_kalman_filter.hpp>
#include <stt/filters/schmidt_kalman_filter.hpp>
#include <stt/filters/sqrt_kalman_filter.hpp>
#include <stt/filters/sqrt_ekf.hpp>
#include <stt/filters/sqrt_ukf.hpp>
#include <stt/filters/particle_filter.hpp>
#include <stt/filters/bernoulli_particle_filter.hpp>
#include <stt/filters/particle_flow_filter.hpp>
#include <stt/filters/pdaf.hpp>
#include <stt/filters/oosm.hpp>

// Smoothers
#include <stt/smoothers/kalman_smoother.hpp>
#include <stt/smoothers/extended_kalman_smoother.hpp>
#include <stt/smoothers/unscented_kalman_smoother.hpp>
#include <stt/smoothers/track_history.hpp>

// Motion Models
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/motion/constant_acceleration.hpp>
#include <stt/models/motion/constant_turn_rate.hpp>
#include <stt/models/motion/singer_acceleration.hpp>
#include <stt/models/motion/ornstein_uhlenbeck.hpp>
#include <stt/models/motion/imm.hpp>
#include <stt/models/motion/angle_space_state.hpp>
#include <stt/models/motion/state_traits.hpp>

// Measurement Models
#include <stt/models/measurement/azimuth.hpp>
#include <stt/models/measurement/elevation.hpp>
#include <stt/models/measurement/range.hpp>
#include <stt/models/measurement/range_rate.hpp>
#include <stt/models/measurement/azimuth_elevation.hpp>
#include <stt/models/measurement/azimuth_range.hpp>
#include <stt/models/measurement/azimuth_range_rate.hpp>
#include <stt/models/measurement/elevation_range.hpp>
#include <stt/models/measurement/elevation_range_rate.hpp>
#include <stt/models/measurement/range_range_rate.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/models/measurement/azimuth_elevation_range_rate.hpp>
#include <stt/models/measurement/azimuth_range_range_rate.hpp>
#include <stt/models/measurement/elevation_range_range_rate.hpp>
#include <stt/models/measurement/azimuth_elevation_range_range_rate.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/models/measurement/variable_measurement.hpp>

// Frames
#include <stt/frames/ecef.hpp>
#include <stt/frames/ned.hpp>
#include <stt/frames/enu.hpp>
#include <stt/frames/fsd.hpp>
#include <stt/frames/sensor.hpp>
#include <stt/frames/transforms.hpp>

// Platform
#include <stt/platform/truth_platform.hpp>
#include <stt/platform/covariance_platform.hpp>
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/platform/none_platform.hpp>

// Utilities
#include <stt/utils/angle_wrap.hpp>
#include <stt/utils/covariance_intersection.hpp>

// Benchmark
#include <stt/benchmark/metrics.hpp>
#include <stt/benchmark/monte_carlo.hpp>

#endif  // STT_STT_HPP
```

- [ ] **Step 2: Verify it compiles**

- [ ] **Step 3: Commit**

```bash
git add include/stt/stt.hpp
git commit -m "feat: add stt.hpp include-all header"
```

---

## Task 8: E2E Tests

**Files:**
- Create: `tests/e2e/test_e2e_linear.cpp`
- Create: `tests/e2e/test_e2e_maneuvering.cpp`
- Create: `tests/e2e/test_e2e_sensor_uncertainty.cpp`
- Create: `tests/e2e/test_e2e_all_frames.cpp`
- Modify: `tests/CMakeLists.txt`

End-to-end tests verify complete tracking scenarios with realistic parameters.

- [ ] **Step 1: Write E2E linear test**

Test: KF/EKF/UKF + CV + CartesianPosition/AzElRange in NED. Run 100-step simulation, verify RMSE below threshold and NEES within chi-squared bounds.

- [ ] **Step 2: Write E2E maneuvering test**

Test: EKF + IMM(CV, CA) + AzElRange in NED with a maneuvering target. Verify IMM adapts model probabilities.

- [ ] **Step 3: Write E2E sensor uncertainty test**

Test: EKF + CV + AzElRange with MeasNoiseProp and AugmentedState<3>. Verify both approaches handle sensor uncertainty.

- [ ] **Step 4: Write E2E all frames test**

Test: EKF + CV + AzElRange in ECEF, NED, ENU, FSD<NED>, Sensor<NED>. Verify tracking works in all frames.

- [ ] **Step 5: Commit**

```bash
git add tests/e2e/*.cpp tests/CMakeLists.txt
git commit -m "test: add end-to-end tests for linear, maneuvering, sensor uncertainty, all frames"
```

---

## Task 9: Examples

**Files:**
- Create: `examples/ekf_cv_azelr_ned.cpp`
- Create: `examples/ukf_ca_azel_ecef.cpp`
- Create: `examples/pf_ctrv_range_fsd.cpp`
- Create: `examples/imm_ekf_azel_range_rate_enu.cpp`
- Create: `examples/sensor_covariance_augmented.cpp`
- Create: `examples/sensor_covariance_meas_noise.cpp`
- Modify: `CMakeLists.txt`

Each example demonstrates a specific use case from the spec's directory structure (spec:L1031-1037).

- [ ] **Step 1: Write all examples**

Each example is a standalone `main()` showing tracker construction, initialization, predict/update loop, and state extraction.

- [ ] **Step 2: Add example build targets**

- [ ] **Step 3: Commit**

```bash
git add examples/*.cpp CMakeLists.txt
git commit -m "feat: add example programs for common tracker configurations"
```

---

## End of Stage 8

After completing all tasks, the project should:
1. Have all three RTS smoothers with backward pass refinement
2. Have TrackHistory storage integrated into all Kalman-family filters
3. Have innovation gating (gate, gatedUpdate) on all filters
4. Have covariance intersection free function
5. Have describeConfig for logging
6. Have complete benchmarking framework with RMSE/NEES/PCRLB metrics
7. Have Monte Carlo runner with 5 built-in scenarios
8. Have stt.hpp include-all header
9. Have comprehensive E2E tests covering all major use cases
10. Have 6 example programs
11. **The complete library is done.**

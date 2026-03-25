# Stage 6: Particle Filters

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the Particle Filter (bootstrap + locally optimal proposal + MCMC regularization), Bernoulli Particle Filter, and Particle Flow Filter. These handle highly nonlinear, non-Gaussian problems.

**Architecture:** PF uses sequential Monte Carlo with systematic resampling when ESS drops below threshold (spec:L228-238). BernoulliPF jointly estimates spatial state and existence probability (spec:L337-362). ParticleFlowFilter moves particles via continuous flow (spec:L364-390). All use weighted particle means for `getState()` with circular averaging for angular components (spec:L232).

**Tech Stack:** C++11, Armadillo, Google Test

**Spec Reference:** `docs/superpowers/specs/2026-03-22-single-target-trackers-design.md`

**Depends on:** Stage 5 (Platform & Specialized Filters)

---

## File Structure

| File | Responsibility |
|------|---------------|
| `include/stt/filters/particle_filter.hpp` | PF with bootstrap/locally-optimal proposals, MCMC regularization (spec:L228-238) |
| `include/stt/filters/bernoulli_particle_filter.hpp` | BernoulliPF with existence probability (spec:L337-362) |
| `include/stt/filters/particle_flow_filter.hpp` | ExactDaumHuang and GromovStochastic flows (spec:L364-390) |
| `tests/unit/test_particle_filter.cpp` | PF tests |
| `tests/unit/test_bernoulli_pf.cpp` | BernoulliPF tests |
| `tests/unit/test_particle_flow.cpp` | ParticleFlowFilter tests |

---

## Task 1: Bootstrap Particle Filter

**Files:**
- Create: `include/stt/filters/particle_filter.hpp`
- Create: `tests/unit/test_particle_filter.cpp`
- Modify: `tests/CMakeLists.txt`

Bootstrap PF: prior as proposal, systematic resampling when ESS < threshold (spec:L228-232). `setState(x0, P0)` draws `numParticles` from `N(x0, P0)` (spec:L232). `getState()` returns weighted particle mean with circular averaging for angles (spec:L232). `getCovariance()` returns weighted sample covariance (spec:L232). `getESS()` returns effective sample size (spec:L230).

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_particle_filter.cpp
#include <stt/filters/particle_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

TEST(ParticleFilterTest, Construction) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 500;
    params.resampleThreshold = 250;
    params.proposal = Proposal::Bootstrap;
    PF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
}

TEST(ParticleFilterTest, SetStateInitializesParticles) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 1000;
    PF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);

    // Weighted mean should be close to x0
    arma::vec x = tracker.getState();
    EXPECT_NEAR(arma::norm(x - x0), 0.0, 30.0);  // statistical tolerance

    // ESS should be N (all equal weights)
    EXPECT_NEAR(tracker.getESS(), 1000.0, 1.0);
}

TEST(ParticleFilterTest, SetParticlesDirectly) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 3;
    PF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    arma::mat particles(6, 3);
    particles.col(0) = {100, 200, 300, 10, 20, 30};
    particles.col(1) = {101, 201, 301, 11, 21, 31};
    particles.col(2) = {102, 202, 302, 12, 22, 32};
    arma::vec weights = {0.2, 0.3, 0.5};
    tracker.setParticles(particles, weights);

    arma::vec x = tracker.getState();
    arma::vec expected = particles * weights;
    EXPECT_NEAR(arma::norm(x - expected), 0.0, 1e-10);
}

TEST(ParticleFilterTest, PredictAdvancesParticles) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 0.001;  // small process noise
    params.numParticles = 1000;
    PF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    arma::vec x0 = {0, 0, 0, 10, 0, 0};
    tracker.setState(x0, arma::eye(6, 6) * 0.01);  // tight initial spread
    tracker.predict(1.0);

    arma::vec x = tracker.getState();
    // Should have moved approximately 10m along x
    EXPECT_NEAR(x(0), 10.0, 2.0);
}

TEST(ParticleFilterTest, UpdateConverges) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 500;
    PF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    arma::vec x_true = {100, 200, 300, 10, 0, 0};
    tracker.setState({120, 180, 310, 8, 2, -1}, arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 25.0;
    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 30; ++k) {
        x_true(0) += x_true(3) * 1.0;
        tracker.predict(1.0);
        arma::vec z = x_true.subvec(0, 2) + arma::randn(3) * 5.0;
        tracker.update(z, R, platform);
    }

    double pos_err = arma::norm(tracker.getState().subvec(0, 2) - x_true.subvec(0, 2));
    EXPECT_LT(pos_err, 30.0);
}

TEST(ParticleFilterTest, SystematicResampling) {
    // After many updates, ESS should stay above threshold (resampling prevents degeneracy)
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 500;
    params.resampleThreshold = 250;
    PF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    tracker.setState({0, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);
    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 25.0;
    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 20; ++k) {
        tracker.predict(1.0);
        arma::vec z = {10.0 * (k + 1), 0, 0};
        tracker.update(z + arma::randn(3) * 5.0, R, platform);
    }

    // ESS should be reasonable (not collapsed to 1)
    EXPECT_GT(tracker.getESS(), 10.0);
}
```

- [ ] **Step 2: Add test to CMakeLists.txt**

```cmake
stt_add_test(test_particle_filter unit/test_particle_filter.cpp)
```

- [ ] **Step 3: Write PF implementation**

Key components:
- Particle storage: matrix of column vectors + weight vector
- `setState()`: draw from `N(x0, P0)`, equal weights `1/N` (spec:L232)
- `setParticles()`: direct particle/weight initialization (spec:L232)
- `predict()`: propagate each particle through `f(x, dt)` + process noise sample from `Q(dt)` (spec:L228)
- `update()`: compute likelihood `p(z|x_i) = N(z; h(x_i), R)` for each particle, update weights (spec:L228)
- Systematic resampling when ESS < threshold (spec:L230, L1066-1067)
- `getState()`: weighted mean with circular averaging for CTRV heading and AngleSpaceState azimuth (spec:L232)
- `getCovariance()`: weighted sample covariance (spec:L232)
- `getESS()`: `1 / sum(w_i^2)` (spec:L230, L1068)

```cpp
// include/stt/filters/particle_filter.hpp
// (Full implementation following spec:L228-238)
```

- [ ] **Step 4: Run test to verify it passes**

- [ ] **Step 5: Commit**

```bash
git add include/stt/filters/particle_filter.hpp tests/unit/test_particle_filter.cpp tests/CMakeLists.txt
git commit -m "feat: add Bootstrap Particle Filter with systematic resampling"
```

---

## Task 2: Locally Optimal Proposal and MCMC Regularization

**Files:**
- Modify: `include/stt/filters/particle_filter.hpp`
- Modify: `tests/unit/test_particle_filter.cpp`

Add `Proposal::LocallyOptimal` (spec:L234-236) and `params.regularize` for MCMC regularization (spec:L238).

- [ ] **Step 1: Write tests for locally optimal proposal and MCMC**

```cpp
TEST(ParticleFilterTest, LocallyOptimalProposal) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 200;
    params.proposal = Proposal::LocallyOptimal;

    PF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    tracker.predict(1.0);
    arma::vec x = tracker.getState();
    double r = arma::norm(x.subvec(0, 2));
    double az = std::atan2(x(1), x(0));
    double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
    tracker.update({az, el, r}, R, platform);

    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(ParticleFilterTest, MCMCRegularization) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 200;
    params.regularize = true;  // (spec:L238)

    PF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
    tracker.setState({0, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 25.0;
    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 20; ++k) {
        tracker.predict(1.0);
        tracker.update({10.0 * (k + 1) + arma::randn() * 5.0, arma::randn() * 5.0, arma::randn() * 5.0},
                       R, platform);
    }

    // MCMC should prevent sample impoverishment — ESS should be higher
    EXPECT_GT(tracker.getESS(), 5.0);
}
```

- [ ] **Step 2: Implement locally optimal proposal and MCMC**

Locally optimal proposal (spec:L234-236): uses an EKF update at each particle to generate proposals incorporating the current measurement. More expensive per particle.

MCMC regularization (spec:L238): after resampling, apply Metropolis-Hastings jitter with Gaussian kernel, bandwidth via Silverman's rule.

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

```bash
git add include/stt/filters/particle_filter.hpp tests/unit/test_particle_filter.cpp
git commit -m "feat: add locally optimal proposal and MCMC regularization to PF"
```

---

## Task 3: Bernoulli Particle Filter

**Files:**
- Create: `include/stt/filters/bernoulli_particle_filter.hpp`
- Create: `tests/unit/test_bernoulli_pf.cpp`
- Modify: `tests/CMakeLists.txt`

BernoulliPF extends PF to jointly estimate spatial state and existence probability `p_exist` (spec:L337-362). Predict: `p_exist_predicted = p_S * p_exist` (spec:L358). Update with detection and without detection have separate formulas (spec:L352-360).

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_bernoulli_pf.cpp
#include <stt/filters/bernoulli_particle_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

TEST(BernoulliPFTest, Construction) {
    BernoulliPFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 500;
    params.survivalProbability = 0.99;
    params.detectionProbability = 0.9;
    params.clutterDensity = 1e-6;
    BernoulliPF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
}

TEST(BernoulliPFTest, InitialExistenceProbability) {
    BernoulliPFParams<ConstantVelocity3D<>> params;
    params.numParticles = 100;
    params.initialExistenceProbability = 0.5;  // (spec:L155)
    BernoulliPF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);
    EXPECT_NEAR(tracker.getExistenceProbability(), 0.5, 1e-12);
}

TEST(BernoulliPFTest, PredictReducesExistence) {
    // Predict: p_exist_pred = p_S * p_exist (spec:L358)
    BernoulliPFParams<ConstantVelocity3D<>> params;
    params.numParticles = 100;
    params.survivalProbability = 0.99;
    params.initialExistenceProbability = 0.8;
    BernoulliPF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);

    tracker.predict(1.0);
    EXPECT_NEAR(tracker.getExistenceProbability(), 0.99 * 0.8, 1e-10);
}

TEST(BernoulliPFTest, DetectionIncreasesExistence) {
    BernoulliPFParams<ConstantVelocity3D<>> params;
    params.numParticles = 500;
    params.survivalProbability = 0.99;
    params.detectionProbability = 0.9;
    params.clutterDensity = 1e-6;
    params.initialExistenceProbability = 0.5;
    BernoulliPF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);

    tracker.predict(1.0);
    double p_before = tracker.getExistenceProbability();

    arma::vec z = {0.0, 0.0, 1010.0};
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    tracker.update(z, R, TruthPlatform({0, 0, 0}));

    // Detection should increase existence probability (spec:L359)
    EXPECT_GT(tracker.getExistenceProbability(), p_before);
}

TEST(BernoulliPFTest, NoDetectionDecreasesExistence) {
    BernoulliPFParams<ConstantVelocity3D<>> params;
    params.numParticles = 100;
    params.detectionProbability = 0.9;
    params.initialExistenceProbability = 0.8;
    BernoulliPF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);

    tracker.predict(1.0);
    double p_before = tracker.getExistenceProbability();
    tracker.updateNoDetection();  // (spec:L353)

    // No detection with high p_D should decrease existence (spec:L360)
    EXPECT_LT(tracker.getExistenceProbability(), p_before);
}

TEST(BernoulliPFTest, ExistenceClampedAboveZero) {
    // p_exist should never reach exactly zero (spec:L358)
    BernoulliPFParams<ConstantVelocity3D<>> params;
    params.numParticles = 100;
    params.survivalProbability = 0.1;
    params.detectionProbability = 0.99;
    params.initialExistenceProbability = 0.01;
    BernoulliPF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);

    for (arma::uword i = 0; i < 100; ++i) {
        tracker.predict(1.0);
        tracker.updateNoDetection();
    }

    EXPECT_GT(tracker.getExistenceProbability(), 0.0);
}
```

- [ ] **Step 2: Write BernoulliPF implementation**

Extends PF with existence probability tracking. Existence equations from spec:L358-360.

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

```bash
git add include/stt/filters/bernoulli_particle_filter.hpp tests/unit/test_bernoulli_pf.cpp tests/CMakeLists.txt
git commit -m "feat: add Bernoulli Particle Filter with existence probability"
```

---

## Task 4: Particle Flow Filter

**Files:**
- Create: `include/stt/filters/particle_flow_filter.hpp`
- Create: `tests/unit/test_particle_flow.cpp`
- Modify: `tests/CMakeLists.txt`

ParticleFlowFilter moves particles from prior to posterior via continuous flow (spec:L364-390). Equal weights `1/N` throughout — no resampling needed (spec:L366). Two flow types: ExactDaumHuang (deterministic, spec:L370-378) and GromovStochastic (with diffusion, spec:L380-388).

Key equations (spec:L373-379):
```
M(lambda) = (lambda * H * P_bar * H^T + R)^{-1}
A(lambda) = -(1/2) * P_bar * H^T * M(lambda) * H
b(lambda) = (I + 2*lambda*A) * P_bar * H^T * M(lambda) * (z - H*x_bar)
```

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_particle_flow.cpp
#include <stt/filters/particle_flow_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

TEST(ParticleFlowTest, ExactDaumHuangConstruction) {
    ParticleFlowParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 200;
    params.flowType = FlowType::ExactDaumHuang;
    params.numFlowSteps = 30;
    ParticleFlowFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
}

TEST(ParticleFlowTest, EqualWeightsAlways) {
    // All particles retain weight 1/N (spec:L366)
    ParticleFlowParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 100;
    params.flowType = FlowType::ExactDaumHuang;
    params.numFlowSteps = 30;
    ParticleFlowFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    tracker.setState({0, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);
    tracker.update({10, 0, 0}, arma::eye(3, 3) * 10.0, TruthPlatform({0, 0, 0}));

    // ESS should be N (equal weights)
    EXPECT_NEAR(tracker.getESS(), 100.0, 1e-6);
}

TEST(ParticleFlowTest, ExactFlowConverges) {
    ParticleFlowParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 200;
    params.flowType = FlowType::ExactDaumHuang;
    params.numFlowSteps = 30;
    ParticleFlowFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    tracker.setState({0, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);
    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 25.0;
    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 20; ++k) {
        tracker.predict(1.0);
        tracker.update({10.0 * (k + 1) + arma::randn() * 5.0, arma::randn() * 5.0, arma::randn() * 5.0},
                       R, platform);
    }

    double pos_err = arma::norm(tracker.getState().subvec(0, 2) - arma::vec({200, 0, 0}));
    EXPECT_LT(pos_err, 50.0);
}

TEST(ParticleFlowTest, GromovStochasticFlow) {
    ParticleFlowParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 200;
    params.flowType = FlowType::GromovStochastic;
    params.numFlowSteps = 30;
    params.flowEpsilon = 0.1;  // (spec:L157)
    ParticleFlowFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    tracker.setState({0, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);
    tracker.update({10, 0, 0}, arma::eye(3, 3) * 10.0, TruthPlatform({0, 0, 0}));

    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(ParticleFlowTest, IncompatibleWithAugmentedState) {
    // ParticleFlowFilter + AugmentedState should be a static_assert (spec:L390)
    // This is a compile-time check — verified by attempting to instantiate
    // and confirming it fails to compile (not testable at runtime)
}
```

- [ ] **Step 2: Write ParticleFlowFilter implementation**

The exact Daum-Huang flow (spec:L370-378) and Gromov stochastic flow (spec:L380-388) move each particle along an ODE discretized into `numFlowSteps` Euler steps. Both `A(lambda)` and `b(lambda)` depend on `lambda` through the shared matrix inverse `M(lambda)` and must be recomputed at each discretization step (spec:L379).

For nonlinear measurement models, `H` is the Jacobian linearized at the prior mean (spec:L374).

**Important:** The `flowEpsilon` Tikhonov regularization parameter is only applied to `GromovStochastic` flow — it is explicitly ignored for `ExactDaumHuang` (spec:L157). The implementation must gate on `flowType` before adding `flowEpsilon * I`.

- [ ] **Step 3: Run tests**

- [ ] **Step 4: Commit**

```bash
git add include/stt/filters/particle_flow_filter.hpp tests/unit/test_particle_flow.cpp tests/CMakeLists.txt
git commit -m "feat: add Particle Flow Filter (ExactDaumHuang + GromovStochastic)"
```

---

## End of Stage 6

After completing all tasks, the project should:
1. Have bootstrap PF with systematic resampling, ESS monitoring
2. Have locally optimal proposal option for PF
3. Have MCMC regularization option for PF
4. Have BernoulliPF with joint existence probability estimation
5. Have ParticleFlowFilter with both deterministic and stochastic flow variants
6. All particle filters working with the measurement model suite
7. Circular averaging for angular state components in `getState()`

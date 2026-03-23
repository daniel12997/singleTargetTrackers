# Single Target Trackers Library — Design Specification

**Date:** 2026-03-22
**Status:** Draft

## Overview

A header-only C++11 production library for single-target tracking using Bayesian filtering. The library supports multiple filter types, motion models, measurement model combinations, and coordinate frames. It is designed for tracking a moving target from a moving platform (sensor), where the sensor position is either known exactly or given with a covariance.

All algorithmic implementations are derived from research papers, which are cited in each header file.

## Constraints

| Constraint | Value |
|---|---|
| Language | C++11 |
| Library type | Header-only |
| Linear algebra | Armadillo |
| Build system | CMake + CPM |
| Testing | Google Test |
| Documentation | Markdown |
| Performance | Reasonable production performance, zero virtual dispatch |

## Architecture

### Pattern: CRTP + Policy Types

The library uses the Curiously Recurring Template Pattern (CRTP) with policy-based design. All filter, motion model, and measurement model types are composed at compile time with zero virtual dispatch overhead.

```cpp
// Composition example
EKF<ConstantVelocity3D, AzElRange<NED>> tracker(params);
```

### Four Layers

| Layer | Role | Types |
|---|---|---|
| **Filter** | Predict/update algorithm | `KalmanFilter`, `ExtendedKalmanFilter`, `UnscentedKalmanFilter`, `ParticleFilter` |
| **Motion Model** | State transition function + process noise | `ConstantVelocity3D`, `ConstantAcceleration3D`, `ConstantTurnRate3D`, `SingerAcceleration3D`, `IMM<Models...>` |
| **Measurement Model** | Observation function + Jacobian | All non-degenerate subsets of {Az, El, R, Rr}, templated on coordinate frame |
| **Coordinate Frame** | Frame definition + transforms | `ECEF`, `NED`, `ENU`, `FSD`, `Sensor` |

**Platform model** is an orthogonal axis — `TruthPlatform` (exact sensor position) or `CovariancePlatform` (uncertain sensor position), with two uncertainty handling strategies:
- `AugmentedState` — sensor position uncertainty is folded into the filter state vector for full joint estimation
- `MeasNoiseProp` — sensor uncertainty is propagated into the measurement noise covariance as a first-order approximation

### State Vectors

All tracking is in 3D. Two state representations:

**Position + Velocity (6-state):**
```
x = [px, py, pz, vx, vy, vz]^T
```

**Position + Velocity + Acceleration (9-state):**
```
x = [px, py, pz, vx, vy, vz, ax, ay, az]^T
```

State is maintained in Cartesian coordinates in the selected coordinate frame. Measurement models handle the nonlinear conversion between state space and observation space (angles, range, range rate).

Angle-space tracking (maintaining state in az/el directly) is supported via an `AngleSpaceState` tag that switches the state representation in the motion model.

## Filter API

### Instantiation

Filters are instantiated with a parameters struct that holds all tunable values:

```cpp
EKFParams params;
params.Q = processNoiseCov;   // process noise covariance

EKF<ConstantVelocity3D, AzElRange<NED>> tracker(params);
```

Filter-specific parameters:
- **KF / EKF**: process noise covariance `Q`
- **UKF**: `Q`, sigma point parameters `alpha`, `beta`, `kappa`
- **PF**: `Q`, `numParticles`, resampling threshold

Motion model parameters (e.g., Singer correlation time, IMM transition probability matrix) are embedded in the params struct.

### Predict / Update

```cpp
tracker.setState(x0, P0);             // initial state + covariance
tracker.predict(dt);                   // propagate state forward by dt seconds
tracker.update(z, R);                  // measurement vector z, noise covariance R
tracker.update(z, R, platform);        // with platform position (truth or uncertain)

arma::vec x = tracker.getState();      // current state estimate
arma::mat P = tracker.getCovariance(); // current error covariance
```

### Platform Models

```cpp
// Sensor position known exactly
TruthPlatform platform(sensorPos);

// Sensor position uncertain — augmented state
CovariancePlatform<AugmentedState> platform(sensorPos, sensorCov);

// Sensor position uncertain — measurement noise propagation
CovariancePlatform<MeasNoiseProp> platform(sensorPos, sensorCov);
```

## Filters

### Kalman Filter (KF)

Standard linear Kalman filter. Applicable when both the motion model and measurement model are linear (rare in tracking, but serves as the baseline reference implementation).

### Extended Kalman Filter (EKF)

First-order linearization via Jacobians. Each measurement model provides an analytic Jacobian `H(x)`. Each motion model provides a state transition Jacobian `F(x, dt)`.

### Unscented Kalman Filter (UKF)

Sigma-point transform avoids explicit Jacobian computation. Uses the scaled unscented transform with parameters `alpha`, `beta`, `kappa` (tunable at instantiation). Better handles strong nonlinearities (e.g., range-only tracking, high-angle scenarios).

### Particle Filter (PF)

Sequential Monte Carlo with systematic resampling. Number of particles is tunable. Resampling is triggered when effective sample size drops below a threshold (tunable). Suitable for highly nonlinear, non-Gaussian problems.

## Motion Models

### Constant Velocity (CV)

State: `[px, py, pz, vx, vy, vz]`. Assumes zero acceleration with process noise modeling acceleration uncertainty.

### Constant Acceleration (CA)

State: `[px, py, pz, vx, vy, vz, ax, ay, az]`. Assumes constant acceleration with process noise modeling jerk.

### Constant Turn Rate and Velocity (CTRV)

State includes turn rate `omega`. Models coordinated turns in 3D. Uses nonlinear state transition — requires EKF/UKF/PF (not plain KF).

### Singer Acceleration Model

Models target acceleration as an exponentially correlated random process. Parameterized by correlation time `tau` and maximum acceleration `a_max`.

### IMM (Interacting Multiple Model)

A meta-motion-model `IMM<Models...>` that runs multiple sub-models in parallel and mixes their outputs. Templated variadically on sub-model types. Maintains per-model weights updated via measurement likelihoods.

```cpp
using MyIMM = IMM<ConstantVelocity3D, ConstantAcceleration3D, ConstantTurnRate3D>;
EKF<MyIMM, AzElRange<NED>> tracker(params);
```

IMM-specific parameters:
- Transition probability matrix (Markov chain between models)
- Initial model probabilities

The IMM motion model exposes a `updateWeights(innovation, S)` method called by the filter CRTP base via tag dispatch / SFINAE after the measurement update to adjust model probabilities.

## Measurement Models

Templated on coordinate frame. Each provides:
- `h(x, platform)` — nonlinear observation function mapping state to measurement space
- `H(x, platform)` — analytic Jacobian for EKF
- Measurement dimension `kMeasDim`

### Supported Combinations

All non-degenerate subsets of {Azimuth, Elevation, Range, RangeRate}:

| Header | Observables | Dim |
|---|---|---|
| `azimuth.hpp` | Az | 1 |
| `elevation.hpp` | El | 1 |
| `range.hpp` | R | 1 |
| `range_rate.hpp` | Rr | 1 |
| `azimuth_elevation.hpp` | Az, El | 2 |
| `azimuth_range.hpp` | Az, R | 2 |
| `azimuth_range_rate.hpp` | Az, Rr | 2 |
| `elevation_range.hpp` | El, R | 2 |
| `elevation_range_rate.hpp` | El, Rr | 2 |
| `range_range_rate.hpp` | R, Rr | 2 |
| `azimuth_elevation_range.hpp` | Az, El, R | 3 |
| `azimuth_elevation_range_rate.hpp` | Az, El, Rr | 3 |
| `azimuth_range_range_rate.hpp` | Az, R, Rr | 3 |
| `elevation_range_range_rate.hpp` | El, R, Rr | 3 |
| `azimuth_elevation_range_range_rate.hpp` | Az, El, R, Rr | 4 |

Each measurement model handles the coordinate frame conversion internally. Users pass raw sensor measurements (radians for angles, meters for range, m/s for range rate).

## Coordinate Frames

### Frame Types

Tag types used as template parameters:

- **ECEF** — Earth-Centered Earth-Fixed Cartesian
- **NED** — North-East-Down (local tangent plane)
- **ENU** — East-North-Up (local tangent plane)
- **FSD** — Forward-Starboard-Down (body-fixed, platform-relative)
- **Sensor** — Sensor-body frame

### Transforms

`transforms.hpp` provides free functions for all frame conversions with full Jacobians:

- `ecefToNed(pos, refLat, refLon, refAlt)` + Jacobian
- `nedToEcef(pos, refLat, refLon, refAlt)` + Jacobian
- `nedToEnu(pos)` + Jacobian (simple axis swap)
- `enuToNed(pos)` + Jacobian
- `nedToFsd(pos, heading, pitch, roll)` + Jacobian
- `fsdToNed(pos, heading, pitch, roll)` + Jacobian
- `ecefToLla(pos)` + Jacobian
- `llaToEcef(lat, lon, alt)` + Jacobian

All Jacobians are derived from the referenced papers and verified via numerical differentiation in tests.

## Benchmarking

### Monte Carlo Runner

`MonteCarlo<TrackerType>` generates truth trajectories, simulates noisy measurements, runs a tracker, and collects statistics across N trials.

```cpp
MonteCarloConfig cfg;
cfg.numTrials    = 1000;
cfg.simTimeSec   = 60.0;
cfg.dtSec        = 0.1;
cfg.measNoiseCov = R;

MonteCarlo<EKF<ConstantVelocity3D, AzElRange<NED>>> runner(cfg);
BenchmarkResults results = runner.run();
results.writeMarkdown("docs/benchmark/results/ekf_cv_azelr_ned.md");
```

### Metrics

**General:**
- **RMSE** — position and velocity root mean square error vs truth
- **NEES** — Normalized Estimation Error Squared (filter consistency; ideal = state dimension)
- **ANEES** — Average NEES across trials (with chi-squared confidence bounds)
- **Track loss rate** — percentage of trials where error exceeds a threshold

**Maneuvering-specific (phase-separated):**
- **Steady-state RMSE** — accuracy during non-maneuvering phases
- **Maneuver RMSE** — accuracy during maneuver phases
- **Peak error** — maximum position/velocity error during maneuver transient
- **Onset detection delay** — time from maneuver start until error drops below 2-sigma
- **Steady-state ANEES** — filter consistency when not maneuvering
- **Maneuver ANEES** — filter consistency during maneuver (overconfidence detection)
- **PCRLB** — Posterior Cramer-Rao Lower Bound as theoretical error floor reference

**Noise robustness:**
- RMSE and NEES curves swept across measurement noise sigma and process noise sigma

### Built-in Scenarios

- Constant velocity straight-line trajectory
- Maneuvering target (sinusoidal acceleration)
- Coordinated turn
- Platform moving at constant velocity with known position
- Platform moving at constant velocity with uncertain position

### Output

Benchmark results written as:
- Markdown tables in `docs/benchmark/results/`
- CSV raw data for external analysis

## Directory Structure

```
singleTargetTrackers/
├── CMakeLists.txt
├── cmake/
│   └── CPM.cmake
├── include/
│   └── stt/
│       ├── stt.hpp                              # single include-all header
│       ├── filters/
│       │   ├── filter_base.hpp                  # CRTP base
│       │   ├── kalman_filter.hpp
│       │   ├── extended_kalman_filter.hpp
│       │   ├── unscented_kalman_filter.hpp
│       │   └── particle_filter.hpp
│       ├── models/
│       │   ├── motion/
│       │   │   ├── constant_velocity.hpp
│       │   │   ├── constant_acceleration.hpp
│       │   │   ├── constant_turn_rate.hpp
│       │   │   ├── singer_acceleration.hpp
│       │   │   └── imm.hpp
│       │   └── measurement/
│       │       ├── azimuth.hpp
│       │       ├── azimuth_elevation.hpp
│       │       ├── azimuth_elevation_range.hpp
│       │       ├── azimuth_elevation_range_rate.hpp
│       │       ├── azimuth_elevation_range_range_rate.hpp
│       │       ├── azimuth_range.hpp
│       │       ├── azimuth_range_range_rate.hpp
│       │       ├── elevation.hpp
│       │       ├── elevation_range.hpp
│       │       ├── elevation_range_rate.hpp
│       │       ├── elevation_range_range_rate.hpp
│       │       ├── range.hpp
│       │       ├── range_rate.hpp
│       │       └── range_range_rate.hpp
│       ├── frames/
│       │   ├── ecef.hpp
│       │   ├── ned.hpp
│       │   ├── enu.hpp
│       │   ├── fsd.hpp
│       │   ├── sensor.hpp
│       │   └── transforms.hpp
│       ├── platform/
│       │   ├── truth_platform.hpp
│       │   └── covariance_platform.hpp
│       └── benchmark/
│           ├── metrics.hpp
│           └── monte_carlo.hpp
├── tests/
│   ├── CMakeLists.txt
│   ├── unit/
│   │   ├── test_kalman_filter.cpp
│   │   ├── test_ekf.cpp
│   │   ├── test_ukf.cpp
│   │   ├── test_particle_filter.cpp
│   │   ├── test_motion_models.cpp
│   │   ├── test_measurement_models.cpp
│   │   ├── test_transforms.cpp
│   │   └── test_benchmark.cpp
│   ├── integration/
│   │   ├── test_ekf_cv_azelr_ned.cpp
│   │   ├── test_ukf_imm_azel_ecef.cpp
│   │   └── test_platform_covariance.cpp
│   └── e2e/
│       ├── test_e2e_linear.cpp
│       ├── test_e2e_maneuvering.cpp
│       ├── test_e2e_sensor_uncertainty.cpp
│       └── test_e2e_all_frames.cpp
├── examples/
│   ├── ekf_cv_azelr_ned.cpp
│   ├── ukf_ca_azel_ecef.cpp
│   ├── pf_ctrv_range_fsd.cpp
│   ├── imm_ekf_azelrr_enu.cpp
│   ├── sensor_covariance_augmented.cpp
│   └── sensor_covariance_meas_noise.cpp
└── docs/
    ├── filters/
    ├── models/
    ├── frames/
    └── benchmark/
        └── results/
```

## Paper References

Each header file includes a comment block at the top citing the foundational paper(s) for the algorithm or math it implements. Key references include:

- **Kalman Filter**: Kalman, R. E. (1960). "A New Approach to Linear Filtering and Prediction Problems." *Journal of Basic Engineering*.
- **Extended Kalman Filter**: Standard linearization approach as described in Bar-Shalom, Li, and Kirubarajan (2001). *Estimation with Applications to Tracking and Navigation*.
- **Unscented Kalman Filter**: Julier, S. J. and Uhlmann, J. K. (1997). "A New Extension of the Kalman Filter to Nonlinear Systems." *Proc. AeroSense*.
- **Particle Filter**: Gordon, N., Salmond, D., and Smith, A. (1993). "Novel Approach to Nonlinear/Non-Gaussian Bayesian State Estimation." *IEE Proceedings F*.
- **IMM**: Blom, H. A. P. and Bar-Shalom, Y. (1988). "The Interacting Multiple Model Algorithm for Systems with Markovian Switching Coefficients." *IEEE Trans. Automatic Control*.
- **Singer Acceleration**: Singer, R. A. (1970). "Estimating Optimal Tracking Filter Performance for Manned Maneuvering Targets." *IEEE Trans. Aerospace and Electronic Systems*.
- **Maneuvering Survey**: Li, X. R. and Jilkov, V. P. (2003). "Survey of Maneuvering Target Tracking. Part I: Dynamic Models." *IEEE Trans. Aerospace and Electronic Systems*.
- **NRL TCL**: Crouse, D. F. (2017). "Basic Tracking Using Nonlinear 3D Monostatic and Bistatic Measurements." *IEEE Aerospace and Electronic Systems Magazine*.
- **Coordinate Transforms**: Implementations follow derivations in Groves, P. D. (2013). *Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems*.

Additional paper references will be identified during implementation for specific Jacobian derivations and resampling strategies.

## Design Decisions

1. **CRTP over virtual dispatch** — zero-overhead composition, fits header-only constraint, maps cleanly to the mathematical decomposition (filter algorithm, motion model, measurement model are independent axes).

2. **IMM as a motion model** — IMM is architecturally a meta-motion-model that manages multiple sub-models and their mixing weights. It provides a `updateWeights(innovation, S)` hook called by the filter via tag dispatch after measurement update.

3. **Coordinate frames as tag types** — empty structs used as template parameters, selecting transform logic at compile time. No runtime frame negotiation.

4. **Platform as a separate axis** — orthogonal to filter/model/frame selection. `TruthPlatform` vs `CovariancePlatform<Strategy>` is chosen at the call site (`tracker.update(z, R, platform)`), not baked into the tracker type.

5. **All measurement subsets** — 15 measurement model headers covering all non-degenerate subsets of {Az, El, R, Rr}. Each is a standalone header with its own `h(x)` and `H(x)`.

6. **Phase-separated benchmark metrics** — maneuvering performance is evaluated by splitting trajectories into steady-state and maneuver phases, computing RMSE, NEES, peak error, and onset detection delay per phase.

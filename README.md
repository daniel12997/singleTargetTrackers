# singleTargetTrackers (stt)

A header-only C++11 library for single-target tracking. Provides composable filters, motion models, measurement models, and coordinate frames that snap together with template parameters.

```cpp
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>

using namespace stt;

// Wire up an EKF: CV motion + az/el/range measurements in NED
EKFParams<ConstantVelocity3D<>> params;
params.q = 0.5;
EKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

tracker.setState(x_init, P_init);
tracker.predict(dt);
tracker.update(z, R, platform);
```

## Filters

| Filter | Header | Description |
|--------|--------|-------------|
| Kalman Filter | `kalman_filter.hpp` | Linear, optimal for Gaussian/linear systems |
| Extended Kalman Filter | `extended_kalman_filter.hpp` | First-order Jacobian linearization |
| Iterated EKF | `iterated_ekf.hpp` | Re-linearizes the measurement update |
| Unscented Kalman Filter | `unscented_kalman_filter.hpp` | Sigma-point transform, no Jacobians needed |
| Cubature Kalman Filter | `cubature_kalman_filter.hpp` | Spherical-radial cubature rule |
| Information Filter | `information_kalman_filter.hpp` | Information (inverse covariance) form |
| Schmidt Kalman Filter | `schmidt_kalman_filter.hpp` | Considers but doesn't estimate nuisance states |
| Square-Root KF / EKF / UKF | `sqrt_*.hpp` | Cholesky-factored covariance for numerical stability |
| Particle Filter | `particle_filter.hpp` | Sequential importance resampling (SIR) |
| Bernoulli Particle Filter | `bernoulli_particle_filter.hpp` | Joint target existence and state estimation |
| Particle Flow Filter | `particle_flow_filter.hpp` | Daum-Huang exact flow |
| PDAF | `pdaf.hpp` | Probabilistic data association wrapper |
| OOSM | `oosm.hpp` | Out-of-sequence measurement handling |

## Motion Models

| Model | State Dim | Description |
|-------|-----------|-------------|
| `ConstantVelocity3D` | 6 | Position + velocity |
| `ConstantAcceleration3D` | 9 | Position + velocity + acceleration |
| `ConstantTurnRate3D` | 7 | CTRV with turn rate |
| `SingerAcceleration3D` | 9 | Correlated acceleration (Singer model) |
| `OrnsteinUhlenbeck3D` | 6 | Mean-reverting velocity |
| `IMM<M1, M2, ...>` | varies | Interacting Multiple Model over any combination |

## Measurement Models

All measurement models are parameterized by coordinate frame (`NED`, `ENU`, `ECEF`, `FSD`, `Sensor`).

Single observables: `Azimuth`, `Elevation`, `Range`, `RangeRate`

Combinations (16 total): `AzEl`, `AzRange`, `AzElRange`, `AzElRangeRate`, `AzElRangeRangeRate`, `CartesianPosition`, `VariableMeasurement`, and more.

## Smoothers

- **Kalman Smoother** (RTS) — linear
- **Extended Kalman Smoother** — Jacobian-based
- **Unscented Kalman Smoother** — sigma-point-based
- **TrackHistory** — automatic state recording for all filters when `enableSmoothing = true`

## Coordinate Frames

`NED`, `ENU`, `ECEF`, `FSD` (forward-starboard-down), `Sensor` — with transforms between them.

## Platform Policies

- `TruthPlatform` — sensor position known exactly
- `CovariancePlatform` — sensor position with uncertainty
- `AugmentedState` — sensor uncertainty augmented into filter state
- `ConsideredState` — sensor uncertainty considered but not estimated (Schmidt KF only)
- `NonePlatform` — no platform (default)

## Benchmarking

Built-in Monte Carlo benchmarking with RMSE, NEES, ANEES, PCRLB, and track completeness metrics.

## Getting Started

### Requirements

- C++11 compiler (GCC, Clang, MSVC)
- CMake 3.14+
- [Armadillo](http://arma.sourceforge.net/) is fetched automatically via [CPM](https://github.com/cpm-cmake/CPM.cmake)

### Build

```bash
git clone https://github.com/daniel12997/singleTargetTrackers.git
cd singleTargetTrackers
cmake -B build -DSTT_ENABLE_SANITIZERS=OFF
cmake --build build
```

### Run Tests

```bash
cd build && ctest --output-on-failure
```

### Run Examples

```bash
./build/ekf_cv_azelr_ned
./build/ukf_ca_azel_ecef
./build/pf_ctrv_range_fsd
./build/imm_ekf_azel_range_rate_enu
```

### Use in Your Project (CMake)

With CPM:
```cmake
CPMAddPackage("gh:daniel12997/singleTargetTrackers@0.1.0")
target_link_libraries(your_target PRIVATE stt)
```

Or with FetchContent:
```cmake
FetchContent_Declare(stt GIT_REPOSITORY https://github.com/daniel12997/singleTargetTrackers.git GIT_TAG v0.1.0)
FetchContent_MakeAvailable(stt)
target_link_libraries(your_target PRIVATE stt)
```

## Quick Example

Track a target with constant velocity using an EKF with radar measurements in NED coordinates:

```cpp
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>

using namespace stt;

int main() {
    // Configure and create filter
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 0.5;  // process noise intensity
    EKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    // Initialize state [north, east, down, vn, ve, vd]
    arma::vec x0 = {1000, 500, -100, 10, 5, 0};
    tracker.setState(x0, arma::eye(6, 6) * 100.0);

    // Sensor at origin
    TruthPlatform platform({0, 0, 0});

    // Measurement noise: az (rad), el (rad), range (m)
    arma::mat R = arma::diagmat(arma::vec({1e-4, 1e-4, 25.0}));

    // Track loop
    for (int k = 0; k < 100; ++k) {
        tracker.predict(1.0);            // 1-second step
        tracker.update(z, R, platform);  // z = [az, el, range]
    }

    arma::vec x = tracker.getState();
    arma::mat P = tracker.getCovariance();
}
```

Swap the filter by changing one template parameter:
```cpp
// Unscented Kalman Filter — same motion/measurement models
UKFParams<ConstantVelocity3D<>> params;
UKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

// Particle Filter with a different motion model
PFParams<ConstantTurnRate3D<>> pf_params;
pf_params.numParticles = 500;
PF<ConstantTurnRate3D<>, Range<NED>> pf(pf_params);
```

## Known Limitations

- **PDAF and OOSM only work with EKF** — UKF/CKF/KF specializations not yet implemented
- **Angular measurement models only support NED frame** — ENU, ECEF, FSD, and Sensor frames are stubbed but blocked by `static_assert`
- **Not thread-safe** — `mutable` cached state in CTRV and AngleSpaceState motion models
- **No 2D motion models** — all motion models are 3D only
- **AugmentedState/MeasNoiseProp silently ignored by non-EKF filters** — only EKF implements these platform policies correctly

See [BACKLOG.md](BACKLOG.md) for the full list of known issues and planned improvements.

## Algorithm References

- Bar-Shalom, Y., Li, X.R., & Kirubarajan, T. (2001). *Estimation with Applications to Tracking and Navigation*. Wiley.
- Simon, D. (2006). *Optimal State Estimation*. Wiley.
- Daum, F. & Huang, J. (2008). Particle flow for nonlinear filters. *ICASSP*.
- Blom, H.A.P. & Bar-Shalom, Y. (1988). The interacting multiple model algorithm for systems with Markovian switching coefficients. *IEEE Trans. Automatic Control*.

## License

[MIT](LICENSE)

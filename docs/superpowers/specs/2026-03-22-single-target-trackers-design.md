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
| Thread safety | Individual tracker instances are not thread-safe. Separate instances may be used from different threads without synchronization. Free functions (`covarianceIntersection`, coordinate transforms) are thread-safe (no shared mutable state). `TrackHistory` objects returned by `getTrackHistory()` are deep copies and may be read from any thread. |
| Copy/move semantics | Tracker objects are movable but not copyable (particle filters hold large state). `TrackHistory` is both copyable and movable. |

## Architecture

### Pattern: CRTP + Policy Types

The library uses the Curiously Recurring Template Pattern (CRTP) with policy-based design. All filter, motion model, and measurement model types are composed at compile time with zero virtual dispatch overhead.

```cpp
// Composition example
EKF<ConstantVelocity3D, AzElRange<NED>> tracker(params);
```

### Five Layers

| Layer | Role | Types |
|---|---|---|
| **Filter** | Predict/update algorithm | `KalmanFilter`, `ExtendedKalmanFilter`, `IteratedEKF`, `UnscentedKalmanFilter`, `CubatureKalmanFilter`, `InformationKalmanFilter`, `SchmidtKalmanFilter`, `SqrtKalmanFilter`, `SqrtEKF`, `SqrtUKF`, `ParticleFilter`, `BernoulliParticleFilter`, `ParticleFlowFilter`, `PDAF<Filter>`, `OOSM<Filter>` |
| **Motion Model** | State transition function + process noise | `ConstantVelocity3D`, `ConstantAcceleration3D`, `ConstantTurnRate3D`, `SingerAcceleration3D`, `OrnsteinUhlenbeck3D`, `IMM<Models...>` (CV, CA, Singer, and OU optionally accept `AngleSpaceState` tag; CTRV and IMM are incompatible with `AngleSpaceState` — `static_assert`) |
| **Measurement Model** | Observation function + Jacobian | All non-empty subsets of {Az, El, R, Rr} + `CartesianPosition` + `VariableMeasurement<Frame, Observables...>`, templated on coordinate frame |
| **Coordinate Frame** | Frame definition + transforms | `ECEF`, `NED`, `ENU`, `FSD<ParentFrame>`, `Sensor<ParentFrame>` |
| **Platform Policy** | Sensor uncertainty handling | `NonePlatform` (default), `AugmentedState<3>` (position), `AugmentedState<6>` (position + velocity), `ConsideredState<N>` (Schmidt-Kalman only) |

The platform policy is the optional third template parameter on the filter (fifth conceptual layer). `NonePlatform` (default) means the platform type is determined at the call site — `TruthPlatform` or `CovariancePlatform<MeasNoiseProp>` can be passed to `update()` without affecting the tracker type. Passing `CovariancePlatform<AugmentedState<N>>` to a `NonePlatform` tracker produces a `static_assert`. `AugmentedState<N>` enlarges the state vector at compile time by `N` states and must be specified in the template signature; passing `CovariancePlatform<MeasNoiseProp>` to an `AugmentedState` tracker also produces a `static_assert`. `AugmentedState<3>` appends sensor position `[sx, sy, sz]`; `AugmentedState<6>` appends sensor position and velocity `[sx, sy, sz, svx, svy, svz]`. Use `AugmentedState<6>` when the measurement model includes range rate and sensor velocity uncertainty matters; use `AugmentedState<3>` otherwise:

```cpp
EKF<ConstantVelocity3D, AzElRange<NED>>                          // default: no augmentation
EKF<ConstantVelocity3D, AzElRange<NED>, AugmentedState<3>>       // augmented sensor position
EKF<ConstantVelocity3D, AzElRangeRr<NED>, AugmentedState<6>>    // augmented sensor pos + vel
```

Not all filter-model combinations are valid. `KalmanFilter` (and its variants `SqrtKalmanFilter`, `InformationKalmanFilter`) requires both linear motion and linear measurement models — in practice, CV, CA, Singer, or OU with `CartesianPosition` (a linear measurement model where `h(x) = Hx` extracts position directly from the state vector, included for reference/testing and as a baseline). Singer and OU qualify because their `F(dt)` depends on `dt` and model parameters but not on the state, making them linear (state-independent) transitions. `KalmanFilter` + `CartesianPosition` + `AugmentedState<N>` is also valid — the augmented sensor states have constant model (identity transition) and `H` remains a constant selection matrix, preserving full linearity. CTRV, `AngleSpaceState` motion models, and IMM require EKF/UKF/CKF/PF (or their variants). `KalmanFilter` + `IMM` is disallowed (`static_assert`) even when all sub-models are linear, because the IMM mixing step (probability-weighted state combination) is a nonlinear operation. `AngleSpaceState` is incompatible with CTRV (both reparameterize the state away from Cartesian; combining them is ill-defined) and with IMM (`static_assert`). `PDAF` and `OOSM` are filter wrappers that accept any base filter type. Invalid combinations produce a `static_assert` at compile time.

**Platform model** is an orthogonal axis — `TruthPlatform` (exact sensor position) or `CovariancePlatform` (uncertain sensor position), with two uncertainty handling strategies:
- `AugmentedState<N>` — sensor uncertainty is folded into the filter state vector for full joint estimation (`N=3` for position, `N=6` for position + velocity). **Note on `AugmentedState<6>`:** the sensor sub-state uses constant model (identity transition) (`F_sensor = I_6`) — sensor velocity does NOT integrate into sensor position during predict. This is appropriate when the sensor position is externally measured at each update, not dead-reckoned. For fast-moving sensors with infrequent updates, the constant-model assumption introduces systematic error between updates; prefer `AugmentedState<3>` (position only) instead, and provide sensor velocity via `CovariancePlatform` with a 6×6 covariance so that velocity uncertainty is propagated into `R_effective` via `MeasNoiseProp` at the call site
- `MeasNoiseProp` — sensor uncertainty is propagated into the measurement noise covariance as a first-order approximation: `R_effective = R + J_p * P_platform * J_p^T`, where `J_p` is the Jacobian of `h(x, platform)` with respect to the platform state, evaluated at the current state estimate and platform position (Bar-Shalom, Li & Kirubarajan, 2001). When a 6×6 platform covariance is provided but the measurement model does not include range rate, `J_p` with respect to platform velocity is zero (angular and range measurements depend only on platform position), so only the 3×3 position block of `P_platform` contributes to `R_effective`

### State Vectors

All tracking is in 3D. Five state representations:

**Position + Velocity (6-state):** Used by CV and OU (same layout).
```
x = [px, py, pz, vx, vy, vz]^T
```

**Position + Velocity + Turn Rate (7-state):** Used by CTRV. Velocity is parameterized as speed + heading + pitch with a turn rate on heading.
```
x = [px, py, pz, v, heading, pitch, omega]^T
```

**Position + Velocity + Acceleration (9-state):** Used by CA, Singer.
```
x = [px, py, pz, vx, vy, vz, ax, ay, az]^T
```

State is maintained in Cartesian coordinates in the selected coordinate frame (except CTRV, which uses speed + heading + pitch). Measurement models handle the nonlinear conversion between state space and observation space (angles, range, range rate).

**Angle-space state (optional, 6 or 9-state):** Enabled via an `AngleSpaceState` tag on the motion model (e.g., `ConstantVelocity3D<AngleSpaceState>`). Supported by CV (6-state), CA (9-state), Singer (9-state), and OU (6-state). Not compatible with CTRV or IMM (`static_assert` — triggers if any sub-model uses `AngleSpaceState`) — CTRV already uses a non-Cartesian state parameterization, and IMM mixing in angle space is ill-defined due to the platform-relative coordinate system.

6-state (velocity-level):
```
x = [az, el, r, az_dot, el_dot, r_dot]^T
```

9-state (acceleration-level, used with `ConstantAcceleration3D<AngleSpaceState>`):
```
x = [az, el, r, az_dot, el_dot, r_dot, az_ddot, el_ddot, r_ddot]^T
```

Where `r_dot` is range rate and `r_ddot` is range acceleration. Maintains state directly in sensor measurement space (angles and range are relative to the platform). The measurement update becomes near-linear (for models using az/el/r/r_dot, `h(x)` is a direct extraction), but the predict step is nonlinear even for constant-velocity targets because straight-line motion in Cartesian produces curved trajectories in angle space. Requires EKF/UKF/PF (not plain KF).

The `AngleSpaceState` tag switches the motion model's `f(x, dt)` and `F(x, dt)` to operate in angle-space coordinates: internally converts to Cartesian using the platform position at time `t`, propagates using the base motion model, and converts back to angle space using the platform position at time `t+dt`. The platform position at `t+dt` is extrapolated via first-order linear extrapolation: `platform_pos(t+dt) = platform_pos(t) + platform_vel(t) * dt`. This extrapolation is in the tracking frame's Cartesian coordinates (e.g., ECEF meters, not geodetic). For large `dt`, the linear extrapolation introduces two error sources: (1) for ECEF frames, Earth curvature error proportional to `dt² * v² / R_earth`, and (2) for maneuvering platforms (in any frame), platform acceleration error of `0.5 * a_platform * dt²`. Use smaller predict intervals or provide updated platform positions for such scenarios. Because the state is platform-relative, the predict step requires the platform position. All trackers support both `predict(dt)` and `predict(dt, platform)`. For Cartesian-state models, the platform argument to `predict()` is ignored. For `AngleSpaceState` trackers, `predict(dt, platform)` uses the provided platform as the platform state at time `t` (start of predict interval) — the platform at `t+dt` is extrapolated internally; `predict(dt)` uses the cached platform from the most recent `update()` call. Calling `predict(dt)` before the first `update()` on an `AngleSpaceState` tracker is a runtime error (no cached platform).

The EKF Jacobian for the angle-space predict step is the chain rule of the composite conversion: `F_as(x, dt) = J_c2s(x_cart_pred, p_{t+dt}) * F_cart(x_cart, dt) * J_s2c(x_as, p_t)`, where `J_s2c` is the Jacobian of spherical-to-Cartesian conversion (for the full state vector including velocity/acceleration), `F_cart` is the base motion model's Cartesian Jacobian, and `J_c2s` is the Jacobian of Cartesian-to-spherical conversion. For UKF/CKF, sigma points are propagated through the composite function directly and no explicit Jacobian is needed.

Process noise `Q` is transformed to angle space at each predict step via `J * Q_cart * J^T`, where `J = J_c2s(x_cart_pred, p_{t+dt})` is the Jacobian of the Cartesian-to-spherical conversion evaluated at the **predicted Cartesian state** (after Cartesian propagation, before conversion back to angle space). This is consistent with the EKF noise Jacobian derivation: the process noise enters in Cartesian space at the predicted state, so the linearization of the angle-space conversion must be taken at that point. For the Particle Filter, `Q` is computed once at the weighted particle mean (not per-particle) and shared across all particles for process noise sampling. This is an approximation that avoids per-particle Jacobian evaluation; it is accurate when the particle cloud is compact relative to the nonlinearity of the coordinate transformation (roughly, angular spread < 10° and range spread < 10% of mean range). When the particle cloud is widely spread, the shared `Q` will be incorrect for particles far from the mean, causing suboptimal but not catastrophic behavior — the particle weights will compensate during resampling, at the cost of increased weight degeneracy. Useful for angle-only tracking or scenarios where angular measurements dominate.

**AngleSpaceState + AugmentedState interaction:** When both are active, the predict step uses the sensor position from the augmented portion of the state vector (pre-predict value) as the platform reference for the angle-space Cartesian-to-spherical conversion. The augmented sensor states are then propagated as constants (constant model (identity transition)) in the same predict step. There is no circular dependency — the sensor position is read before the state is modified. The predict-step Jacobian `F` for the full augmented state has nonzero cross-blocks `∂f_target/∂(sensor_pos)` because the angle-space conversion depends on sensor position. These cross-blocks are computed analytically from the chain rule of the Cartesian-to-spherical conversion with respect to the sensor position and are included in the EKF/UKF predict step. For UKF/CKF, the sigma points are generated from the full augmented covariance, so these cross-couplings are captured automatically.

### State Traits

`state_traits<MotionModel>` is a compile-time trait struct that bridges motion models and measurement models. Measurement models are templated on the motion model and use `state_traits` to extract the information they need from the state vector without knowing the motion model's internal layout. Each motion model specializes this trait:

| Trait member | Type | Description |
|---|---|---|
| `kStateDim` | `static constexpr int` | Total state vector dimension |
| `positionIndices()` | `std::array<int, 3>` | Indices of the primary position triple (`[px, py, pz]` for Cartesian models, `[az, el, r]` for AngleSpaceState) |
| `velocity(x)` | `arma::vec3` | Extract or compute `[vx, vy, vz]` from state `x` (identity for Cartesian models, nonlinear conversion for CTRV) |
| `velocityJacobian(x)` | `arma::mat` | Jacobian of `velocity(x)` w.r.t. the full state (3×n). Identity rows for Cartesian models; analytic Jacobian of `(v,heading,pitch) → (vx,vy,vz)` for CTRV |
| `kIsCartesianVelocity` | `static constexpr bool` | `true` for CV/CA/Singer, `false` for CTRV and AngleSpaceState variants. When `false`, measurement models must use `velocityJacobian(x)` for the velocity extraction chain — this flag indicates nonlinear extraction, not specifically angle-space |
| `kIsAngleSpace` | `static constexpr bool` | `true` only for AngleSpaceState variants. Measurement models use this to dispatch between the Cartesian `h(x)` path and the direct-extraction angle-space path. Distinguishes AngleSpaceState (where `velocity()` returns angle-space rates) from CTRV (where `velocity()` returns Cartesian velocity via nonlinear conversion) |

For `AngleSpaceState` variants, `state_traits` reflects the angle-space layout: `positionIndices()` returns `{0, 1, 2}` (the `[az, el, r]` components), `velocity(x)` returns `[az_dot, el_dot, r_dot]` (angle-space rates, not Cartesian velocity), and `kIsCartesianVelocity` is `false`. Measurement models for `AngleSpaceState` trackers use these traits to perform direct extraction from the state vector (since the state is already in measurement space), rather than the nonlinear Cartesian-to-spherical conversion used with Cartesian-state models.

## Filter API

### Instantiation

Filters are instantiated with a parameters struct that holds all tunable values:

```cpp
EKFParams<ConstantVelocity3D> params;
params.q = 1.0;   // process noise spectral density, one-sided acceleration PSD (m²/s³ for CV)

EKF<ConstantVelocity3D, AzElRange<NED>> tracker(params);
```

Filter-specific parameters:
- **KF / EKF**: (none beyond motion model params)
- **UKF**: sigma point parameters `alpha`, `beta`, `kappa`
- **PF**: `numParticles`, resampling threshold (default `N/2`)

Motion model parameters are embedded in the params struct. The motion model constructs `Q(dt)` internally at each predict step — the user never provides a raw `Q` matrix.

**Params struct contents** (templated on motion model, with optional filter/frame fields):

| Parameter | Owner | Used by |
|---|---|---|
| `q` | Motion model | CV (m²/s³), CA (m²/s⁵) |
| `q_v`, `q_ang`, `q_omega` | Motion model | CTRV |
| `tau`, `a_max` | Motion model | Singer |
| `tau_ou`, `q_ou` | Motion model | Ornstein-Uhlenbeck |
| `transitionMatrix`, `initialProbs` | Motion model | IMM |
| `immDefaultVariance` | Motion model | IMM (default: 1e6; diagonal variance for unmapped states when projecting smaller sub-models to the common state space) |
| `alpha`, `beta`, `kappa` | Filter | UKF |
| `maxIterations`, `convergenceTol` | Filter | IEKF (defaults: 10, 1e-6) |
| `numParticles`, `resampleThreshold` | Filter | PF, BernoulliPF, ParticleFlowFilter (default: N/2) |
| `proposal` | Filter | PF (`Bootstrap` or `LocallyOptimal`) |
| `regularize` | Filter | PF (MCMC regularization, default: false) |
| `survivalProbability` | Filter | BernoulliPF |
| `initialExistenceProbability` | Filter | BernoulliPF (default: 0.5; initial value of `p_exist`, must be > 0) |
| `detectionProbability`, `clutterDensity` | Filter | BernoulliPF, PDAF |
| `flowType`, `numFlowSteps`, `flowEpsilon` | Filter | ParticleFlowFilter (`flowEpsilon`: Tikhonov regularization for Gromov diffusion covariance `Q_flow + flowEpsilon * I`, default 0.1; ignored for ExactDaumHuang) |
| `consideredInitialState`, `consideredInitialCov` | Platform policy | `ConsideredState<N>` (SchmidtKF) |
| `consideredProcessNoise` | Platform policy | `ConsideredState<N>` (optional drift noise, default: zero) |
| `consideredJacobian` | Platform policy | `ConsideredState<N>` (function object: `(x, c, platform) → H_c`) |
| `pdaGateThreshold` | Filter | PDAF (chi-squared gate threshold for gate volume) |
| `maxLag`, `historyDepth` | Filter | OOSM |
| `enableSmoothing` | Filter | All (enables TrackHistory storage, default: false) |
| `refLat`, `refLon`, `refAlt` | Frame | NED/ENU (ignored for other frames) |
| `initialSensorCov` | Platform policy | `AugmentedState<N>` (initial sensor uncertainty; 3×3 for `N=3`, 6×6 for `N=6`) |

FSD/Sensor frame parameters (platform heading/pitch/roll, mounting angles) are not in the params struct — they are provided at each `update()` call via the platform object, since they change over time with platform motion.

### Predict / Update

```cpp
tracker.setState(x0, P0);             // initial state + covariance (target-only)
tracker.predict(dt);                   // propagate state forward by dt seconds
tracker.predict(dt, platform);         // with platform (required for AngleSpaceState, ignored otherwise)
tracker.update(z, R);                  // assumes sensor at origin with zero velocity
tracker.update(z, R, platform);        // with platform position (truth or uncertain)
tracker.update(z, R, platform, mask);  // VariableMeasurement only: update with observable subset
// For fixed measurement models: z.n_rows must equal kMeasDim and R must be kMeasDim × kMeasDim (compile-time dimension, runtime size check)
// For VariableMeasurement: z.n_rows and R dimensions must match the number of active observables in mask (runtime check only)

arma::vec x = tracker.getState();      // current target state estimate
arma::mat P = tracker.getCovariance(); // current target error covariance
```

`getState()` and `getCovariance()` always return the **target-only** portion, regardless of whether `AugmentedState` is active. For `AugmentedState` trackers, the augmented sensor state is accessible via `getSensorState()` and `getSensorCovariance()`. `setState(x0, P0)` accepts the target-only state; the sensor portion of the augmented state is initialized with zero position (and zero velocity for `AugmentedState<6>`) and covariance from `initialSensorCov` in the params struct. The sensor position is overwritten with the actual platform position on the first `update()` call. On subsequent `update()` calls, the augmented sensor state participates in the standard Kalman update — it is NOT overwritten with the new platform position. The augmented sensor state evolves through the joint estimation process (predict with constant model (identity transition), update jointly with target state). The platform position provided to `update()` is used only for coordinate frame conversions in the measurement model; the augmented sensor state in the filter is the estimated sensor position, which converges toward the true sensor position through measurements. Calling `predict()` before the first `update()` on an `AugmentedState` tracker uses the zero-initialized sensor position, which in ECEF is the center of the Earth and in NED/ENU is the reference origin — this will produce incorrect results in most practical scenarios. The caller must ensure `update()` is called before `predict()` for `AugmentedState` trackers. Violating this is not a runtime error (unlike `AngleSpaceState`), but the results will be silently wrong. The `predict(dt, platform)` overload accepts `TruthPlatform` or `CovariancePlatform`. For `AngleSpaceState` models, both platform position and velocity are used: the Cartesian-to-angle-space conversion at `t` uses the current platform position, and the conversion at `t+dt` uses the platform position extrapolated via platform velocity. If platform velocity defaults to zero (omitted by caller) while the platform is actually moving, the predict step will introduce systematic error — the caller should always provide accurate platform velocity for `AngleSpaceState` trackers. For Cartesian-state models, this argument is ignored.

### Initialization

Computing `x0` and `P0` from initial measurements is the caller's responsibility. The library provides no built-in initialization helpers — the user calls `tracker.setState(x0, P0)` with their own initial estimate.

Guidance for common cases:
- **Az/El/R available**: Convert the first measurement to Cartesian position directly. Set velocity to zero. `P0` diagonal: position uncertainty from measurement noise propagation, velocity uncertainty from expected target dynamics.
- **Az/El only (no range)**: State is unobservable from a single measurement. The caller must supply an assumed range or use multiple measurements with triangulation/two-point differencing before initializing the filter.
- **Range only (no angles)**: Provides a sphere of uncertainty. The caller must supply bearing from another source, or use multiple range measurements from different sensor positions to triangulate before initializing the filter.
- **Range + range-rate only (no angles)**: Provides range and radial velocity but no angular information. Same initialization requirements as range-only — the caller must supply bearing from another source.
- **Range-rate only**: Provides no spatial information. Must be combined with other observables or caller-supplied position estimate.
- **CTRV**: Initialize speed, heading, pitch from two-point differencing on position estimates. Set `omega = 0` with `sigma_omega` set to the maximum expected turn rate (e.g., `a_max / v` where `a_max` is the maximum lateral acceleration and `v` is the initial speed estimate).
- **AngleSpaceState**: Convert the first measurement to `[az, el, r]` relative to the sensor platform. If the measurement is already in sensor-relative spherical coordinates (e.g., Az/El/R), use it directly. Set velocity components `[az_dot, el_dot, r_dot]` to zero. `P0` diagonal: angular uncertainties from measurement noise, range uncertainty from measurement noise, rate uncertainties from expected target dynamics divided by range (angle rates scale inversely with range). For 9-state variants, set acceleration components to zero with corresponding uncertainty.

### Platform Models

```cpp
// Sensor position known exactly (stationary or with known velocity)
TruthPlatform platform(sensorPos, sensorVel);

// Sensor position uncertain — measurement noise propagation (call-site)
CovariancePlatform<MeasNoiseProp> platform(sensorPos, sensorVel, sensorCov);

// Sensor position uncertain — augmented state (must match tracker template)
// EKF<ConstantVelocity3D, AzElRange<NED>, AugmentedState<3>> tracker(params);
CovariancePlatform<AugmentedState<3>> platform(sensorPos, sensorVel, sensorCov);
```

## Filters

### Kalman Filter (KF)

Standard linear Kalman filter. Applicable when both the motion model and measurement model are linear (rare in tracking, but serves as the baseline reference implementation).

### Extended Kalman Filter (EKF)

First-order linearization via Jacobians. Each measurement model provides an analytic Jacobian `H(x, platform)`. All motion models provide both `f(x, dt)` (nonlinear state transition function) and `F(x, dt)` (its Jacobian). For linear models (CV, CA, Singer), `f(x, dt) = F * x` but both are still provided through the same interface.

### Unscented Kalman Filter (UKF)

Sigma-point transform avoids explicit Jacobian computation. Uses the scaled unscented transform with parameters `alpha`, `beta`, `kappa` (tunable at instantiation). Better handles strong nonlinearities (e.g., range-only tracking, high-angle scenarios). The UKF uses the additive-noise approach: sigma points are generated from the state covariance only, and process noise `Q` is added to the propagated covariance after the predict step (not noise-augmented sigma points). This is simpler and sufficient for most tracking applications. When used with `AugmentedState` (the platform policy, not UKF noise augmentation), sigma points are generated from the full augmented covariance (target + sensor states), increasing the sigma point count from `2n+1` to `2(n+n_aug)+1`.

### Particle Filter (PF)

Sequential Monte Carlo (bootstrap particle filter) using the prior as the proposal distribution. Systematic resampling is triggered when the effective sample size (ESS) drops below a tunable threshold (default: `N/2`). Number of particles is tunable. `getESS()` returns the current effective sample size for degeneracy monitoring. Suitable for highly nonlinear, non-Gaussian problems. Typical particle counts: 200–1000 for 6-state problems, 1000–5000 for 9-state problems. With `AugmentedState<6>` (15+ total states), 5000–10000+ particles may be needed due to the curse of dimensionality; consider the locally optimal proposal or Kalman-family filters for high-dimensional states.

`setState(x0, P0)` initializes the particle cloud by drawing `numParticles` samples from `N(x0, P0)` with equal weights `1/N`. For non-Gaussian initialization, `setParticles(particles, weights)` accepts a pre-computed particle set (matrix of column vectors) and weight vector directly. When `AugmentedState<N>` is active, each particle carries the full augmented state (target + sensor). The target portion is sampled from `N(x0, P0)` as usual; the sensor portion of all particles is initialized to zero position (and zero velocity for `AugmentedState<6>`) — all particles share the same initial sensor state. On the first `update()` call, the sensor portion of all particles is set to the platform position from that call, then sensor noise is sampled per-particle from `N(0, initialSensorCov)` and added. Subsequent updates propagate sensor uncertainty through the standard PF resampling mechanism. `getState()` returns the weighted particle mean. For states containing wrapping angular components (CTRV heading, AngleSpaceState azimuth), `getState()` uses the circular mean (`atan2(sum w_i * sin(theta_i), sum w_i * cos(theta_i))`) to correctly handle the ±pi wrapping boundary. When the resultant length `sqrt(S² + C²)` is near zero (particles spread uniformly around the circle), the circular mean is poorly defined; in this degenerate case the standard weighted mean is used as a fallback. Elevation is bounded to `(-pi/2, pi/2)` and does not wrap, so standard weighted mean is used for elevation. `getCovariance()` returns the weighted sample covariance, using wrapped differences for azimuth and heading components. These match the API contract of the Kalman-family filters, though the underlying distribution may be multimodal.

The bootstrap PF supports two alternative proposal distributions via the `proposal` parameter:
- `Proposal::Bootstrap` (default) — prior as proposal
- `Proposal::LocallyOptimal` — uses an EKF update at each particle to generate proposals that incorporate the current measurement, reducing weight degeneracy when measurement noise is small relative to process noise. More expensive per particle but requires fewer particles for equivalent performance.

Optional MCMC regularization (`params.regularize = true`): after resampling, applies a Metropolis-Hastings jitter step using a Gaussian kernel to prevent sample impoverishment. Kernel bandwidth is set via Silverman's rule from the particle cloud covariance.

### Iterated Extended Kalman Filter (IEKF)

Predict step is identical to EKF. The update step iteratively re-linearizes `H(x)` at the updated state estimate and repeats until convergence or maximum iterations:

```
x_0 = x_predicted
for i = 0, 1, ..., maxIterations-1:
    H_i = H(x_i, platform)
    S_i = H_i * P_predicted * H_i^T + R
    K_i = P_predicted * H_i^T * S_i^{-1}
    x_{i+1} = x_predicted + K_i * (z - h(x_i, platform) - H_i * (x_predicted - x_i))
    dx = x_{i+1} - x_i
    if dx^T * P_predicted^{-1} * dx < convergenceTol: break
P_updated = (I - K_final * H_final) * P_predicted * (I - K_final * H_final)^T + K_final * R * K_final^T
```

The term `H_i * (x_predicted - x_i)` accounts for the re-linearization offset. The final covariance uses the Joseph form with the last iteration's Jacobian and gain. Significantly improves accuracy for highly nonlinear measurement models (e.g., bearings-only tracking, high-angle scenarios).

Filter-specific parameters:
- `maxIterations` (default 10) — maximum re-linearization iterations per update
- `convergenceTol` (default 1e-6) — convergence threshold on the covariance-weighted state change norm `dx^T * P_predicted^{-1} * dx` where `P_predicted` is the predicted covariance (constant across iterations, per Bell & Cathey 1993), which is dimensionless and handles mixed-unit states (e.g., position in meters and velocity in m/s) without scale bias

### Cubature Kalman Filter (CKF)

Uses the third-degree spherical-radial cubature rule instead of sigma points. Generates `2n` cubature points (vs UKF's `2n+1`) with equal weights `1/(2n)`:
```
xi_i     = x + sqrt(n) * L * e_i,    i = 1, ..., n
xi_{n+i} = x - sqrt(n) * L * e_i,    i = 1, ..., n
```
where `L` is the Cholesky factor of `P` (`P = L * L^T`) and `e_i` is the i-th unit vector. No tuning parameters — unlike UKF, there are no alpha/beta/kappa to set, and all cubature points share identical weights `1/(2n)` for both mean and covariance computations (the UKF's zeroth sigma point has distinct weights). More principled than UKF for higher-dimensional states (e.g., with `AugmentedState<6>`). Same template composition as UKF: `CKF<ConstantVelocity3D, AzElRange<NED>>`. The predict and update steps follow the same structure as the UKF — propagate cubature points through `f(x, dt)` or `h(x, platform)`, then compute the predicted mean, covariance, and cross-covariance using equal weights `1/(2n)`:
```
P_xz = sum_{i=1}^{2n} (1/(2n)) * (xi_i^x - x_predicted) * (h(xi_i^x) - z_predicted)^T
```
The Kalman gain is `K = P_xz * S^{-1}` where `S` is the innovation covariance computed from the measurement-transformed cubature points (note: `S` here is the innovation covariance, not the Cholesky factor `L` defined above for cubature point generation).

### Information Kalman Filter (IKF)

Operates in the information (inverse-covariance) domain. Internally maintains the information matrix `Y = P^{-1}` and information state `y = P^{-1} * x`. The measurement update is additive (valid because IKF is restricted to the linear measurement model `z = H*x + v`, so the information contribution of a measurement is `H^T R^{-1} z`):
```
Y_updated = Y_predicted + H^T * R^{-1} * H
y_updated = y_predicted + H^T * R^{-1} * z
```
This makes multi-sensor fusion efficient — fusing N simultaneous measurements is N matrix additions rather than N sequential Kalman updates. To fuse multiple measurements, call `update()` multiple times between `predict()` calls; each call additively accumulates information. `setState(x0, P0)` internally computes `Y0 = P0^{-1}` and `y0 = Y0 * x0`; `P0` must be positive definite. The predict step operates in covariance form:
```
P_{k|k} = Y_{k|k}^{-1}
x_{k|k} = P_{k|k} * y_{k|k}
P_{k+1|k} = F * P_{k|k} * F^T + Q
x_{k+1|k} = F * x_{k|k}
Y_{k+1|k} = P_{k+1|k}^{-1}
y_{k+1|k} = Y_{k+1|k} * x_{k+1|k}
```
This requires two matrix inversions per predict step, making predict more expensive than the standard KF. The efficient additive update compensates when multiple sensors report simultaneously. `getState()` and `getCovariance()` convert back from information form. `TrackHistory` stores the converted `(x, P)` form (not the information form), computed at each predict/update step to avoid batch conversion overhead at retrieval time. Requires linear motion and measurement models (same restriction as `KalmanFilter`).

### Schmidt-Kalman Filter (SchmidtKF)

Partitions the state into estimated parameters and "considered" (unestimated) parameters. Considered parameters contribute to the covariance and affect the Kalman gain, but their own Kalman gain rows are zeroed — they are never updated by measurements. This is distinct from `AugmentedState`, where the augmented states are updated jointly. Schmidt-Kalman is appropriate for modeling systematic biases (sensor alignment errors, atmospheric refraction, clock drift) where you want to account for their uncertainty without estimating them.

SchmidtKF uses EKF-style first-order linearization for both the motion and measurement models. It supports all nonlinear motion and measurement model combinations (same as EKF). The considered states enter the measurement Jacobian as additional columns `H_c`; these columns are used in the covariance update but zeroed in the gain. The user provides a `consideredJacobian` function object in the params struct: `H_c = consideredJacobian(x, considered_state, platform)` returns a `kMeasDim × N` matrix representing `∂h/∂c` where `c` is the considered state vector. For the common case of additive sensor biases (e.g., azimuth/elevation alignment offsets), this is a constant matrix selecting the affected measurement components.

Template composition uses a `ConsideredState<N>` policy (analogous to `AugmentedState<N>`):
```cpp
SchmidtKF<ConstantVelocity3D, AzElRange<NED>, ConsideredState<3>> tracker(params);
```
Params: `consideredInitialState` (initial values), `consideredInitialCov` (initial uncertainty), `consideredProcessNoise` (optional drift noise covariance, default: zero/no drift).

The SchmidtKF maintains a joint covariance partitioned into estimated and considered blocks. The predict step propagates this joint covariance:
```
P_xx_pred = F * P_xx * F^T + Q
P_xc_pred = F * P_xc
P_cc_pred = P_cc + Q_considered
```
where `P_xx` is the estimated state covariance, `P_xc` is the estimated-to-considered cross-covariance, `P_cc` is the considered state covariance, `F` is the transition Jacobian, `Q` is the target process noise, and `Q_considered` is the `consideredProcessNoise` (zero if omitted). The considered state itself is constant: `c_pred = c`.

The update step uses the predicted covariance blocks (output of the predict step) to compute the innovation covariance including considered-state contributions, then zeros the gain for the considered states:
```
H_x = H(x_pred, platform)                                        // measurement Jacobian w.r.t. estimated state
H_c = consideredJacobian(x_pred, c, platform)                    // measurement Jacobian w.r.t. considered state
S = H_x*P_xx_pred*H_x^T + H_x*P_xc_pred*H_c^T + H_c*P_xc_pred^T*H_x^T + H_c*P_cc_pred*H_c^T + R
K = (P_xx_pred * H_x^T + P_xc_pred * H_c^T) * S^{-1}            // gain only for estimated state; no K_c rows
x_updated = x_pred + K * (z - h(x_pred, c))
P_xx_upd = (I - K*H_x) * P_xx_pred * (I - K*H_x)^T + K * R * K^T
         + K * H_c * P_cc_pred * H_c^T * K^T
         - (I - K*H_x) * P_xc_pred * H_c^T * K^T
         - K * H_c * P_xc_pred^T * (I - K*H_x)^T              // extended covariance update including considered-state error (note: does not guarantee PSD by construction due to the cross-term subtractions; verify PSD in tests)
P_xc_upd = P_xc_pred - K * (H_x * P_xc_pred + H_c * P_cc_pred)
P_cc_upd = P_cc_pred                                            // unchanged — considered states are never updated
```
The cross-terms in `S` ensure the innovation covariance accounts for considered-state uncertainty, which widens the predicted measurement spread and reduces the Kalman gain. This is the defining characteristic of the Schmidt-Kalman filter: the covariance properly reflects considered-state uncertainty without attempting to estimate those states.

`ConsideredState<N>` is mutually exclusive with `AugmentedState<N>` (`static_assert`). `ConsideredState<N>` is only valid with `SchmidtKF` (`static_assert`) — other filters do not implement the gain-zeroing logic required for considered parameters. `N` is a generic integer — not limited to sensor uncertainty. Common uses: `ConsideredState<3>` for sensor alignment biases (azimuth, elevation, roll offsets), `ConsideredState<1>` for atmospheric refraction, `ConsideredState<2>` for clock drift. The semantics of the `N` parameters are defined by the user through `consideredInitialState` and the measurement Jacobian with respect to the considered states.

### Square-Root Filters (SqrtKF, SqrtEKF, SqrtUKF)

Operate on the Cholesky factor `L` of the covariance (`P = L * L^T`) rather than the covariance itself. All predict and update math is reformulated in terms of triangular matrix operations (QR decomposition, Cholesky up/downdates), guaranteeing positive semi-definiteness at every step without explicit symmetry enforcement. Improved numerical stability for ill-conditioned problems or long-running filters where covariance can degrade.

Same template composition and API as their non-square-root counterparts. `getCovariance()` reconstructs `P = L * L^T`. `getCovarianceCholesky()` returns the factor `L` directly for users who want to avoid the reconstruction.

### Bernoulli Particle Filter (BernoulliPF)

Extends the bootstrap particle filter to jointly estimate the target's spatial state and its existence probability `p_exist`. The predict step applies a configurable survival probability `p_S`. The update step incorporates detection probability `p_D` and clutter density `lambda_c` to update both the spatial distribution and the existence probability.

```cpp
BernoulliPFParams<ConstantVelocity3D> params;
params.numParticles = 500;
params.survivalProbability = 0.99;
params.detectionProbability = 0.9;
params.clutterDensity = 1e-6;

BernoulliPF<ConstantVelocity3D, AzElRange<NED>> tracker(params);
```

The update supports two cases:
- `update(z, R, platform)` — target detected with measurement `z`. Updates both spatial state and existence probability upward.
- `updateNoDetection()` — no measurement received this scan. Decreases existence probability based on `p_D` (a detectable target that was not detected is less likely to exist).

`getExistenceProbability()` returns the current existence estimate. `getState()` and `getCovariance()` return the spatial state regardless of existence probability — when `p_exist` is low, the spatial estimate may be stale. Useful for integrated track initiation and termination directly within the filter, without external track management logic.

The existence probability equations:
- **Predict:** `p_exist_predicted = p_S * p_exist` where `p_S` is the survival probability. The existence probability must satisfy `p_exist > 0` as an invariant (initialized to a positive value and maintained by the predict/update cycle; floating-point underflow toward exact zero should be clamped to a small epsilon, e.g., `1e-10`).
- **Update (detection):** `p_exist_updated = (p_D * L) * p_exist_predicted / (p_D * L * p_exist_predicted + lambda_c * (1 - p_exist_predicted))` where `L = sum_{i=1}^{N} w_i * p(z | x_i)` is the particle-approximated spatial measurement likelihood density (sum of per-particle likelihood densities `p(z | x_i)` weighted by normalized prior weights `w_i`). Here `p(z | x_i)` is the multivariate Gaussian PDF `N(z; h(x_i, platform), R)` evaluated at `z` — a probability *density* with units of inverse measurement volume, matching `lambda_c`. No additional normalization should be applied and `lambda_c` is the clutter density (must be > 0; `lambda_c = 0` makes the existence update degenerate — any detection drives `p_exist` to 1 regardless of likelihood, defeating the purpose of existence estimation).
- **Update (no detection):** `p_exist_updated = (1 - p_D) * p_exist_predicted / (1 - p_D * p_exist_predicted)` (simplified from the expanded form `(1-p_D)*p_e + (1-p_e) = 1 - p_D*p_e`)

`BernoulliPF` supports `AugmentedState<N>` — each particle carries the full augmented state (target + sensor), same as the standard PF. The existence probability update is independent of the augmented sensor state and depends only on the measurement likelihood, `p_D`, and `lambda_c`.

### Particle Flow Filter (ParticleFlowFilter)

Moves particles from prior to posterior via a continuous flow equation. Unlike the bootstrap PF, the flow directly transports particles — all particles retain equal weight `1/N` throughout (no importance weights are computed, no resampling is needed), eliminating weight degeneracy by construction. For nonlinear models where `H` is linearized, the particles arrive at approximate (not exact) posterior positions; the approximation error manifests as bias in the particle cloud, not weight degeneracy. No post-flow weight correction is applied — the equal-weight assumption is maintained. Supports two flow types:
- `FlowType::ExactDaumHuang` — deterministic exact flow (Daum & Huang, 2007). Requires solving a matrix equation per flow step.
- `FlowType::GromovStochastic` — stochastic particle flow with Langevin dynamics. More robust to multimodality.

The exact Daum-Huang flow moves each particle `x` along the ODE parameterized by `lambda ∈ [0, 1]`:
```
dx/dlambda = A(lambda) * (x - x_bar) + b(lambda)
```
where `P_bar` is the prior covariance, `R` is the measurement noise, `z` is the measurement, and `x_bar` is the prior mean. The flow equations are derived for a linear-Gaussian likelihood (`z = H*x + v`). For nonlinear measurement models (e.g., `AzElRange`), `H` is the measurement Jacobian `H(x_bar)` evaluated at the prior mean — a local linearization that makes the flow an approximation. The flow parameters are:
```
M(lambda) = (lambda * H * P_bar * H^T + R)^{-1}              // shared matrix inverse
A(lambda) = -(1/2) * P_bar * H^T * M(lambda) * H
b(lambda) = (I + 2*lambda*A(lambda)) * P_bar * H^T * M(lambda) * (z - H * x_bar)
```
Note that both `A(lambda)` and `b(lambda)` depend on `lambda` through the shared matrix inverse `M(lambda)` and must be recomputed at each discretization step. These equations follow the log-homotopy derivation: `A(lambda) = -1/2 * P_lambda * H^T * R^{-1} * H` where `P_lambda = (P_bar^{-1} + lambda * H^T * R^{-1} * H)^{-1}`, simplified via the Woodbury identity (Daum & Huang 2007; Li & Coates 2017). The `GromovStochastic` flow is more robust to the linearization approximation due to its stochastic exploration. The flow is discretized into `numFlowSteps` Euler steps. The Gromov stochastic flow adds a diffusion term derived from the Fokker-Planck equation (Daum, Huang & Noushin, MFI 2016). The exact diffusion covariance at pseudo-time `lambda` is:
```
Q_flow(lambda) = P_lambda * H^T * R^{-1} * H * P_lambda
```
where `P_lambda = (P_bar^{-1} + lambda * H^T * R^{-1} * H)^{-1}` is the interpolated covariance. The Euler-Maruyama discretization for each flow step of size `delta_lambda = 1/numFlowSteps` is:
```
x_{l+1} = x_l + [A(lambda_l) * (x_l - x_bar) + b(lambda_l)] * delta_lambda + chol(Q_flow(lambda_l) * delta_lambda) * eta
```
where `eta ~ N(0, I)` is a standard normal sample and `chol()` is the Cholesky factor. The `flowEpsilon` parameter (default 0.1) is added as Tikhonov regularization `Q_flow + flowEpsilon * I` to ensure positive definiteness when Q_flow is rank-deficient (e.g., partially observed states). For nonlinear models, `H` is linearized at the prior mean, same as the deterministic flow.

Params: `flowType`, `numFlowSteps` (number of discretization steps in the flow, default 30), `numParticles`. ParticleFlowFilter is incompatible with `AugmentedState` (`static_assert`) — the exact Daum-Huang flow derives from a specific Gaussian prior/likelihood structure. Augmented sensor states introduce additional state dimensions that participate in the measurement model nonlinearly, requiring a modified flow derivation that is not standard. Disallowed rather than approximated.

### PDAF (Probabilistic Data Association Filter)

A filter wrapper for single-target tracking in clutter. Wraps any base filter type:
```cpp
PDAF<EKF<ConstantVelocity3D, AzElRange<NED>>> tracker(params);
```

PDAF provides two update signatures:
- `update(z, R, platform)` — single measurement, treated as the sole candidate with no clutter (equivalent to a standard filter update with certainty association). Preserves the base filter's API contract. Note: `update(z, R, platform)` and `updatePDA({z}, R, platform)` produce different results — the former is a certainty update; the latter accounts for missed-detection probability `beta_0 > 0` and produces a more conservative (larger) covariance.
- `updatePDA(candidates, R, platform)` — vector of candidate measurements. Computes association probabilities for each (including a missed-detection hypothesis) and performs a single combined update using the probability-weighted innovation. If `candidates` is empty, this is equivalent to a missed detection: the state is unchanged and `P_updated = P_predicted` (no covariance reduction).

```cpp
std::vector<arma::vec> candidates = {z1, z2, z3};
tracker.updatePDA(candidates, R, platform);
// or single measurement:
tracker.update(z, R, platform);
```

The PDAF combined update computes association probabilities `beta_i` for each candidate (with `beta_0` for the missed-detection hypothesis) and produces:
```
innovation_combined = sum_{i=1}^{m} beta_i * nu_i
x_updated = x_predicted + K * innovation_combined
P_updated = beta_0 * P_predicted + (1 - beta_0) * P_kf + P_spread
```
where `P_kf = (I - K*H) * P_predicted * (I - K*H)^T + K * R * K^T` is the Joseph-stabilized single-measurement covariance update (consistent with the library's standard covariance update policy), `K` is the Kalman gain, `S` is the innovation covariance, and `P_spread = K * [sum_{i=1}^{m} beta_i * nu_i * nu_i^T - innovation_combined * innovation_combined^T] * K^T` is the spread-of-means term accounting for association uncertainty.

After `updatePDA()`, `getInnovation()` returns the probability-weighted combined innovation. `getInnovationCovariance()` returns the combined innovation covariance (includes the spread of means term). `gate()` and `gatedUpdate()` operate on single measurements and are not used with `updatePDA()`.

`updatePDA()` accepts pre-gated candidates — the caller is responsible for applying an ellipsoidal validation gate to select which measurements enter the association computation. The PDAF wrapper's `gate()` method delegates to the base filter's `gate()`, so the caller can use `tracker.gate(z, R, platform)` to gate each candidate before assembling the list for `updatePDA()`. The gate volume `V_gate` is computed internally from the innovation covariance `S` and the caller-supplied gate threshold: `V_gate = c_d * gamma^{d/2} * sqrt(det(S))`, where `d` is the measurement dimension, `gamma` is the chi-squared gate threshold (`pdaGateThreshold`), and `c_d = pi^{d/2} / Gamma(d/2 + 1)` is the volume of the unit `d`-ball. `V_gate` is used to compute the gate probability `P_G` (the chi-squared CDF at the gate threshold) and is available via `getGateVolume()` for diagnostics.

Params: `detectionProbability` (`P_D`), `clutterDensity` (`lambda_c`, expected false alarms per unit measurement volume), `pdaGateThreshold` (chi-squared gate threshold for gate volume computation, e.g., 9.21 for 99% confidence with 2-DOF). The association probabilities are:
```
e_i = N(z_i; z_hat, S)                          // Gaussian likelihood density for candidate i
b_0 = lambda_c * (1 - P_D * P_G) / P_D          // missed-detection term (uniform clutter in gate)
beta_i = e_i / (sum_{j=1}^{m} e_j + b_0)        // association probability for candidate i
beta_0 = b_0 / (sum_{j=1}^{m} e_j + b_0)        // missed-detection probability
```
where `P_G` is the gate probability (incomplete chi-squared CDF at the gate threshold — the probability that the true measurement falls within the validation gate), `z_hat` is the predicted measurement, and `S` is the innovation covariance. These formulas assume a Poisson clutter model (clutter returns are spatially Poisson with density `lambda_c`). The diffuse-prior formulation (Bar-Shalom & Tse 1975, parametric form) uses a different `b_0` that includes the measurement count `m` and gate volume — the Poisson form is preferred here because `lambda_c` is a fixed physical parameter rather than a per-scan estimate.

### OOSM (Out-of-Sequence Measurement Handler)

A filter wrapper for handling measurements that arrive out of temporal order. Wraps any base filter type:
```cpp
OOSM<EKF<ConstantVelocity3D, AzElRange<NED>>> tracker(params);
```

Stores a sliding window of recent state predictions. When a late measurement arrives with timestamp `t_late < t_current`, applies it retroactively using the Accumulated State Densities (ASD) method — the measurement is incorporated into the historical state, and the correction is propagated forward to the current time.

The OOSM wrapper maintains an internal clock initialized to zero at construction. Each `predict(dt)` call advances the clock by `dt` and stores the pre-predict state, post-predict state, and cross-covariance in the history window. Each `predict()` call produces one history entry regardless of whether `update()` follows. `updateOOSM(z_late, R_late, t_late, platform_late)` uses `t_late` as an absolute timestamp matching the OOSM's internal clock. The wrapper finds the nearest history entry at or before `t_late` and performs a sub-interval predict from that entry to the exact `t_late` timestamp before applying the measurement. The correction is then propagated forward through all subsequent history entries to update the current state. This sub-interval predict uses the same motion model with `dt = t_late - t_entry`, avoiding the error of snapping to the nearest history timestamp.

```cpp
tracker.predict(dt);                                         // clock advances by dt
tracker.update(z_current, R, platform);                      // normal update at current time
tracker.updateOOSM(z_late, R_late, t_late, platform_late);   // late measurement at absolute time t_late
```

Params: `maxLag` (maximum OOSM delay in seconds; measurements older than this are discarded), `historyDepth` (number of stored prediction steps — oldest entries are evicted when exceeded). OOSM requires the prediction cross-covariance `P_{k+1,k}` for the retrodiction step. For KF/SqrtKF/IKF, this is `P_{k+1,k} = F * P_{k|k}` where `F` is the constant transition matrix. For EKF/IEKF/SqrtEKF/SchmidtKF, this is `P_{k+1,k} = F(x_{k|k}, dt_k) * P_{k|k}` where `F(x_{k|k}, dt_k)` is the transition Jacobian evaluated at the filtered state — the Jacobian is stored per history entry alongside the state. For UKF/CKF/SqrtUKF, the cross-covariance is computed from the sigma/cubature points during the predict step (no explicit Jacobian needed). For IKF, the cross-covariance is computed from the covariance-form state recovered during the predict step. The OOSM retrodiction for IKF operates entirely in covariance form (using the `(x, P)` recovered at each predict step and stored in the history window); the correction is applied in covariance form and converted back to information form `(y, Y)` after the retrodiction completes.

When the late measurement is more than one predict step in the past, the ASD retrodiction propagates the correction forward through all intermediate history entries. For KF/EKF/IEKF/SqrtEKF/SchmidtKF, the multi-step cross-covariance `P_{l,k}` between the current state at step `l` and the historical state at step `k` is computed as `P_{l,k} = F_{l-1} * F_{l-2} * ... * F_k * P_{k|k}`. For UKF/CKF/SqrtUKF, no explicit Jacobians exist; instead, an equivalent Jacobian is recovered from the stored sigma/cubature-point cross-covariance: `F_approx_k = P_{k+1,k} * P_{k|k}^{-1}` (computed via `arma::solve(P_{k|k}.t(), P_{k+1,k}.t()).t()` to avoid explicit inversion). These approximate Jacobians are then chained in the same product formula. This is algebraically exact for linear models and a first-order approximation for nonlinear models (same accuracy as the EKF Jacobian approach). If `P_{k|k}` is ill-conditioned (e.g., early in a bearings-only track), the approximate Jacobian recovery may fail — detected when `arma::solve()` returns `false` (Armadillo's failure indicator for singular/near-singular systems). In this case the OOSM discards the late measurement and logs a warning via `std::cerr`. After a retroactive correction modifies a historical state, the stored Jacobians at subsequent steps are no longer evaluated at the true linearization points. The OOSM uses the original (pre-correction) Jacobians as a first-order approximation — this is inherent to the ASD method and is accurate when the retroactive correction is small relative to the state uncertainty.

OOSM is compatible with all Kalman-family base filters (KF, EKF, IEKF, UKF, CKF, IKF, SqrtKF, SqrtEKF, SqrtUKF, SchmidtKF). OOSM with PF-family filters or IMM is disallowed (`static_assert`) — rolling back particle distributions or model probabilities is not supported by the ASD method. When OOSM wraps PDAF (`OOSM<PDAF<...>>`), the `updateOOSM()` method always applies a single-measurement update retroactively — the caller must resolve data association before calling `updateOOSM()`. There is no multi-hypothesis retroactive update variant.

When OOSM wraps SchmidtKF (`OOSM<SchmidtKF<...>>`), the retrodiction operates on the estimated-state portion only. The OOSM history stores the full partitioned covariance `(P_xx, P_xc, P_cc)` at each step. The retroactive correction updates `P_xx` and `P_xc` at each historical step and propagates both corrections forward through all subsequent history entries. `P_cc` is unchanged at all steps (consistent with the Schmidt gain-zeroing principle — considered states are never modified). The multi-step cross-covariance chain uses the estimated-state Jacobians only; the `P_xc` correction at each intermediate step is `P_xc_corrected = P_xc - K_retro * (H_x * P_xc + H_c * P_cc)` mirroring the standard Schmidt update.

## Smoothers

Post-processing classes that refine a completed forward-pass track using future information. Not filters — they operate on a stored `TrackHistory`. Smoothers are only compatible with Kalman-family filters (not particle-based filters).

### Enabling Track History

When smoothing is desired, set `params.enableSmoothing = true`. The filter stores the predicted state, predicted covariance, and transition information at each predict step. After filtering is complete, retrieve the history. Calling `getTrackHistory()` when `enableSmoothing` is `false` returns an empty `TrackHistory`.

```cpp
TrackHistory history = tracker.getTrackHistory();
```

`TrackHistory` is a time-ordered vector of `TrackPoint` structs, each containing: timestamp, filtered state `x_{k|k}`, filtered covariance `P_{k|k}`, predicted state `x_{k+1|k}`, predicted covariance `P_{k+1|k}`, and transition information. For EKF/IEKF/SchmidtKF, the transition Jacobian `F_k` is stored. For UKF/CKF/SqrtUKF, the sigma/cubature-point cross-covariance `P_{k+1,k}` is stored instead (no explicit Jacobian). For KF/SqrtKF/IKF, `F_k` is stored.

`enableSmoothing` is only valid for Kalman-family filters (`static_assert` for PF, BernoulliPF, ParticleFlowFilter). For PDAF/OOSM wrappers, the underlying base filter stores history; the PDAF combined innovation is stored (individual hypotheses are not retained). OOSM retroactive corrections update the stored history in place. Smoothing should be applied after all OOSM corrections have been processed — running the smoother while OOSM corrections are still pending may produce suboptimal results since the backward pass would not account for future corrections.

For IMM, `enableSmoothing` stores per-sub-model histories and model probabilities at each step. Smoothing is applied independently to each sub-model, then re-combined using the stored model probabilities. This follows the standard IMM smoother approach.

### Smoother-Filter Compatibility

| Smoother | Compatible filters |
|---|---|
| `KalmanSmoother` | KF, SqrtKF, IKF |
| `ExtendedKalmanSmoother` | EKF, IEKF, SqrtEKF, SchmidtKF |
| `UnscentedKalmanSmoother` | UKF, CKF, SqrtUKF |

### Kalman Smoother

Rauch-Tung-Striebel (RTS) fixed-interval smoother for linear models. Runs a backward pass:
```
G_k = P_{k|k} * F_k^T * P_{k+1|k}^{-1}
x_{k|K} = x_{k|k} + G_k * (x_{k+1|K} - x_{k+1|k})
P_{k|K} = P_{k|k} + G_k * (P_{k+1|K} - P_{k+1|k}) * G_k^T
```
where `k|K` denotes the smoothed estimate using all `K` measurements. Returns a smoothed `TrackHistory`.

### Extended Kalman Smoother

RTS smoother using Jacobian-based linearization. Uses the stored `F(x_k, dt)` Jacobian from the forward pass. Same backward equations as the Kalman Smoother but with the nonlinear transition Jacobian. For CTRV motion models, the backward innovation `x_{k+1|K} - x_{k+1|k}` uses wrapped differences for the heading component (to handle the ±pi boundary correctly), and the corrected heading in `x_{k|K}` is wrapped to `[-pi, pi]` after each backward step. For AngleSpaceState motion models, the same wrapping applies to the azimuth component of both the backward innovation and the corrected state. Elevation is bounded to `(-pi/2, pi/2)` and does not wrap — standard (unwrapped) arithmetic is used for elevation in the smoother.

### Unscented Kalman Smoother

RTS smoother using the unscented transform. Uses stored sigma-point cross-covariances from the forward pass instead of explicit Jacobians. The same angular state wrapping as the Extended Kalman Smoother applies (CTRV heading and AngleSpaceState azimuth are wrapped; elevation uses unwrapped arithmetic).

```cpp
TrackHistory history = tracker.getTrackHistory();
ExtendedKalmanSmoother smoother;
TrackHistory smoothed = smoother.smooth(history);
```

## Motion Models

### Constant Velocity (CV)

State: `[px, py, pz, vx, vy, vz]`. Assumes zero acceleration with process noise modeling acceleration uncertainty.

Process noise: The motion model constructs `Q(dt)` internally from a scalar spectral density parameter `q` (acceleration power spectral density, m²/s³). Uses the piecewise-constant white noise acceleration model:
```
Q_1d(dt) = q * [dt³/3  dt²/2]
                [dt²/2  dt   ]
```
Applied independently per axis, yielding a 6×6 block-diagonal `Q`. The user sets `q` in the params struct, not the raw `Q` matrix.

### Constant Acceleration (CA)

State: `[px, py, pz, vx, vy, vz, ax, ay, az]`. Assumes constant acceleration with process noise modeling jerk.

Process noise: Constructed internally from scalar `q` (jerk power spectral density, m²/s⁵). Uses the piecewise-constant white noise jerk model:
```
Q_1d(dt) = q * [dt⁵/20  dt⁴/8   dt³/6]
                [dt⁴/8   dt³/3   dt²/2]
                [dt³/6   dt²/2   dt   ]
```
Applied independently per axis, yielding a 9×9 block-diagonal `Q`.

### Constant Turn Rate and Velocity (CTRV)

State: `[px, py, pz, v, heading, pitch, omega]` (7-state). Speed `v` and heading/pitch angles define the velocity direction; turn rate `omega` models heading rate of change. The state transition is nonlinear — requires EKF/UKF/PF (not plain KF). Measurement models receive the motion model type as a template parameter and use a `state_traits<MotionModel>` trait to select the velocity extraction path. For CTRV, the conversion from `(v, heading, pitch)` to `(vx, vy, vz)` and its Jacobian are provided by `constant_turn_rate.hpp` as static methods, called by the measurement model internally.

Conventions: heading and pitch follow the coordinate frame's convention. In NED (right-handed, z-down), the positive rotation about the z-axis is from x (North) toward y (East) — which appears clockwise when viewed from above. This is simultaneously the standard mathematical positive rotation and the navigation bearing convention, so `vx = v*cos(heading)*cos(pitch)`, `vy = v*sin(heading)*cos(pitch)` is consistent without sign negation. In NED, pitch is positive upward from the horizontal plane (standard aviation convention, even though z points down), giving `vz = -v*sin(pitch)`. In ENU, heading is counterclockwise from East (x-axis) — this is the standard mathematical convention, differing from the navigation convention of clockwise from North — and pitch is positive upward, giving `vx = v*cos(heading)*cos(pitch)`, `vy = v*sin(heading)*cos(pitch)`, `vz = v*sin(pitch)`. In ECEF, heading and pitch are defined relative to the local NED tangent plane at the target's current position; the tangent frame is frozen at the start of each predict step (evaluated at the current position estimate) and held constant for the duration of that step. The Jacobian `F(x, dt)` and the Van Loan Q discretization use this frozen tangent frame. The ECEF position is propagated by converting the NED-frame velocity to ECEF via the tangent-frame rotation matrix, then integrating. Heading and pitch at `t+dt` remain in the frozen tangent frame — no frame correction is applied for the tangent frame rotation between the old and new positions. This is accurate for typical predict intervals where the target does not travel far enough to significantly rotate the tangent frame (error is proportional to `v * dt / R_earth`). Heading is wrapped to `[-pi, pi]` after each predict step. Pitch is clamped to `(-pi/2, pi/2)` — near-vertical targets cause a singularity in the velocity decomposition and are out of scope for CTRV; use CA with Cartesian state instead. When speed `v` approaches zero, the heading becomes unobservable and the transition function has a removable singularity in the position propagation (the `sin(omega*dt)/omega` terms). The implementation uses a Taylor expansion of the transition function when `|omega| < epsilon` (switching to the straight-line `omega = 0` limit) and maintains heading uncertainty growth through process noise when `v < epsilon`.

**3D CTRV dynamics:** The turn rate `omega` acts on heading only — heading evolves as `heading(t+dt) = heading(t) + omega*dt`. Pitch is modeled as constant (zero pitch rate) with process noise driving pitch uncertainty. Speed `v` is also modeled as constant with process noise. This extends the 2D CTRV model of Best & Norton (1997) to 3D by adding a pitch state with constant dynamics. The full 3D derivation is documented in the `constant_turn_rate.hpp` header.

Process noise: Constructed internally from scalar parameters `q_v` (speed spectral density), `q_ang` (heading and pitch angular spectral density, applied equally to both), and `q_omega` (turn rate spectral density). The continuous-time noise enters through the 7×4 input matrix `G` mapping 4 noise sources into the 7-state vector:
```
        q_v  q_h  q_p  q_w
G = [ 0    0    0    0  ]   px
    [ 0    0    0    0  ]   py
    [ 0    0    0    0  ]   pz
    [ 1    0    0    0  ]   v
    [ 0    1    0    0  ]   heading
    [ 0    0    1    0  ]   pitch
    [ 0    0    0    1  ]   omega

Q_c = diag([q_v, q_ang, q_ang, q_omega])   (4×4)
```
The discrete `Q(dt)` is computed via the Van Loan matrix exponential method using Armadillo's `expmat()` (Pade approximation with scaling-and-squaring), same approach as Singer. The continuous-time system matrix `A_c` used in the Van Loan method is evaluated at the current state estimate (frozen-coefficient approximation — `A_c` depends on `v`, `heading`, `pitch`, and `omega`, all treated as constant over `[0, dt]`). This is the standard EKF approach (Li & Jilkov 2003; Svensson 2019) and is consistent with the same frozen-coefficient assumption used for the discrete Jacobian `F(x, dt)`. The approximation error in `Q` is O((ω·dt)²), negligible for typical tracking rates (|ω·dt| < 0.2 rad). The Van Loan integration produces a 7×7 matrix and avoids the cruder first-order approximation `G * Q_c * G^T * dt`. If heading and pitch need independent tuning, `q_ang` can be split into `q_heading` and `q_pitch`.

### Singer Acceleration Model

Models target acceleration as an exponentially correlated random process. Parameterized by correlation time `tau` and maximum acceleration `a_max`. The per-axis discrete transition matrix (with `alpha = 1/tau`) is:
```
F_1d(dt) = [1   dt   (alpha*dt - 1 + exp(-alpha*dt)) / alpha^2]
           [0   1    (1 - exp(-alpha*dt)) / alpha              ]
           [0   0    exp(-alpha*dt)                             ]
```
Applied independently per axis, yielding a 9×9 block-diagonal `F = blkdiag(F_1d, F_1d, F_1d)`.

Process noise: Constructed internally from `tau` and `a_max`. The continuous-time process noise spectral density is `q_s = 2 * sigma_a² / tau` where `sigma_a = a_max / 3` (Gaussian 3-sigma assumption: `P(|a| > a_max) ≈ 0.0027`). This is a design choice, not configurable — if a different `sigma_a` is desired, adjust `a_max` accordingly (e.g., to match Singer's original uniform assumption `sigma_a = a_max / sqrt(3)`, set `a_max_param = a_max_desired * 3 / sqrt(3)`). The Gaussian 3-sigma assumption gives `sigma_a² = a_max²/9`, while Singer's original uniform distribution gives `sigma_a² = a_max²/3` — a 3x difference in noise power. Lower noise power means the filter trusts its motion model more (tighter predicted covariances, slower maneuver response). Higher noise power produces wider uncertainty bounds and faster adaptation to maneuvers. The discrete `Q(dt)` is derived via the Van Loan matrix exponential method (using Armadillo's `expmat()` with Pade approximation and scaling-and-squaring), yielding a 9×9 matrix that couples position, velocity, and acceleration per axis. The Van Loan method is numerically robust for typical tracking `dt` values (sub-second to a few seconds). For very large `dt` (tens of seconds with fast dynamics), the matrix exponential entries can become large; Armadillo's scaling-and-squaring handles this but precision may degrade.

`SingerAcceleration3D<AngleSpaceState>` uses the same 9-state angle-space vector as `ConstantAcceleration3D<AngleSpaceState>`: `[az, el, r, az_dot, el_dot, r_dot, az_ddot, el_ddot, r_ddot]`. The Singer exponentially correlated dynamics are applied in Cartesian space, then converted to angle space via the Jacobian transformation described in the AngleSpaceState section — the same predict-step pattern as all angle-space variants.

### Ornstein-Uhlenbeck (OU)

State: `[px, py, pz, vx, vy, vz]` (6-state, same as CV). Models target velocity as exponentially decaying toward zero — a mean-reverting process. Useful for targets that tend toward stationarity: drifting ships, loitering aircraft, vehicles approaching a stop.

The continuous-time dynamics are:
```
dx/dt = v
dv/dt = -(1/tau_ou) * v + w(t)
```
where `tau_ou` is the velocity correlation time (larger = slower decay) and `w(t)` is white noise. The discrete transition matrix is:
```
F_1d(dt) = [1  tau_ou*(1 - exp(-dt/tau_ou))]
           [0  exp(-dt/tau_ou)              ]
```
Applied independently per axis, yielding a 6×6 block-diagonal `F = blkdiag(F_1d, F_1d, F_1d)`. Process noise `Q(dt)` is derived via the Van Loan matrix exponential method from the scalar spectral density `q_ou`, yielding a 6×6 block-diagonal `Q = blkdiag(Q_1d, Q_1d, Q_1d)`.

Params: `tau_ou` (velocity correlation time, seconds), `q_ou` (spectral density of the driving white noise process `w(t)`, m²/s³ — same units as CV's `q` but parameterizes velocity-decay noise rather than acceleration noise; the two are not interchangeable; steady-state velocity variance is `sigma_v² = q_ou * tau_ou / 2`). As `tau_ou → ∞`, OU approaches CV. As `tau_ou → 0`, velocity decays instantly (nearly stationary target). `OrnsteinUhlenbeck3D` (Cartesian) is compatible with `KalmanFilter` (linear `F`) and `IMM`. `OrnsteinUhlenbeck3D<AngleSpaceState>` requires EKF/UKF/CKF/PF (the angle-space predict is nonlinear, same as all AngleSpaceState variants).

### IMM (Interacting Multiple Model)

A meta-motion-model `IMM<Models...>` that runs multiple sub-models in parallel and mixes their outputs. Templated variadically on sub-model types. Maintains per-model weights updated via measurement likelihoods. All sub-models share the same filter type (e.g., all use EKF or all use UKF) — the filter is the outer template, not per-model. Mixed filter types per sub-model are not supported.

```cpp
using MyIMM = IMM<ConstantVelocity3D, ConstantAcceleration3D, ConstantTurnRate3D>;
EKF<MyIMM, AzElRange<NED>> tracker(params);
```

IMM-specific parameters:
- Transition probability matrix (Markov chain between models)
- Initial model probabilities

The IMM cycle follows the Blom & Bar-Shalom algorithm:
1. **Interaction/mixing**: Compute mixing probabilities `mu_{i|j} = p_{ij} * mu_i / c_j` (where `p_{ij}` is the transition probability from model `i` to `j`, `mu_i` is model `i`'s current weight, and `c_j = sum_i p_{ij} * mu_i` is the normalization constant). Produce mixed initial state and covariance for each sub-model `j`:
   ```
   x_0j = sum_i mu_{i|j} * x_i
   P_0j = sum_i mu_{i|j} * [P_i + (x_i - x_0j) * (x_i - x_0j)^T]
   ```
   The `(x_i - x_0j)(x_i - x_0j)^T` spread-of-means term is essential — omitting it causes overconfident covariance during model transitions.
2. **Filtering**: Each sub-model runs its own predict and update on the common (projected) state vector, producing per-model state estimates, covariances, innovations, and innovation covariances. The measurement model always operates on the common state vector, not the sub-model's native state — this means `H` is always sized for the common dimension, and unmapped states (with `immDefaultVariance` covariance) contribute to the innovation covariance.
3. **Model probability update**: Compute per-model likelihoods from their respective innovations and innovation covariances `S_j`. Update model probabilities via Bayes' rule.
4. **Combination**: Produce a combined state estimate and covariance as the probability-weighted mixture of sub-model outputs: `x_combined = sum_j mu_j * x_j`, `P_combined = sum_j mu_j * [P_j + (x_j - x_combined)(x_j - x_combined)^T]` (same spread-of-means structure as the mixing step).

The IMM internally manages the sub-model iteration. The filter CRTP base detects IMM via a `is_imm<MotionModel>` type trait and branches in `predict()` and `update()`:

```
predict(dt):
  if is_imm:  motionModel.interact()
  for each sub-model j:  sub[j].predict(dt)

update(z, R, platform):
  for each sub-model j:  sub[j].update(z, R, platform)
  motionModel.updateWeights({sub[j].innovation, sub[j].S} for all j)
  motionModel.combine()
```

`combine()` runs only after `update()`, producing the final mixed state and covariance. If `getState()` is called between `predict()` and `update()`, it returns the probability-weighted mean of the predicted sub-model states (without a full combine step). Each sub-model maintains its own `(x_j, P_j)` pair inside the IMM object.

**State dimension mismatch:** Sub-models may have different state vector sizes (e.g., CV is 6-state, CTRV is 7-state, CA is 9-state). The IMM operates in a common Cartesian state space sized to the maximum Cartesian dimension across all sub-models (e.g., 6 for CV+CTRV, 9 for CV+CA, 9 for CV+CA+CTRV). Non-Cartesian extra states like CTRV's `omega` are handled separately via `ExtraState`, not included in the common dimension. For sub-models with Cartesian states (CV, CA, Singer), linear projection matrices `M_j` extract the native state and `M_j^T` injects it back, zero-filling unmodeled states. Unmapped states (e.g., acceleration in a CV sub-model) are projected with a configurable default variance `immDefaultVariance` (params, default: `1e6`) on the diagonal for unmapped covariance entries. This ensures the mixed covariance remains positive definite and avoids underestimating uncertainty for states that a sub-model does not track. The spread-of-means term from the mixing step provides additional covariance when sub-model means differ.

For CTRV, the mapping between its polar-velocity state `[px, py, pz, v, heading, pitch, omega]` and the common Cartesian space is nonlinear (`v, heading, pitch` <-> `vx, vy, vz`). The IMM uses nonlinear conversion functions at the interaction/injection boundaries: `cartesianToCtrv(x_common)` and `ctrvToCartesian(x_ctrv)`. During covariance mixing, first-order Jacobians of these conversions are used to transform covariances between representations. The CTRV `omega` (turn rate) has no counterpart in the common Cartesian state. When projecting CTRV to the common space, `omega` and its associated covariance row/column are stored in a per-sub-model `ExtraState` struct alongside the sub-model's native state. When projecting back from the mixed common state to the CTRV sub-model, `omega` is restored from the sub-model's stored `ExtraState`. The heading produced by `cartesianToCtrv()` is wrapped to `[-pi, pi]` after conversion. If multiple CTRV sub-models exist, each maintains its own `omega` independently. When mixing from a non-CTRV model into a CTRV model during the interaction step, the non-CTRV model contributes `omega = 0` with variance `immDefaultVariance` and zero cross-covariance with the Cartesian states. The `omega` covariance participates in the IMM mixing step: during interaction, cross-covariance between `omega` and the common Cartesian states is mixed using the same probability-weighted combination as the rest of the covariance.

When `AugmentedState` is active, the sensor state dimensions are appended to the common state vector and shared across all sub-models. The projection matrices `M_j` operate only on the target portion of the state; the sensor portion passes through unchanged during interaction and combination.

For diagnostics, `getModelProbabilities()` returns the current model probability vector (weights summing to 1). This enables runtime monitoring of which sub-model the IMM favors, which is useful for maneuver detection and filter tuning.

## Measurement Models

Templated on coordinate frame. Each provides:
- `h(x, platform)` — nonlinear observation function mapping state to measurement space
- `H(x, platform)` — analytic Jacobian `∂h/∂x` for EKF
- `Jp(x, platform)` — platform Jacobian `∂h/∂platform` (used by `MeasNoiseProp` to compute `R_effective = R + Jp * P_platform * Jp^T`; for `TruthPlatform` and `AugmentedState` this is not called)
- Measurement dimension `kMeasDim`

### Supported Combinations

All non-empty subsets of {Azimuth, Elevation, Range, RangeRate}:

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

Plus one additional linear measurement model (not a subset of {Az, El, R, Rr}):

| Header | Observables | Dim |
|---|---|---|
| `cartesian_position.hpp` | x, y, z | 3 |

A `CartesianPositionVelocity` model (extracting `[px, py, pz, vx, vy, vz]`) is not provided. Users with joint position-velocity observations (e.g., GPS+Doppler) should use two separate `update()` calls or implement a custom measurement model.

`CartesianPosition` is the only linear measurement model. It extracts the target's Cartesian position via `h(x) = Hx` where `H = [I_3, 0]` (with zeros for velocity, acceleration, and any augmented states). For `AugmentedState<N>`, `H` remains `[I_3, 0_{3×(n-3)}]` — the measurement is an absolute position in the tracking frame, not relative to the sensor. The augmented sensor states receive no direct observability from `CartesianPosition` measurements. The caller is responsible for converting measurements to the tracking frame before calling `update()`. The coordinate frame template parameter (e.g., `CartesianPosition<NED>`) is accepted for API consistency with other measurement models but has no effect — no frame conversion is performed. It is the only measurement model valid with `KalmanFilter` and is useful as a baseline for testing and for scenarios where Cartesian position observations are available (e.g., GPS-aided tracking).

Each measurement model handles the coordinate frame conversion internally. Users pass raw sensor measurements (radians for angles, meters for range, m/s for range rate). The measurement vector `z` must follow the same observable ordering as the header name: e.g., for `AzElRange`, `z = [azimuth, elevation, range]^T`; for `AzElRangeRr`, `z = [azimuth, elevation, range, range_rate]^T`.

### Variable Measurement Model

`VariableMeasurement<Frame, Observables...>` defines a measurement model whose active observables can change at each `update()` call. The template parameters define the *superset* of possible observables at compile time; a runtime `ObservableMask` bitfield selects the active subset per update.

```cpp
// Define a tracker that can accept any combination of Az, El, R, Rr
EKF<ConstantVelocity3D, VariableMeasurement<NED, Az, El, R, Rr>> tracker(params);

// Update with angle-only (sensor lost range lock)
tracker.update(z_azel, R_azel, platform, Az | El);

// Update with angle + range
tracker.update(z_azelr, R_azelr, platform, Az | El | R);

// Update with angle + range rate (no range this scan)
tracker.update(z_azelrr, R_azelrr, platform, Az | El | Rr);
```

The `ObservableMask` is a bitfield enum:
```cpp
enum ObservableMask : uint8_t {
    Az = 1 << 0,
    El = 1 << 1,
    R  = 1 << 2,
    Rr = 1 << 3
};
```

The `z` vector and `R` matrix dimensions must match the number of set bits in the mask (`__builtin_popcount(mask)`). The ordering of elements in `z` follows the canonical order Az, El, R, Rr — only the active observables are present, in that relative order. For example, `Az | R` means `z = [azimuth, range]^T` (2D); `El | Rr` means `z = [elevation, range_rate]^T` (2D).

Internally, `VariableMeasurement` constructs `h(x, platform, mask)` and `H(x, platform, mask)` at each update by selecting the rows corresponding to the active observables from the full superset's `h(x)` and `H(x)`. The implementation reuses the same `h(x)` and Jacobian code as the fixed measurement models — `VariableMeasurement<NED, Az, El, R>` with mask `Az | El | R` produces identical results to `AzElRange<NED>`.

**Compatibility:**
- Compatible with all nonlinear filters: EKF, IEKF, UKF, CKF, SqrtEKF, SqrtUKF, SchmidtKF, PF, BernoulliPF, ParticleFlowFilter, PDAF, OOSM
- Incompatible with `KalmanFilter`, `SqrtKalmanFilter`, `InformationKalmanFilter` (`static_assert`) — angular observables are nonlinear
- Compatible with `AngleSpaceState` — the dispatch logic applies per-observable (active Az/El/R components use direct extraction; active Rr uses `r_dot` extraction). `CartesianPosition` cannot be included in the observable superset (`static_assert`)
- Compatible with `AugmentedState` and `ConsideredState`
- For `PDAF<...>`, all candidates within a single `updatePDA()` call must use the same mask
- For `OOSM<...>`, late measurements may use a different mask than current measurements
- For `IMM<...>`, the mask applies uniformly to all sub-models within a single `update()` call

**Innovation statistics:** `getInnovation()` and `getInnovationCovariance()` return the dimension from the most recent `update()` call, which may vary between updates. `getInnovationDistance()` is always a scalar regardless of measurement dimension.

**`kMeasDim`:** For `VariableMeasurement`, the compile-time `kMeasDim` equals the superset size (number of template observable parameters). The runtime measurement dimension varies per update and is checked via runtime assertion, not `static_assert`.

### Angle Wrapping

All measurement models containing angular observables (azimuth, elevation) wrap the innovation vector to `[-pi, pi]` for each angular component. This prevents catastrophic filter divergence near the ±pi boundary.

Filter-specific handling:
- **EKF / IEKF / SchmidtKF / SqrtEKF**: Innovation wrapping applied after computing `z - h(x)`. IEKF re-wraps at each iteration.
- **UKF / CKF / SqrtUKF**: Sigma/cubature-point-based mean computation uses circular averaging for angular components. The residuals between points and the predicted measurement are also wrapped before computing `S` and `P_xz`.
- **IKF / SqrtKF**: Only used with `CartesianPosition` (no angular observables), so wrapping does not apply.
- **PF / BernoulliPF**: Particle likelihood evaluation uses wrapped distance for angular components.
- **ParticleFlowFilter**: Flow steps use wrapped angular differences when computing the measurement residual that drives the flow.

The CTRV motion model also wraps the heading state after each predict step.

The library provides `AngleWrap<T>` — a lightweight value-wrapper type (similar to `std::chrono::duration`) with overloaded subtraction that wraps the result to `[-pi, pi]`. Supports comparison operators (`<`, `==`, etc.) operating on the wrapped value in `[-pi, pi]` (not circular ordering — e.g., `AngleWrap(3.14) > AngleWrap(-3.14)` even though the angles are nearly identical on the circle; this gives a total order suitable for containers; to test angular proximity, use `abs(AngleWrap(a) - AngleWrap(b)) < tol`), and implicit conversion to/from `T`. Compatible with `arma::vec` elements via explicit wrapping: `AngleWrap<double>(vec(i)) - AngleWrap<double>(vec(j))`. Used internally by measurement models for innovation computation. `AngleWrap<T>` is only used transiently for computing angular differences (subtraction); state vectors store raw `double` values. Addition is not overloaded — the smoother backward correction and filter update add raw doubles and then wrap angular components explicitly where needed. Available to users via `#include <stt/utils/angle_wrap.hpp>` for convenience when computing angular differences outside the filter.

### AngleSpaceState Measurement Dispatch

When the motion model uses `AngleSpaceState`, the state vector is `[az, el, r, ...]` in sensor-relative coordinates. Measurement models detect this via `state_traits<MotionModel>` and switch to direct-extraction paths:

- **Subsets of {Az, El, R}:** `h(x)` is a linear extraction from the state vector. `H(x)` is a constant selection matrix. The measurement update is effectively linear for these observables, though the predict step remains nonlinear.
- **Range rate (Rr):** `h(x)` extracts `r_dot` directly from the state (index 5 for both 6-state and 9-state). This is the time derivative of range in the platform-relative frame, which equals the measured range rate when the state already accounts for platform motion (as guaranteed by the AngleSpaceState predict step). `H(x)` is a constant row vector with a 1 at the `r_dot` index.
- **`CartesianPosition`:** Invalid with `AngleSpaceState` (`static_assert`). The state is not in Cartesian coordinates; extracting `[px, py, pz]` from `[az, el, r]` is meaningless without conversion, and the purpose of `CartesianPosition` is direct linear extraction.

The state index mapping for AngleSpaceState is: `az=0, el=1, r=2, az_dot=3, el_dot=4, r_dot=5` (plus `az_ddot=6, el_ddot=7, r_ddot=8` for 9-state). Each measurement model extracts its observables by index:

| Observable | State index | h(x) |
|---|---|---|
| Az | 0 | `x[0]` |
| El | 1 | `x[1]` |
| R | 2 | `x[2]` |
| Rr | 5 | `x[5]` |

Multi-observable models concatenate rows. For example, `AzElRange` produces `h(x) = [x[0], x[1], x[2]]^T` with a 3×n selection matrix `H`. `AzElRangeRr` produces `h(x) = [x[0], x[1], x[2], x[5]]^T` with a 4×n selection matrix. All `H` matrices are constant (state-independent), making every valid measurement model + AngleSpaceState combination fully linear in the measurement update. The `platform` argument to `h(x, platform)` is unused — the platform reference is already embedded in the angle-space state from the predict step.

All valid measurement model + AngleSpaceState combinations are near-linear (constant `H`), which is the primary motivation for angle-space tracking. Angle wrapping in the innovation still applies to the azimuth and elevation components.

`AngleSpaceState` is compatible with `AugmentedState<3>` (sensor position uncertainty). When `AugmentedState<3>` is active, the augmented sensor columns of `H` are zero — the angle-space measurement extraction does not depend on the raw sensor position (sensor position is already encoded in the angle-space state during the predict step). This means the augmented sensor states receive no direct observability from measurements and are only coupled through the predict step. **Warning:** `AngleSpaceState + AugmentedState<3>` is not recommended. The sensor sub-state has zero measurement observability, so its covariance grows without bound through the predict-step cross-coupling, potentially destabilizing the filter. Use `MeasNoiseProp` instead for angle-space tracking with sensor position uncertainty. `AngleSpaceState` + `AugmentedState<6>` is disallowed (`static_assert`). The key issue is range-rate: the range-rate measurement depends on sensor velocity, so the measurement Jacobian `H` would have nonzero entries in the augmented sensor velocity columns. These entries couple Cartesian sensor velocity with angle-space target velocity, requiring a mixed-coordinate Jacobian that is complex to derive correctly and defeats the near-linearity benefit of angle-space tracking. `AugmentedState<3>` avoids this because position-only augmented states have zero `H` columns (sensor position is absorbed during the predict step).

**Range-rate and sensor motion:** The AngleSpaceState predict step converts to Cartesian using the platform position at time `t`, propagates the target state, then converts back to angle-space using the platform position at time `t+dt` (extrapolated from platform velocity). This means `r_dot` in the state reflects the *relative* range rate (target motion minus sensor motion projected onto the line of sight), not just the target's inertial radial velocity. The predicted `r_dot` therefore equals the measured range rate for both stationary and moving sensors, provided the platform velocity is known.

### Range Rate

The range-rate measurement function is:
```
h_rr(x, platform) = (v_target - v_platform) . (x_target - x_platform) / ||x_target - x_platform||
```
This requires platform velocity. `TruthPlatform` and `CovariancePlatform` carry both position and velocity. If platform velocity is not provided, it defaults to zero (stationary sensor).

`CovariancePlatform` accepts either a 3×3 position-only covariance or a 6×6 joint position-velocity covariance. Overloaded constructors distinguish the two forms. When a 3×3 covariance is provided and a range-rate measurement model is used, sensor velocity is treated as exact (zero velocity uncertainty). When a 6×6 covariance is provided, the velocity uncertainty is propagated into the range-rate measurement noise (for `MeasNoiseProp`) or into the augmented state covariance (for `AugmentedState`). For `AugmentedState<3>`, a 3×3 covariance is required (velocity uncertainty is not modeled); for `AugmentedState<6>`, a 6×6 covariance is required. Mismatched covariance dimensions are detected at runtime (`arma::mat` dimensions are not known at compile time) and throw `std::invalid_argument`.

## Coordinate Frames

### Frame Types

Tag types used as template parameters:

- **ECEF** — Earth-Centered Earth-Fixed Cartesian
- **NED** — North-East-Down (local tangent plane, defined relative to a reference point)
- **ENU** — East-North-Up (local tangent plane, defined relative to a reference point)
- **FSD\<ParentFrame\>** — Forward-Starboard-Down (body-fixed, platform-relative), e.g., `FSD<NED>` or `FSD<ECEF>`
- **Sensor\<ParentFrame\>** — Sensor-body frame (related to FSD by fixed mounting angles), e.g., `Sensor<NED>` or `Sensor<ECEF>`

**FSD and Sensor frames:** The state vector is maintained in the parent navigation frame specified by the template parameter (e.g., `AzElRange<FSD<NED>>` tracks in NED). FSD and Sensor are used only for the measurement conversion — the measurement model converts the state from the parent navigation frame to the body/sensor frame at each `update()` using the platform's current attitude (heading, pitch, roll) and mounting angles, which are carried by the platform object. This avoids the problem of a rotating state frame invalidating constant-velocity assumptions. The `predict()` step operates entirely in the parent navigation frame and does not require platform attitude.

For NED and ENU frames, the local tangent plane reference point is set via the params struct (`params.refLat`, `params.refLon`, `params.refAlt` in radians/meters) and held fixed for the lifetime of the tracker. Frame tag types remain empty structs — the reference point lives in the params, not the tag. The caller chooses the reference point (typically the initial sensor position or a fixed site location). For moving-platform scenarios where the platform travels far from the reference point, ECEF is preferred — the measurement models handle the ECEF-to-local conversion per update step using the platform's current position. For ECEF and FSD/Sensor frames, the reference point parameters are ignored.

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
- `fsdToSensor(pos, azBias, elBias, rollBias)` + Jacobian
- `sensorToFsd(pos, azBias, elBias, rollBias)` + Jacobian

All Jacobians are derived from the referenced papers and verified via numerical differentiation in tests. The `ecefToLla` conversion uses the Bowring iterative method (converges in one iteration for terrestrial altitudes). All conversions use the WGS-84 ellipsoid parameters.

## Numerical Robustness

- **Covariance update**: For KF and EKF, the Joseph stabilized form `P = (I - KH)P(I - KH)' + KRK'` is used instead of the standard form `P = (I - KH)P`, guaranteeing symmetry and positive semi-definiteness. For UKF and CKF, the update uses `P = P_predicted - K * S * K^T` where `S` is the innovation covariance and `K = P_xz * S^{-1}`, both computed from sigma/cubature points. The Joseph form is not applicable here because no explicit `H` matrix exists. This is the standard formulation from the UKF/CKF literature. The symmetry enforcement step applied afterward handles any remaining asymmetry. If a non-PD covariance is detected (Cholesky decomposition failure at the next predict step), the library throws `std::runtime_error`. For applications requiring guaranteed positive definiteness, use the square-root variant `SqrtUKF` which maintains the Cholesky factor directly. A square-root CKF is not provided as a separate type — the CKF's equal-weight structure makes it less prone to PD loss than the UKF, and the SqrtUKF can be used with cubature-style parameters (`alpha=1, beta=0, kappa=0`) as an alternative.
- **Symmetry enforcement**: After every predict and update step, the covariance is forced symmetric via `P = (P + P') / 2`.
- **Singular matrix handling**: Matrix inversions (`S^{-1}` in Kalman gain, `P^{-1}` in IKF) use `arma::solve()` (triangular where possible) rather than explicit inversion. If `S` is singular or near-singular, `arma::solve()` will fail and the library throws `std::runtime_error`. The caller is expected to tune process/measurement noise to avoid degeneracy. No silent regularization is applied — the library does not mask ill-conditioned problems.
- **Innovation statistics**: The filter exposes `getInnovation()` and `getInnovationCovariance()` after each `update()` call, enabling caller-side consistency checks (NEES monitoring, etc.). The Mahalanobis innovation distance is available via `getInnovationDistance()` (computed as `d² = innovation^T * S^{-1} * innovation`). Before the first `update()`, these return zero-valued vectors/matrices of the appropriate dimension. For particle filters, the innovation is computed using the weighted particle mean as the predicted measurement — this provides a single-point approximation suitable for diagnostics even though the underlying distribution may be multimodal.

## Operational Features

### Innovation Gating

All filters provide measurement validation via the Mahalanobis innovation distance:

```cpp
double d2 = tracker.gate(z, R, platform);   // returns Mahalanobis distance d²
bool accepted = tracker.gatedUpdate(z, R, platform, threshold);  // update only if d² < threshold
```

`gate()` computes the predicted measurement, innovation, and innovation covariance `S`, then returns `d² = innovation^T * S^{-1} * innovation`. `gatedUpdate()` performs `update()` only if `d²` is below the threshold and returns whether the update was applied. The chi-squared threshold for a given confidence level and measurement dimension (e.g., 9.21 for 99% confidence with 2-DOF) is the caller's responsibility.

### Covariance Intersection

Free function for fusing two Gaussian estimates without knowledge of their cross-correlation. Both `P1` and `P2` must be positive definite (the algorithm inverts both):

```cpp
CIResult result = covarianceIntersection(x1, P1, x2, P2);
// result.x — fused state, result.P — fused covariance, result.omega — optimal weight
```

Finds the optimal weight `omega ∈ [0, 1]` that minimizes the trace of the fused covariance:
```
P_fused^{-1} = omega * P1^{-1} + (1 - omega) * P2^{-1}
x_fused = P_fused * (omega * P1^{-1} * x1 + (1 - omega) * P2^{-1} * x2)
```

The optimal `omega` is found via Brent's method on the scalar function `trace(P_fused(omega))` over `[0, 1]`. For positive definite inputs, `trace(P_fused(omega))` is convex over `[0, 1]` (Reinhardt, Noack & Hanebeck, Fusion 2012), guaranteeing a unique minimum. The minimum is found via Brent's minimization method (bounded scalar minimization, distinct from Brent's root-finding method) applied directly to the trace function — no gradient required.

Useful for multi-sensor fusion when sensors share common process noise (making their estimates correlated with unknown cross-correlation). Provides a consistent (never overconfident) fused estimate.

### Configuration Description

All filters provide a `describeConfig()` method that returns a string describing the full template instantiation and runtime parameter values:

```cpp
std::string desc = tracker.describeConfig();
// "EKF<ConstantVelocity3D, AzElRange<NED>, AugmentedState<3>> q=1.0 refLat=0.52 ..."
```

Format: `FilterType<MotionModel, MeasurementModel, PlatformPolicy>` followed by space-separated `key=value` pairs for all runtime parameters. Numeric values use default `std::ostringstream` formatting. For `IMM`, sub-model params are nested as `imm.0.q=1.0 imm.1.q=2.0 imm.tpm=[0.98,0.02;0.02,0.98]`. For wrapper types, the nesting is preserved verbatim in the type portion (e.g., `OOSM<PDAF<EKF<ConstantVelocity3D, AzElRange<NED>>>> maxLag=5.0 ...`); wrapper-specific params are prefixed (e.g., `oosm.maxLag=5.0 pdaf.pD=0.9`). The format is human-readable and intended for logging — it is not guaranteed stable across library versions and should not be parsed programmatically.

Useful for logging, reproducibility, and debugging.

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
- **Maneuver recovery time** — time from maneuver start until error drops below 2-sigma
- **Steady-state ANEES** — filter consistency when not maneuvering
- **Maneuver ANEES** — filter consistency during maneuver (overconfidence detection)
- **PCRLB** — Posterior Cramer-Rao Lower Bound as theoretical error floor reference. Computed via the recursive covariance-form PCRLB from Tichavsky et al. (1998), implemented entirely in covariance form to avoid inverting near-singular information matrices:
  ```
  D_0 = P_0                                                                          // initialize
  D_{k+1|k} = Q_k + F_k * D_k * F_k^T                                              // predict
  D_{k+1} = D_{k+1|k} - D_{k+1|k} * H^T * (H * D_{k+1|k} * H^T + R)^{-1} * H * D_{k+1|k}  // update (matrix inversion lemma)
  ```
  where `D_k` is the PCRLB covariance at step `k`, `F_k = F(x_true_k, dt)`, `H_{k+1} = H(x_true_{k+1}, platform)`, `Q_k = Q(dt)`, and `R` is the measurement noise covariance. Both `F` and `H` are evaluated at the true state (not the filter estimate). The predict step is always well-conditioned (`Q_k` ensures positive definiteness). The update step inverts `(H * D_{k+1|k} * H^T + R)` which is always well-conditioned (`R > 0`). No information matrix inversion is ever required, making this robust for poorly observable scenarios (e.g., bearings-only tracking). The PCRLB on estimation error covariance is `D_k`. Serves as a lower bound reference line on RMSE plots. For IMM benchmarks, the PCRLB is computed using the true motion model's `F` and `Q` at each step (e.g., if the truth trajectory switches between constant velocity and maneuvering, the PCRLB uses the corresponding model parameters at each time step). Note: this PCRLB assumes perfect data association (detection probability 1, no clutter). For PDAF or BernoulliPF benchmarks, the bound is optimistic — the actual achievable error floor is higher due to association uncertainty.

**Noise robustness:**
- RMSE and NEES curves swept across measurement noise sigma and process noise sigma

### Built-in Scenarios

Selected via `cfg.scenario`:

- `Scenario::ConstantVelocity` — straight-line trajectory, configurable initial position/velocity
- `Scenario::Maneuvering` — sinusoidal acceleration, configurable amplitude/period/axis
- `Scenario::CoordinatedTurn` — constant turn rate, configurable radius/omega
- `Scenario::MovingPlatformTruth` — platform at constant velocity with known position
- `Scenario::MovingPlatformUncertain` — platform at constant velocity with configurable position covariance

Each scenario defines a `generateTruth(cfg)` function returning a time-series of true target states and platform states in the coordinate frame specified by the tracker under test (e.g., NED, ECEF). Initial conditions and maneuver parameters are set in the `MonteCarloConfig` struct.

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
│       │   ├── iterated_ekf.hpp
│       │   ├── unscented_kalman_filter.hpp
│       │   ├── cubature_kalman_filter.hpp
│       │   ├── information_kalman_filter.hpp
│       │   ├── schmidt_kalman_filter.hpp
│       │   ├── sqrt_kalman_filter.hpp
│       │   ├── sqrt_ekf.hpp
│       │   ├── sqrt_ukf.hpp
│       │   ├── particle_filter.hpp
│       │   ├── bernoulli_particle_filter.hpp
│       │   ├── particle_flow_filter.hpp
│       │   ├── pdaf.hpp
│       │   └── oosm.hpp
│       ├── smoothers/
│       │   ├── kalman_smoother.hpp
│       │   ├── extended_kalman_smoother.hpp
│       │   ├── unscented_kalman_smoother.hpp
│       │   └── track_history.hpp
│       ├── models/
│       │   ├── motion/
│       │   │   ├── constant_velocity.hpp
│       │   │   ├── constant_acceleration.hpp
│       │   │   ├── constant_turn_rate.hpp
│       │   │   ├── singer_acceleration.hpp
│       │   │   ├── ornstein_uhlenbeck.hpp
│       │   │   ├── imm.hpp
│       │   │   ├── angle_space_state.hpp
│       │   │   └── state_traits.hpp
│       │   └── measurement/
│       │       ├── azimuth.hpp
│       │       ├── azimuth_elevation.hpp
│       │       ├── azimuth_elevation_range.hpp
│       │       ├── azimuth_elevation_range_rate.hpp
│       │       ├── azimuth_elevation_range_range_rate.hpp
│       │       ├── azimuth_range.hpp
│       │       ├── azimuth_range_rate.hpp
│       │       ├── azimuth_range_range_rate.hpp
│       │       ├── elevation.hpp
│       │       ├── elevation_range.hpp
│       │       ├── elevation_range_rate.hpp
│       │       ├── elevation_range_range_rate.hpp
│       │       ├── range.hpp
│       │       ├── range_rate.hpp
│       │       ├── range_range_rate.hpp
│       │       ├── cartesian_position.hpp
│       │       └── variable_measurement.hpp
│       ├── frames/
│       │   ├── ecef.hpp
│       │   ├── ned.hpp
│       │   ├── enu.hpp
│       │   ├── fsd.hpp
│       │   ├── sensor.hpp
│       │   └── transforms.hpp
│       ├── platform/
│       │   ├── truth_platform.hpp
│       │   ├── covariance_platform.hpp     // includes MeasNoiseProp tag
│       │   ├── augmented_state.hpp
│       │   ├── considered_state.hpp
│       │   └── none_platform.hpp
│       ├── utils/
│       │   ├── angle_wrap.hpp
│       │   └── covariance_intersection.hpp
│       └── benchmark/
│           ├── metrics.hpp
│           └── monte_carlo.hpp
├── tests/
│   ├── CMakeLists.txt
│   ├── unit/
│   │   ├── test_kalman_filter.cpp
│   │   ├── test_ekf.cpp
│   │   ├── test_iekf.cpp
│   │   ├── test_ukf.cpp
│   │   ├── test_ckf.cpp
│   │   ├── test_information_filter.cpp
│   │   ├── test_schmidt_kf.cpp
│   │   ├── test_sqrt_filters.cpp
│   │   ├── test_particle_filter.cpp
│   │   ├── test_bernoulli_pf.cpp
│   │   ├── test_particle_flow.cpp
│   │   ├── test_pdaf.cpp
│   │   ├── test_oosm.cpp
│   │   ├── test_smoothers.cpp
│   │   ├── test_motion_models.cpp
│   │   ├── test_measurement_models.cpp
│   │   ├── test_transforms.cpp
│   │   ├── test_angle_wrap.cpp
│   │   ├── test_covariance_intersection.cpp
│   │   └── test_benchmark.cpp
│   ├── integration/
│   │   ├── test_ekf_cv_azelr_ned.cpp
│   │   ├── test_ukf_imm_azel_ecef.cpp
│   │   ├── test_pdaf_clutter.cpp
│   │   ├── test_oosm_delayed.cpp
│   │   ├── test_smoother_rts.cpp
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
│   ├── imm_ekf_azel_range_rate_enu.cpp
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

Each header file includes a comment block at the top citing the foundational paper(s) for the algorithm or math it implements. The table below maps each reference to the library component(s) that cite it.

### Filters

- **[KF]** Kalman, R. E. (1960). "A New Approach to Linear Filtering and Prediction Problems." *ASME Journal of Basic Engineering*, 82(1), 35-45. [PDF](https://www.cs.unc.edu/~welch/kalman/kalmanPaper.html) — `kalman_filter.hpp`, `filter_base.hpp`

- **[EKF]** Bar-Shalom, Y., Li, X. R., and Kirubarajan, T. (2001). *Estimation with Applications to Tracking and Navigation*. Wiley. ISBN 978-0-471-41655-5. [Wiley](https://onlinelibrary.wiley.com/doi/book/10.1002/0471221279) — `extended_kalman_filter.hpp`, `filter_base.hpp`, Joseph form covariance update (Ch. 5), NEES/ANEES consistency testing (Ch. 5), IMM mixing equations (Ch. 11). Note: the EKF has no single original paper; this textbook is the standard reference for EKF applied to tracking and navigation.

- **[UKF-original]** Julier, S. J. and Uhlmann, J. K. (1997). "A New Extension of the Kalman Filter to Nonlinear Systems." *Proc. SPIE 3068, Signal Processing, Sensor Fusion, and Target Recognition VI*, 182-193. [PDF](https://www.cs.unc.edu/~welch/kalman/media/pdf/Julier1997_SPIE_KF.pdf) — `unscented_kalman_filter.hpp`

- **[UKF-scaled]** Julier, S. J. (2002). "The Scaled Unscented Transformation." *Proc. American Control Conference*, 6, 4555-4559. [PDF](https://www.cs.unc.edu/~welch/kalman/media/pdf/ACC02-IEEE1357.PDF) — `unscented_kalman_filter.hpp` (alpha/beta/kappa weight formulas)

- **[UKF-practical]** Wan, E. A. and van der Merwe, R. (2000). "The Unscented Kalman Filter for Nonlinear Estimation." *Proc. IEEE Adaptive Systems for Signal Processing, Communications, and Control Symposium (AS-SPCC)*, Lake Louise, AB. [PDF](https://groups.seas.harvard.edu/courses/cs281/papers/unscented.pdf) — `unscented_kalman_filter.hpp` (algorithm implementation, augmented UKF formulation)

- **[PF-bootstrap]** Gordon, N. J., Salmond, D. J., and Smith, A. F. M. (1993). "Novel Approach to Nonlinear/Non-Gaussian Bayesian State Estimation." *IEE Proceedings F*, 140(2), 107-113. [PDF](https://people.bordeaux.inria.fr/pierre.delmoral/gordon-salmond-smith-1993.pdf) — `particle_filter.hpp`

- **[PF-tutorial]** Arulampalam, M. S., Maskell, S., Gordon, N., and Clapp, T. (2002). "A Tutorial on Particle Filters for Online Nonlinear/Non-Gaussian Bayesian Tracking." *IEEE Trans. Signal Processing*, 50(2), 174-188. [IEEE](https://ieeexplore.ieee.org/document/978374/) — `particle_filter.hpp` (systematic resampling algorithm, ESS threshold)

- **[systematic-resampling]** Kitagawa, G. (1996). "Monte Carlo Filter and Smoother for Non-Gaussian Nonlinear State Space Models." *Journal of Computational and Graphical Statistics*, 5(1), 1-25. [JSTOR](https://www.jstor.org/stable/1390750) — `particle_filter.hpp` (original systematic resampling algorithm)

- **[ESS]** Kong, A., Liu, J. S., and Wong, W. H. (1994). "Sequential Imputations and Bayesian Missing Data Problems." *Journal of the American Statistical Association*, 89(425), 278-288. [JASA](https://www.tandfonline.com/doi/abs/10.1080/01621459.1994.10476469) — `particle_filter.hpp` (effective sample size definition)

- **[IEKF]** Bell, B. M. and Cathey, F. W. (1993). "The Iterated Kalman Filter Update as a Gauss-Newton Method." *IEEE Trans. Automatic Control*, 38(2), 294-297. [IEEE](https://ieeexplore.ieee.org/document/250476/) — `iterated_ekf.hpp`

- **[CKF]** Arasaratnam, I. and Haykin, S. (2009). "Cubature Kalman Filters." *IEEE Trans. Automatic Control*, 54(6), 1254-1269. [IEEE](https://ieeexplore.ieee.org/document/4982682/) — `cubature_kalman_filter.hpp`

- **[IKF]** Anderson, B. D. O. and Moore, J. B. (1979). *Optimal Filtering*. Prentice-Hall. ISBN 978-0-13-638122-8. — `information_kalman_filter.hpp` (information filter formulation, Ch. 7)

- **[Schmidt-KF]** Schmidt, S. F. (1966). "Application of State-Space Methods to Navigation Problems." *Advances in Control Systems*, 3, 293-340. — `schmidt_kalman_filter.hpp` (considered parameters concept)

- **[Sqrt-KF]** Maybeck, P. S. (1979). *Stochastic Models, Estimation, and Control*. Vol. 1. Academic Press. ISBN 978-0-12-480701-3. — `sqrt_kalman_filter.hpp`, `sqrt_ekf.hpp`, `sqrt_ukf.hpp` (Cholesky-based covariance factorization, Ch. 6)

- **[Sqrt-UKF]** van der Merwe, R. and Wan, E. A. (2001). "The Square-Root Unscented Kalman Filter for State and Parameter-Estimation." *Proc. IEEE ICASSP*, 6, 3461-3464. [IEEE](https://ieeexplore.ieee.org/document/940586/) — `sqrt_ukf.hpp`

- **[BernoulliPF]** Ristic, B., Vo, B.-N., and Clark, D. (2012). "A Tutorial on Bernoulli Filters: Theory, Implementation and Applications." *IEEE Trans. Signal Processing*, 60(7), 3406-3430. [IEEE](https://ieeexplore.ieee.org/document/6182550/) — `bernoulli_particle_filter.hpp`

- **[particle-flow]** Daum, F. and Huang, J. (2007). "Nonlinear Filters with Log-Homotopy." *Proc. SPIE 6699, Signal and Data Processing of Small Targets*. — `particle_flow_filter.hpp` (exact flow)

- **[Gromov-flow]** Daum, F. and Huang, J. (2015). "Gromov's Method for Bayesian Stochastic Particle Flow." *Proc. IEEE Aerospace Conference*. [IEEE](https://ieeexplore.ieee.org/document/7119170/) — `particle_flow_filter.hpp` (stochastic flow variant)

- **[PDAF]** Bar-Shalom, Y. and Tse, E. (1975). "Tracking in a Cluttered Environment with Probabilistic Data Association." *Automatica*, 11(5), 451-460. — `pdaf.hpp`

- **[OOSM]** Bar-Shalom, Y. (2002). "Update with Out-of-Sequence Measurements in Tracking: Exact Solution." *IEEE Trans. Aerospace and Electronic Systems*, 38(3), 769-778. [IEEE](https://ieeexplore.ieee.org/document/1145740/) — `oosm.hpp` (Accumulated State Densities method)

- **[MCMC-PF]** Gilks, W. R. and Berzuini, C. (2001). "Following a Moving Target — Monte Carlo Inference for Dynamic Bayesian Models." *Journal of the Royal Statistical Society B*, 63(1), 127-146. [JSTOR](https://www.jstor.org/stable/2680539) — `particle_filter.hpp` (MCMC regularization after resampling)

- **[locally-optimal-proposal]** Doucet, A., Godsill, S., and Andrieu, C. (2000). "On Sequential Monte Carlo Sampling Methods for Bayesian Filtering." *Statistics and Computing*, 10(3), 197-208. — `particle_filter.hpp` (locally-optimal proposal distribution)

### Smoothers

- **[RTS]** Rauch, H. E., Tung, F., and Striebel, C. T. (1965). "Maximum Likelihood Estimates of Linear Dynamic Systems." *AIAA Journal*, 3(8), 1445-1450. — `kalman_smoother.hpp`, `extended_kalman_smoother.hpp`, `unscented_kalman_smoother.hpp`

### Motion Models

- **[Singer]** Singer, R. A. (1970). "Estimating Optimal Tracking Filter Performance for Manned Maneuvering Targets." *IEEE Trans. Aerospace and Electronic Systems*, AES-6(4), 473-483. [IEEE](https://ieeexplore.ieee.org/document/4103555/) — `singer_acceleration.hpp`

- **[maneuver-survey]** Li, X. R. and Jilkov, V. P. (2003). "Survey of Maneuvering Target Tracking. Part I: Dynamic Models." *IEEE Trans. Aerospace and Electronic Systems*, 39(4), 1333-1364. [IEEE](https://ieeexplore.ieee.org/document/1261132/) — `constant_turn_rate.hpp`, `constant_velocity.hpp`, `constant_acceleration.hpp`, `ornstein_uhlenbeck.hpp`

- **[OU]** Uhlenbeck, G. E. and Ornstein, L. S. (1930). "On the Theory of the Brownian Motion." *Physical Review*, 36(5), 823-841. — `ornstein_uhlenbeck.hpp` (mean-reverting velocity model)

- **[CTRV]** Best, R. A. and Norton, J. P. (1997). "A New Model and Efficient Tracker for a Target with Curvilinear Motion." *IEEE Trans. Aerospace and Electronic Systems*, 33(3), 1030-1037. [IEEE](https://ieeexplore.ieee.org/document/599328/) — `constant_turn_rate.hpp` (2D coordinated turn foundation; the 3D extension with pitch is derived in-house from first principles and documented with its full derivation in the header file)

- **[IMM]** Blom, H. A. P. and Bar-Shalom, Y. (1988). "The Interacting Multiple Model Algorithm for Systems with Markovian Switching Coefficients." *IEEE Trans. Automatic Control*, 33(8), 780-783. [IEEE](https://ieeexplore.ieee.org/document/1299/) — `imm.hpp`

- **[IMM-survey]** Mazor, E., Averbuch, A., Bar-Shalom, Y., and Dayan, J. (1998). "Interacting Multiple Model Methods in Target Tracking: A Survey." *IEEE Trans. Aerospace and Electronic Systems*, 34(1), 103-123. [IEEE](https://ieeexplore.ieee.org/document/640267/) — `imm.hpp` (mixing equations, implementation details)

- **[angle-space]** Aidala, V. J. and Hammel, S. E. (1983). "Utilization of Modified Polar Coordinates for Bearings-Only Tracking." *IEEE Trans. Automatic Control*, 28(3), 283-294. [IEEE](https://ieeexplore.ieee.org/document/1103223/) — `AngleSpaceState` motion model variants (inspired by the modified polar coordinate concept; note: the specific state layout `[az, el, r, r_dot]` with direct range/range-rate differs from Aidala & Hammel's canonical `[bearing, 1/r, r_dot/r]` parameterization — the library uses a direct-range variant that simplifies range measurement extraction)

- **[Q-discretization]** Van Loan, C. F. (1978). "Computing Integrals Involving the Matrix Exponential." *IEEE Trans. Automatic Control*, 23(3), 395-404. [Semantic Scholar](https://www.semanticscholar.org/paper/Computing-integrals-involving-the-matrix-Loan/6ceff7123e7e666c271a85b161e7993789dffb9d) — `singer_acceleration.hpp`, `constant_turn_rate.hpp` (process noise discretization via matrix exponential)

### Measurement Models

- **[tracking-book]** Blackman, S. S. and Popoli, R. F. (1999). *Design and Analysis of Modern Tracking Systems*. Artech House. ISBN 978-1-58053-006-4. [Artech House](https://us.artechhouse.com/Design-and-Analysis-of-Modern-Tracking-Systems-P170.aspx) — all measurement model headers (observation functions, Jacobian derivations)

- **[NRL-tracking]** Crouse, D. F. (2014). "Basic Tracking Using Nonlinear 3D Monostatic and Bistatic Measurements." *IEEE Aerospace and Electronic Systems Magazine*, 29(8), 4-53. [IEEE](https://ieeexplore.ieee.org/document/7059618/) — all measurement model headers (3D measurement functions, converted measurements)

- **[sensor-uncertainty]** Bar-Shalom, Y., Li, X. R., and Kirubarajan, T. (2001). *Estimation with Applications to Tracking and Navigation*. Wiley. — `covariance_platform.hpp` (MeasNoiseProp strategy: first-order propagation of sensor uncertainty into measurement noise covariance)

- **[CI]** Julier, S. J. and Uhlmann, J. K. (1997). "A Non-divergent Estimation Algorithm in the Presence of Unknown Correlations." *Proc. American Control Conference*, 4, 2369-2373. — `covariance_intersection.hpp`

### Coordinate Frames and Transforms

- **[nav-systems]** Groves, P. D. (2013). *Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems*. 2nd ed. Artech House. ISBN 978-1-60807-005-3. [Artech House](https://us.artechhouse.com/Principles-of-GNSS-Inertial-and-Multisensor-Integrated-Navigation-Systems-Second-Edition-P2046.aspx) — `transforms.hpp` (ECEF/NED/ENU conversions and Jacobians)

- **[aided-nav]** Farrell, J. A. (2008). *Aided Navigation: GPS with High Rate Sensors*. McGraw-Hill. ISBN 978-0-07-149329-1. [McGraw-Hill](https://www.amazon.com/Aided-Navigation-High-Rate-Sensors/dp/0071493298) — `transforms.hpp` (supplementary reference for coordinate frame definitions and Jacobians)

- **[strapdown]** Titterton, D. H. and Weston, J. L. (2004). *Strapdown Inertial Navigation Technology*. 2nd ed. AIAA/IET. ISBN 978-1-56347-693-8. [IET](https://digital-library.theiet.org/doi/book/10.1049/pbra017e) — `fsd.hpp`, `sensor.hpp` (body frame conventions, mounting angle definitions)

- **[ecef-to-lla]** Bowring, B. R. (1976). "Transformation from Spatial to Geographical Coordinates." *Survey Review*, 23(181), 323-327. [Semantic Scholar](https://www.semanticscholar.org/paper/TRANSFORMATION-FROM-SPATIAL-TO-GEOGRAPHICAL-Bowring/8ae4cbbc936b6c38d15cc6478d73761ebfeb4210) — `transforms.hpp` (ecefToLla iterative method)

- **[WGS-84]** NIMA (2000). "Department of Defense World Geodetic System 1984, Its Definition and Relationships with Local Geodetic Systems." NIMA TR8350.2, 3rd ed., Amendment 1. [NGA](https://earth-info.nga.mil/GandG/publications/tr8350.2/wgs84fin.pdf) — `transforms.hpp` (ellipsoid parameters)

### Benchmarking

- **[PCRLB]** Tichavsky, P., Muravchik, C. H., and Nehorai, A. (1998). "Posterior Cramer-Rao Bounds for Discrete-Time Nonlinear Filtering." *IEEE Trans. Signal Processing*, 46(5), 1386-1396. [IEEE](https://ieeexplore.ieee.org/document/668800/) — `metrics.hpp` (PCRLB computation)

## Design Decisions

1. **CRTP over virtual dispatch** — zero-overhead composition, fits header-only constraint, maps cleanly to the mathematical decomposition (filter algorithm, motion model, measurement model are independent axes).

2. **IMM as a motion model** — IMM is architecturally a meta-motion-model that manages multiple sub-models and their mixing weights. The filter CRTP base calls `imm.interact()` before predict and `imm.combine()` after update via tag dispatch. The full interaction/filtering/combination cycle follows Blom & Bar-Shalom (1988).

3. **Coordinate frames as tag types** — empty structs used as template parameters, selecting transform logic at compile time. No runtime frame negotiation.

4. **Platform as a separate axis** — orthogonal to filter/model/frame selection. `TruthPlatform` and `CovariancePlatform<MeasNoiseProp>` are chosen at the call site (`tracker.update(z, R, platform)`) and do not affect the tracker type. `CovariancePlatform<AugmentedState<N>>` is the exception: because it enlarges the state vector (appending `N` sensor states), it must be part of the tracker's template signature (e.g., `EKF<ConstantVelocity3D, AzElRange<NED>, AugmentedState<3>>`) so that state/covariance dimensions are correct from construction. The augmented states are propagated as constants (zero-dynamics, `F_sensor = I_N`) during predict — for `AugmentedState<6>`, this means no velocity-to-position integration within the sensor sub-state. After the first `update()` initializes the sensor state from the platform object, subsequent updates estimate the sensor state jointly with the target through the standard Kalman update (the sensor state is NOT overwritten from the platform object on subsequent calls). The platform position provided to `update()` is used only for coordinate frame conversions in the measurement model.

5. **All measurement subsets** — 15 measurement model headers covering all non-empty subsets of {Az, El, R, Rr}. Each is a standalone header with its own `h(x)` and `H(x)`.

6. **Phase-separated benchmark metrics** — maneuvering performance is evaluated by splitting trajectories into steady-state and maneuver phases, computing RMSE, NEES, peak error, and onset detection delay per phase.

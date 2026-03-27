# Backlog: Known Issues, Limitations & Improvement Opportunities

This is a transparent list of known issues and planned improvements. Contributions welcome — see the issue tracker for discussion.

---

## High Impact

### 1. Hot-Path Heap Allocations (~10 per predict/update cycle)

**Area:** Performance / Real-time
**Files:** All filter `predictImpl`/`updateImpl` methods

Every predict/update cycle allocates ~10 temporary Armadillo matrices (`F`, `Q`, `H`, `K`, `S`, `I`, `z_pred`, etc.) via `malloc`/`free`. At 1kHz this is 10K allocations/sec. While a 6-state EKF has ~50-100x headroom (10-20us vs 1000us budget), allocation jitter can cause timing spikes in hard real-time systems.

**Status:** In progress — Stages A-C of the zero-alloc hot path work have landed (fixed-size type system, motion models, measurement models). Remaining: filters, sigma-point filters, particle filters, wrappers.

---

### 2. Angle Wrapping / Smoothing Code Duplicated 15-20x

**Area:** Maintenance / Architecture

The angle wrapping loop and TrackPoint storage block are copy-pasted across ~15-20 filter/smoother methods.

**Fix:** Extract to `FilterBase::wrapInnovation()` and `FilterBase::storeTrackPoint()`.

---

### 3. PDAF/OOSM Only Work with EKF

**Area:** Architecture / Usability

Both wrappers only have an `EKF<...>` specialization. `PDAF<UKF<...>>` and `OOSM<UKF<...>>` fail to compile.

**Fix:** Add specializations for KF, UKF, CKF, or refactor to use the FilterBase interface generically.

---

### 4. Non-NED Frame Measurement Models (13 Models Blocked)

**Area:** Functionality

Every angular measurement model has `static_assert(std::is_same<Frame, NED>::value)`. ENU, ECEF, FSD, and Sensor frames are defined but can't be used with angular measurements yet.

**Fix:** Add `azimuth<Frame>`/`elevation<Frame>` dispatch in `measurement_primitives.hpp`.

---

### 5. `mutable` Cached State Breaks Thread Safety

**Area:** Thread Safety

`ConstantTurnRate3D` and `AngleSpaceState` use `mutable` cached state. If two threads share a filter instance, these will race.

**Fix:** Make cached state per-call rather than per-object.

---

### 6. MeasNoiseProp Silently Ignored by Non-EKF Filters

**Area:** Silent Correctness Bug

`CovariancePlatform<MeasNoiseProp>` passed to UKF/CKF/IEKF/SqrtEKF/SqrtUKF compiles but silently drops the platform covariance. Only EKF implements `computeREffective()`.

**Fix:** Add `computeREffective` to each filter's `updateImpl`.

---

### 7. AugmentedState Silently Broken in Non-EKF Filters

**Area:** Silent Correctness Bug

Only EKF overrides `setState` to build the augmented state vector. `UKF<..., AugmentedState<3>>` silently produces wrong results.

**Fix:** Add augmented state handling to UKF/CKF/IEKF.

---

## Medium Impact

### 8. IKF Double-Inverts Matrices Each Predict Cycle

**Area:** Performance

The predict step converts to covariance form and back, defeating the IKF's additive update advantage.

**Fix:** Use the matrix inversion lemma to stay in information form.

---

### 9. UKF/CKF/SqrtUKF Recompute Constant Weights Every Call

**Area:** Performance

Sigma-point weights are constant after construction but recomputed every predict/update.

**Fix:** Cache weights as member variables.

---

### 10. Identity Matrix Allocated Every Update

**Area:** Performance

`arma::eye(n,n)` creates a new heap-allocated identity matrix every update cycle in the Joseph form.

**Fix:** Use a `static const` member since dimension is known at compile time.

---

### 11. PDAF/OOSM Manually Proxy All FilterBase Methods

**Area:** Maintenance

Both wrappers re-implement every FilterBase method. Every new method requires 3 touch points.

**Fix:** Wrapper base class or decorator pattern.

---

### 12. EKFParams Polluted with PDAF/OOSM Fields

**Area:** Usability

`EKFParams` includes `detectionProbability`, `clutterDensity`, etc. — unrelated to the EKF itself.

**Fix:** Move PDAF/OOSM params into their own structs.

---

### 13. Duplicated Fields Across 13 Params Structs

**Area:** Maintenance

`enableSmoothing`, `refLat`, `refLon`, `refAlt` duplicated in every params struct.

**Fix:** Factor into a `CommonParams<MotionModel>` base.

---

### 14. TrackPoint Timestamps Always 0.0

**Area:** Usability

Every filter sets `pt.timestamp = 0.0`. Smoother output has no time axis.

**Fix:** Add `currentTime_` to FilterBase, auto-stamp TrackPoints.

---

### 15. Van Loan `expmat` in CTRV Q() Every Predict

**Area:** Performance

14x14 matrix exponential every predict step via Pade approximation.

**Fix:** Cache for repeated dt, or Taylor expansion for small dt.

---

### 16. Cholesky Failures Throw Exceptions

**Area:** Real-time Safety

`arma::chol()` failure throws `std::runtime_error`. Non-deterministic for real-time.

**Fix:** Use `bool ok = arma::chol(L, P, "lower")` with diagonal loading fallback.

---

### 17. IEKF Variable Iteration Count

**Area:** Real-time Determinism

Update loop exits early on convergence. Variable cost (up to 10x a single EKF update).

**Fix:** Document timing variability; optionally provide a fixed-iteration mode.

---

### 18. Platform Jacobian Zeros for Range/RangeRate Models

**Area:** Silent Correctness Bug

`Jp()` returns zeros for range and range-rate models, making MeasNoiseProp have no effect.

**Fix:** Implement correct position/velocity Jacobians.

---

### 19. VariableMeasurement Incompatible with Filter Interface

**Area:** Usability

`h()` and `H()` take an extra `ObservableMask` argument that filters don't pass.

**Fix:** Store mask as member with `setMask()` setter.

---

### 20. IMM Transition Matrix Defaults to Identity

**Area:** Usability

Default = identity means models never switch. Easy to forget to set.

**Fix:** Initialize with uniform `1/N`.

---

### 21. AugmentedState Restricted to N=3 or N=6

**Area:** Arbitrary Limitation

`static_assert(N == 3 || N == 6)` but implementation works for any N.

**Fix:** Remove the `static_assert`.

---

## Low Impact / Minor

### 22. `+ 0.0` Deep Copy Idiom

Forces deep copies via arithmetic to break Armadillo's copy-on-write. Fragile.

### 23. `M_PI` Used Inconsistently

POSIX, not standard C++. Library defines `detail::kPi` but doesn't use it everywhere.

### 24. No 2D Motion Models

All models are 3D only. No 2D variants for ground-plane/maritime tracking.

### 25. Some Measurement Models Missing AngleSpaceState Branches

2-observable models don't optimize for AngleSpaceState where values are directly in the state vector.

### 26. Platform-less `update()` Silently Uses Origin

`update(z, R)` creates `TruthPlatform({0,0,0})` — silent assumption for angular measurements.

### 27. `describeConfig()` Missing Runtime Parameters

Doesn't report motion model params or IMM sub-model configuration.

### 28. IMM Smoothing Not Implemented

Per-sub-model histories and model probabilities not stored for IMM smoothing.

### 29. Template Bloat

Each unique template combination generates a full class. Inherent to CRTP design.

### 30. No Concept Checks on Model Interfaces

Missing `f()` or `F()` produces deep template backtraces instead of clear errors.

### 31. PF Smoothing Detection is Runtime, Not Compile-Time

`enableSmoothing` is a runtime parameter; `static_assert` not possible in C++11.

### 32. Smoother Can't Detect AngleSpaceState

Smoothers use dimension heuristics for angle wrapping, which can produce false positives.

### 33. `getState()`/`getCovariance()` Return by Value

Full copies every call. Could offer `const&` accessors for zero-copy reads.

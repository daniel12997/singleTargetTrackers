# Single Target Trackers — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the complete single-target tracking library as specified in `docs/superpowers/specs/2026-03-22-single-target-trackers-design.md`.

**Architecture:** Header-only C++11 library using CRTP + policy-based design. Five layers (filter, motion model, measurement model, coordinate frame, platform policy) compose at compile time with zero virtual dispatch. All math is derived from cited research papers referenced in the spec.

**Tech Stack:** C++11, Armadillo (linear algebra), CMake + CPM (build), Google Test (testing)

**Spec Reference:** `docs/superpowers/specs/2026-03-22-single-target-trackers-design.md` — all math, equations, and algorithms are implemented from this spec. Line numbers are cited as `(spec:L<num>)` throughout.

---

## Stage Overview

This plan is split into 8 stages, each in its own file. Stages must be executed in order — each builds on the previous. Each stage produces working, testable software.

| Stage | File | Description | Status |
|-------|------|-------------|--------|
| 1 | [stage-1-foundation.md](stage-1-foundation.md) | Foundation & Build System | Pending |
| 2 | [stage-2-linear-baseline.md](stage-2-linear-baseline.md) | Linear Kalman Filter Baseline | Pending |
| 3 | [stage-3-ekf-measurement-models.md](stage-3-ekf-measurement-models.md) | EKF & Nonlinear Measurement Models | Pending |
| 4 | [stage-4-sigma-point-filters-motion-models.md](stage-4-sigma-point-filters-motion-models.md) | Sigma-Point Filters & Remaining Motion Models | Pending |
| 5 | [stage-5-platform-specialized-filters.md](stage-5-platform-specialized-filters.md) | Platform Uncertainty & Specialized Filters | Pending |
| 6 | [stage-6-particle-filters.md](stage-6-particle-filters.md) | Particle Filters | Pending |
| 7 | [stage-7-wrappers-imm-anglespace.md](stage-7-wrappers-imm-anglespace.md) | Filter Wrappers, IMM & AngleSpaceState | Pending |
| 8 | [stage-8-smoothers-benchmarking.md](stage-8-smoothers-benchmarking.md) | Smoothers, Operational Features, Benchmarking & Integration | Pending |

## Stage Dependencies

```
Stage 1 (Foundation)
  └─> Stage 2 (Linear Baseline)
        └─> Stage 3 (EKF & Measurement Models)
              ├─> Stage 4 (Sigma-Point Filters & Motion Models)
              │     └─> Stage 5 (Platform & Specialized Filters)
              │           └─> Stage 6 (Particle Filters)
              │                 └─> Stage 7 (Wrappers, IMM & AngleSpaceState)
              └─────────────────────> Stage 8 (Smoothers, Benchmarking)
                                      (depends on Stages 7 complete)
```

## Key Conventions

- **Spec references**: `(spec:L123)` means line 123 of the design spec
- **TDD**: Every feature starts with a failing test, then implementation, then passing test
- **Commits**: After each task (test + implementation passing)
- **File paths**: All paths are relative to the repository root
- **Code style**: Follow the spec's naming conventions — camelCase methods, PascalCase types, snake_case file names
- **Header-only**: All implementation in `.hpp` files under `include/stt/`
- **Tests**: Google Test in `tests/unit/`, `tests/integration/`, `tests/e2e/`
- **Loop counters**: Use `arma::uword` (not `int`) for all Armadillo container indexing to satisfy `-Wconversion -Werror`
- **arma::vec construction**: Use `arma::vec({v1, v2, v3})` explicitly, NOT brace-init `return {v1, v2, v3}` which may not compile in C++11. For EXPECT_EQ with unsigned, use `3u` literals
- **Measurement models**: Templated on Frame only (`AzElRange<NED>`). MotionModel is a template parameter on `h()`/`H()` member functions, provided by the filter: `measModel_.template h<MotionModel>(x, platform)`
- **Params structs**: Inherit from MotionModel so `params.q = 1.0` works (spec:L127). Filters copy via `static_cast<const MotionModel&>(params)`. For IMM, per-sub-model params accessed via `subModelParams<N>()`
- **Frame dispatch**: Measurement models dispatch on the Frame tag type. NED/ENU compute observables directly. ECEF converts to local NED tangent plane at platform position. FSD/Sensor applies body-frame rotation before computing observables. All dispatched via template specialization or tag dispatch in measurement primitives
- **Platform argument**: `predict(dt, platform)` must pass platform to motion model for AngleSpaceState. For Cartesian-state models, the platform argument is ignored
- **Motion model templates**: All motion models are class templates with a default `Tag = void` parameter: `template <typename Tag = void> struct ConstantVelocity3D`. Cartesian usage is `ConstantVelocity3D<>` (or just `ConstantVelocity3D<>` since default is void). AngleSpaceState usage is `ConstantVelocity3D<AngleSpaceState>` (spec:L82). This enables `state_traits` specialization per tag. Note: In user-facing code the `<>` can be omitted when Tag defaults to void, but in template contexts the `<>` is required

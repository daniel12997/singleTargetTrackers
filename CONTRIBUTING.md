# Contributing to singleTargetTrackers

Thanks for your interest in contributing! Here's how to get started.

## Reporting Bugs

Open a GitHub issue with:
- What you expected to happen
- What actually happened
- Minimal reproduction (filter type, motion/measurement models, state dimensions)
- Compiler and platform

## Submitting Changes

1. Fork the repo and create a branch from `main`
2. Make your changes
3. Ensure all tests pass: `cd build && ctest --output-on-failure`
4. Ensure your code compiles with strict warnings (`-Wall -Wextra -Wpedantic -Werror`)
5. Open a pull request

## Code Style

- C++11 (no C++14/17 features)
- 4-space indentation
- Armadillo for all linear algebra
- Use `arma::uword` for loop counters indexing Armadillo containers
- Run `clang-format` before committing (config in `.clang-format`)

## Testing

Tests live in `tests/` organized by level:
- `tests/unit/` — individual filter/model tests
- `tests/integration/` — multi-component tests
- `tests/e2e/` — full tracking scenarios

Add tests for new features. Run the full suite before submitting:
```bash
cmake -B build -DSTT_BUILD_TESTS=ON
cmake --build build
cd build && ctest --output-on-failure
```

## Architecture

This is a header-only library. All code lives in `include/stt/`. The main components:
- `filters/` — filter implementations (EKF, UKF, PF, etc.)
- `models/motion/` — motion models (CV, CA, CTRV, etc.)
- `models/measurement/` — measurement models (azimuth, range, etc.)
- `frames/` — coordinate frames (NED, ENU, ECEF, etc.)
- `platform/` — sensor platform policies
- `smoothers/` — RTS smoothers
- `benchmark/` — Monte Carlo benchmarking

Filters are composed via template parameters: `Filter<MotionModel, MeasurementModel, PlatformPolicy>`.

## Known Issues

See [BACKLOG.md](BACKLOG.md) for known issues and planned improvements. Contributions toward any of these are especially welcome.

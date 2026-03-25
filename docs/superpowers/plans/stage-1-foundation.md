# Stage 1: Foundation & Build System

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Set up the build system, utilities, coordinate frame types, transforms, state traits infrastructure, and platform type shells so that subsequent stages can build filters and models on a solid foundation.

**Architecture:** CMake + CPM fetches Armadillo and Google Test. All library code lives in `include/stt/` as headers. Coordinate frames are empty tag structs used as template parameters (spec:L774-784). Transforms provide all frame conversions with analytic Jacobians (spec:L788-801). State traits bridge motion models and measurement models at compile time (spec:L104-117).

**Tech Stack:** C++11, Armadillo, CMake + CPM, Google Test

**Spec Reference:** `docs/superpowers/specs/2026-03-22-single-target-trackers-design.md`

---

## File Structure

| File | Responsibility |
|------|---------------|
| `CMakeLists.txt` | Root build config, CPM setup, Armadillo + GTest deps |
| `cmake/CPM.cmake` | CPM package manager bootstrap |
| `tests/CMakeLists.txt` | Test build config |
| `include/stt/utils/angle_wrap.hpp` | `AngleWrap<T>` value-wrapper type (spec:L733) |
| `include/stt/frames/ecef.hpp` | ECEF tag struct |
| `include/stt/frames/ned.hpp` | NED tag struct |
| `include/stt/frames/enu.hpp` | ENU tag struct |
| `include/stt/frames/fsd.hpp` | FSD<ParentFrame> tag struct (spec:L779) |
| `include/stt/frames/sensor.hpp` | Sensor<ParentFrame> tag struct (spec:L780) |
| `include/stt/frames/transforms.hpp` | All coordinate transforms + Jacobians (spec:L788-801) |
| `include/stt/models/motion/state_traits.hpp` | `state_traits<MotionModel>` trait struct (spec:L104-117) |
| `include/stt/platform/truth_platform.hpp` | `TruthPlatform` — exact sensor position (spec:L203-204) |
| `include/stt/platform/none_platform.hpp` | `NonePlatform` — default policy tag (spec:L45) |
| `include/stt/platform/augmented_state.hpp` | `AugmentedState<N>` — template tag only (spec:L45) |
| `include/stt/platform/considered_state.hpp` | `ConsideredState<N>` — template tag only (spec:L299) |
| `include/stt/platform/covariance_platform.hpp` | `CovariancePlatform<Policy>` — shell (spec:L207-211) |
| `tests/unit/test_angle_wrap.cpp` | AngleWrap tests |
| `tests/unit/test_transforms.cpp` | Transform + Jacobian tests |

---

## Task 1: CMake + CPM Build System

**Files:**
- Create: `CMakeLists.txt`
- Create: `cmake/CPM.cmake`
- Create: `tests/CMakeLists.txt`

- [ ] **Step 1: Download CPM.cmake**

Run: `mkdir -p cmake && curl -L https://github.com/cpm-cmake/CPM.cmake/releases/latest/download/CPM.cmake -o cmake/CPM.cmake`

- [ ] **Step 2: Write root CMakeLists.txt**

```cmake
cmake_minimum_required(VERSION 3.14)
project(singleTargetTrackers VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Strict warnings — all code must compile warning-free
# Note: -Wconversion and -Wsign-conversion are intentional. All loop counters
# must use arma::uword (not int) when indexing Armadillo containers to avoid
# signed/unsigned conversion warnings treated as errors.
add_compile_options(-Wall -Wextra -Wpedantic -Werror -Wconversion -Wsign-conversion -Wshadow)

# Sanitizers for test builds (ASan + UBSan)
option(STT_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" ON)
if(STT_ENABLE_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g3)
    add_link_options(-fsanitize=address,undefined)
endif()

# CPM package manager
include(cmake/CPM.cmake)

# Armadillo via CPM
CPMAddPackage(
    NAME armadillo
    GITHUB_REPOSITORY conradsnicta/armadillo-code
    GIT_TAG 14.2.2
    OPTIONS
        "BUILD_SMOKE_TEST OFF"
)

# Header-only library target
add_library(stt INTERFACE)
target_include_directories(stt INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(stt INTERFACE armadillo)

# Testing
option(STT_BUILD_TESTS "Build tests" ON)
if(STT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
```

- [ ] **Step 3: Write tests CMakeLists.txt**

```cmake
CPMAddPackage(
    NAME googletest
    GITHUB_REPOSITORY google/googletest
    GIT_TAG v1.14.0
    OPTIONS
        "INSTALL_GTEST OFF"
        "gtest_force_shared_crt ON"
)

# Helper function to add a test
function(stt_add_test TEST_NAME TEST_SOURCE)
    add_executable(${TEST_NAME} ${TEST_SOURCE})
    target_link_libraries(${TEST_NAME} PRIVATE stt GTest::gtest_main)
    add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
    # Sanitizer runtime options for Linux — enable symbolization, stack traces,
    # and halt-on-error so failures are caught immediately in CI and locally.
    set_tests_properties(${TEST_NAME} PROPERTIES ENVIRONMENT
        "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:symbolize=1:print_stacktrace=1;\
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1;\
LSAN_OPTIONS=suppressions=${CMAKE_SOURCE_DIR}/lsan_suppressions.txt"
    )
endfunction()
```

- [ ] **Step 4: Create include directory structure and sanitizer suppressions**

Create an empty LSan suppressions file for third-party library leaks (Armadillo, LAPACK):
```bash
echo '# LSan suppressions for third-party libraries
# Add suppressions here if Armadillo or LAPACK report false-positive leaks
# Example: leak:liblapack' > lsan_suppressions.txt
```

Run:
```bash
mkdir -p include/stt/filters
mkdir -p include/stt/smoothers
mkdir -p include/stt/models/motion
mkdir -p include/stt/models/measurement
mkdir -p include/stt/frames
mkdir -p include/stt/platform
mkdir -p include/stt/utils
mkdir -p include/stt/benchmark
mkdir -p tests/unit
mkdir -p tests/integration
mkdir -p tests/e2e
mkdir -p examples
```

- [ ] **Step 5: Verify build configures**

Run: `mkdir -p build && cd build && cmake .. -DSTT_BUILD_TESTS=ON`
Expected: CMake configures successfully, finds Armadillo and GTest

- [ ] **Step 6: Commit**

```bash
git add CMakeLists.txt cmake/CPM.cmake tests/CMakeLists.txt lsan_suppressions.txt
git commit -m "feat: add CMake build system with CPM, Armadillo, and GTest"
```

---

## Task 2: AngleWrap Utility

**Files:**
- Create: `include/stt/utils/angle_wrap.hpp`
- Create: `tests/unit/test_angle_wrap.cpp`
- Modify: `tests/CMakeLists.txt`

The `AngleWrap<T>` type is a lightweight value-wrapper (spec:L733) with overloaded subtraction that wraps to `[-pi, pi]`. Supports comparison operators on the wrapped value. Implicit conversion to/from `T`. Used internally by measurement models for innovation computation.

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_angle_wrap.cpp
#include <stt/utils/angle_wrap.hpp>
#include <gtest/gtest.h>
#include <cmath>

using stt::AngleWrap;

TEST(AngleWrapTest, SubtractionWrapsToMinusPiPi) {
    // Near the +/- pi boundary (spec:L733)
    AngleWrap<double> a(3.0);
    AngleWrap<double> b(-3.0);
    double diff = a - b;
    // 3.0 - (-3.0) = 6.0, wrapped to 6.0 - 2*pi ≈ -0.2832
    EXPECT_NEAR(diff, 6.0 - 2.0 * M_PI, 1e-12);
}

TEST(AngleWrapTest, SubtractionNoWrapNeeded) {
    AngleWrap<double> a(1.0);
    AngleWrap<double> b(0.5);
    double diff = a - b;
    EXPECT_NEAR(diff, 0.5, 1e-12);
}

TEST(AngleWrapTest, SubtractionNegativeSide) {
    AngleWrap<double> a(-3.0);
    AngleWrap<double> b(3.0);
    double diff = a - b;
    // -3.0 - 3.0 = -6.0, wrapped to -6.0 + 2*pi ≈ 0.2832
    EXPECT_NEAR(diff, -6.0 + 2.0 * M_PI, 1e-12);
}

TEST(AngleWrapTest, ImplicitConversionToDouble) {
    AngleWrap<double> a(1.5);
    double val = a;
    EXPECT_DOUBLE_EQ(val, 1.5);
}

TEST(AngleWrapTest, ImplicitConversionFromDouble) {
    AngleWrap<double> a = 1.5;
    EXPECT_DOUBLE_EQ(static_cast<double>(a), 1.5);
}

TEST(AngleWrapTest, ComparisonOperators) {
    // Comparison on wrapped value in [-pi, pi] (spec:L733)
    AngleWrap<double> a(3.14);
    AngleWrap<double> b(-3.14);
    EXPECT_TRUE(a > b);  // 3.14 > -3.14 in [-pi, pi] range

    AngleWrap<double> c(1.0);
    AngleWrap<double> d(1.0);
    EXPECT_TRUE(c == d);
    EXPECT_FALSE(c != d);
    EXPECT_FALSE(c < d);
    EXPECT_TRUE(c <= d);
    EXPECT_TRUE(c >= d);
}

TEST(AngleWrapTest, ComparisonWrapsBeforeComparing) {
    // Values outside [-pi, pi] must be wrapped before comparison (spec:L733)
    AngleWrap<double> a(7.0);   // wrap(7.0) ≈ 0.717
    AngleWrap<double> b(3.14);  // wrap(3.14) = 3.14
    EXPECT_TRUE(a < b);  // 0.717 < 3.14 (after wrapping)
    EXPECT_FALSE(a > b);
}

TEST(AngleWrapTest, ExactPiBoundary) {
    AngleWrap<double> a(M_PI);
    AngleWrap<double> b(-M_PI);
    double diff = a - b;
    // pi - (-pi) = 2*pi, wrapped to 0
    EXPECT_NEAR(diff, 0.0, 1e-12);
}

TEST(AngleWrapTest, ZeroDifference) {
    AngleWrap<double> a(2.0);
    AngleWrap<double> b(2.0);
    EXPECT_NEAR(a - b, 0.0, 1e-12);
}

TEST(AngleWrapTest, LargeValues) {
    // Values well outside [-pi, pi] — stored as-is, wrapping on subtraction only
    AngleWrap<double> a(10.0);
    AngleWrap<double> b(3.0);
    double diff = a - b;
    // 7.0 wrapped to 7.0 - 2*pi ≈ 0.7168
    EXPECT_NEAR(diff, 7.0 - 2.0 * M_PI, 1e-12);
}
```

- [ ] **Step 2: Add test to CMakeLists.txt**

Add to `tests/CMakeLists.txt`:
```cmake
stt_add_test(test_angle_wrap unit/test_angle_wrap.cpp)
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cd build && cmake .. && cmake --build . --target test_angle_wrap && ctest -R test_angle_wrap -V`
Expected: FAIL — `stt/utils/angle_wrap.hpp` not found

- [ ] **Step 4: Write AngleWrap implementation**

```cpp
// include/stt/utils/angle_wrap.hpp
#ifndef STT_UTILS_ANGLE_WRAP_HPP
#define STT_UTILS_ANGLE_WRAP_HPP

// AngleWrap<T> — lightweight value-wrapper with wrapped subtraction.
//
// Subtraction wraps the result to [-pi, pi]. Comparison operators operate
// on the stored value (total order, not circular ordering). Implicit
// conversion to/from T. Addition is NOT overloaded — angular corrections
// are applied explicitly where needed.
//
// Reference: spec lines 733-734
// Usage: AngleWrap<double>(a) - AngleWrap<double>(b) gives wrapped difference.

#include <cmath>

namespace stt {

template <typename T>
class AngleWrap {
public:
    AngleWrap() : value_(0) {}
    AngleWrap(T value) : value_(value) {}  // NOLINT: implicit conversion intended

    operator T() const { return value_; }  // NOLINT: implicit conversion intended

    T value() const { return value_; }

    // Subtraction wraps result to [-pi, pi]
    friend T operator-(AngleWrap lhs, AngleWrap rhs) {
        T diff = lhs.value_ - rhs.value_;
        return wrap(diff);
    }

    // Comparison operators on WRAPPED value in [-pi, pi] (total order, not circular)
    // Per spec:L733 — operators operate on the wrapped value, not the raw stored value.
    friend bool operator==(AngleWrap lhs, AngleWrap rhs) { return wrap(lhs.value_) == wrap(rhs.value_); }
    friend bool operator!=(AngleWrap lhs, AngleWrap rhs) { return wrap(lhs.value_) != wrap(rhs.value_); }
    friend bool operator<(AngleWrap lhs, AngleWrap rhs) { return wrap(lhs.value_) < wrap(rhs.value_); }
    friend bool operator<=(AngleWrap lhs, AngleWrap rhs) { return wrap(lhs.value_) <= wrap(rhs.value_); }
    friend bool operator>(AngleWrap lhs, AngleWrap rhs) { return wrap(lhs.value_) > wrap(rhs.value_); }
    friend bool operator>=(AngleWrap lhs, AngleWrap rhs) { return wrap(lhs.value_) >= wrap(rhs.value_); }

private:
    T value_;

    static T wrap(T angle) {
        // Wrap to [-pi, pi] using fmod-based approach
        angle = std::fmod(angle + M_PI, 2.0 * M_PI);
        if (angle < 0) angle += 2.0 * M_PI;
        return angle - M_PI;
    }
};

}  // namespace stt

#endif  // STT_UTILS_ANGLE_WRAP_HPP
```

- [ ] **Step 5: Run test to verify it passes**

Run: `cd build && cmake .. && cmake --build . --target test_angle_wrap && ctest -R test_angle_wrap -V`
Expected: All tests PASS

- [ ] **Step 6: Commit**

```bash
git add include/stt/utils/angle_wrap.hpp tests/unit/test_angle_wrap.cpp tests/CMakeLists.txt
git commit -m "feat: add AngleWrap<T> value-wrapper with wrapped subtraction"
```

---

## Task 3: Coordinate Frame Tag Types

**Files:**
- Create: `include/stt/frames/ecef.hpp`
- Create: `include/stt/frames/ned.hpp`
- Create: `include/stt/frames/enu.hpp`
- Create: `include/stt/frames/fsd.hpp`
- Create: `include/stt/frames/sensor.hpp`

Coordinate frames are empty tag structs used as template parameters, selecting transform logic at compile time (spec:L774-784). No runtime frame negotiation.

- [ ] **Step 1: Write ECEF tag**

```cpp
// include/stt/frames/ecef.hpp
#ifndef STT_FRAMES_ECEF_HPP
#define STT_FRAMES_ECEF_HPP

// ECEF — Earth-Centered Earth-Fixed Cartesian frame.
// Tag type used as template parameter for measurement models and transforms.
// Reference: spec line 776

namespace stt {

struct ECEF {};

}  // namespace stt

#endif  // STT_FRAMES_ECEF_HPP
```

- [ ] **Step 2: Write NED tag**

```cpp
// include/stt/frames/ned.hpp
#ifndef STT_FRAMES_NED_HPP
#define STT_FRAMES_NED_HPP

// NED — North-East-Down local tangent plane frame.
// Reference point (refLat, refLon, refAlt) is set via params struct (spec:L784).
// Tag type used as template parameter.
// Reference: spec line 777

namespace stt {

struct NED {};

}  // namespace stt

#endif  // STT_FRAMES_NED_HPP
```

- [ ] **Step 3: Write ENU tag**

```cpp
// include/stt/frames/enu.hpp
#ifndef STT_FRAMES_ENU_HPP
#define STT_FRAMES_ENU_HPP

// ENU — East-North-Up local tangent plane frame.
// Reference point (refLat, refLon, refAlt) is set via params struct (spec:L784).
// Tag type used as template parameter.
// Reference: spec line 778

namespace stt {

struct ENU {};

}  // namespace stt

#endif  // STT_FRAMES_ENU_HPP
```

- [ ] **Step 4: Write FSD tag**

```cpp
// include/stt/frames/fsd.hpp
#ifndef STT_FRAMES_FSD_HPP
#define STT_FRAMES_FSD_HPP

// FSD<ParentFrame> — Forward-Starboard-Down body-fixed frame.
// State is maintained in ParentFrame; FSD is used only for measurement conversion
// using the platform's current attitude (heading, pitch, roll) (spec:L779-782).
// Reference: Titterton & Weston (2004) for body frame conventions (spec:L1134)

namespace stt {

template <typename ParentFrame>
struct FSD {};

}  // namespace stt

#endif  // STT_FRAMES_FSD_HPP
```

- [ ] **Step 5: Write Sensor tag**

```cpp
// include/stt/frames/sensor.hpp
#ifndef STT_FRAMES_SENSOR_HPP
#define STT_FRAMES_SENSOR_HPP

// Sensor<ParentFrame> — Sensor-body frame.
// Related to FSD by fixed mounting angles (azBias, elBias, rollBias).
// State is maintained in ParentFrame; Sensor is used only for measurement
// conversion (spec:L780-782).
// Reference: Titterton & Weston (2004) for mounting angle definitions (spec:L1134)

namespace stt {

template <typename ParentFrame>
struct Sensor {};

}  // namespace stt

#endif  // STT_FRAMES_SENSOR_HPP
```

- [ ] **Step 6: Verify all headers compile**

Create a quick compile test:
Run: `echo '#include <stt/frames/ecef.hpp>
#include <stt/frames/ned.hpp>
#include <stt/frames/enu.hpp>
#include <stt/frames/fsd.hpp>
#include <stt/frames/sensor.hpp>
int main() { stt::ECEF e; stt::NED n; stt::ENU u; stt::FSD<stt::NED> f; stt::Sensor<stt::NED> s; (void)e; (void)n; (void)u; (void)f; (void)s; }' > /tmp/test_frames.cpp && cd build && cmake .. && g++ -std=c++11 -I../include /tmp/test_frames.cpp -o /dev/null`
Expected: Compiles successfully

- [ ] **Step 7: Commit**

```bash
git add include/stt/frames/ecef.hpp include/stt/frames/ned.hpp include/stt/frames/enu.hpp include/stt/frames/fsd.hpp include/stt/frames/sensor.hpp
git commit -m "feat: add coordinate frame tag types (ECEF, NED, ENU, FSD, Sensor)"
```

---

## Task 4: WGS-84 Constants and Coordinate Transforms

**Files:**
- Create: `include/stt/frames/transforms.hpp`
- Create: `tests/unit/test_transforms.cpp`
- Modify: `tests/CMakeLists.txt`

Transforms provide all frame conversions with full Jacobians (spec:L788-801). Uses WGS-84 ellipsoid parameters (spec:L1138). `ecefToLla` uses the Bowring iterative method (spec:L801, L1136).

This is a large file. The transforms are free functions, thread-safe (spec:L23).

- [ ] **Step 1: Write the failing test for ecefToNed and nedToEcef**

```cpp
// tests/unit/test_transforms.cpp
#include <stt/frames/transforms.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>

using namespace stt;

// Helper: numerical Jacobian via central differences
template <typename Func>
arma::mat numericalJacobian(Func f, const arma::vec& x, double eps = 1e-7) {
    arma::vec f0 = f(x);
    arma::mat J(f0.n_rows, x.n_rows);
    for (arma::uword i = 0; i < x.n_rows; ++i) {
        arma::vec xp = x, xm = x;
        xp(i) += eps;
        xm(i) -= eps;
        J.col(i) = (f(xp) - f(xm)) / (2.0 * eps);
    }
    return J;
}

// Reference point: approximately London (51.5°N, 0°W, 0m)
static const double refLat = 51.5 * M_PI / 180.0;
static const double refLon = 0.0;
static const double refAlt = 0.0;

TEST(TransformsTest, EcefToNedAndBack) {
    // Convert ref point to ECEF, then to NED — should be origin
    arma::vec3 llaRef = {refLat, refLon, refAlt};
    arma::vec3 ecefRef = llaToEcef(llaRef);
    arma::mat33 J_unused;
    arma::vec3 ned = ecefToNed(ecefRef, refLat, refLon, refAlt, J_unused);
    EXPECT_NEAR(ned(0), 0.0, 1e-6);
    EXPECT_NEAR(ned(1), 0.0, 1e-6);
    EXPECT_NEAR(ned(2), 0.0, 1e-6);
}

TEST(TransformsTest, NedToEcefRoundTrip) {
    arma::vec3 nedPos = {100.0, 200.0, -50.0};
    arma::mat33 J1, J2;
    arma::vec3 ecef = nedToEcef(nedPos, refLat, refLon, refAlt, J1);
    arma::vec3 nedBack = ecefToNed(ecef, refLat, refLon, refAlt, J2);
    EXPECT_NEAR(arma::norm(nedPos - nedBack), 0.0, 1e-6);
}

TEST(TransformsTest, EcefToNedJacobianNumerical) {
    arma::vec3 ecefRef = llaToEcef({refLat, refLon, refAlt});
    arma::vec3 ecefPoint = ecefRef + arma::vec3{100.0, 200.0, 50.0};

    arma::mat33 Janalytic;
    ecefToNed(ecefPoint, refLat, refLon, refAlt, Janalytic);

    auto f = [&](const arma::vec& x) -> arma::vec {
        arma::mat33 J;
        return ecefToNed(x, refLat, refLon, refAlt, J);
    };
    arma::mat Jnum = numericalJacobian(f, ecefPoint);
    EXPECT_NEAR(arma::norm(Janalytic - Jnum, "fro"), 0.0, 1e-4);
}

TEST(TransformsTest, NedToEcefJacobianNumerical) {
    arma::vec3 nedPos = {100.0, 200.0, -50.0};

    arma::mat33 Janalytic;
    nedToEcef(nedPos, refLat, refLon, refAlt, Janalytic);

    auto f = [&](const arma::vec& x) -> arma::vec {
        arma::mat33 J;
        return nedToEcef(x, refLat, refLon, refAlt, J);
    };
    arma::mat Jnum = numericalJacobian(f, nedPos);
    EXPECT_NEAR(arma::norm(Janalytic - Jnum, "fro"), 0.0, 1e-4);
}

TEST(TransformsTest, NedToEnuAndBack) {
    arma::vec3 ned = {100.0, 200.0, -50.0};
    arma::mat33 J1, J2;
    arma::vec3 enu = nedToEnu(ned, J1);
    arma::vec3 nedBack = enuToNed(enu, J2);
    EXPECT_NEAR(arma::norm(ned - nedBack), 0.0, 1e-12);
    // NED->ENU: [E,N,U] = [y, x, -z]
    EXPECT_DOUBLE_EQ(enu(0), 200.0);  // East = NED.y
    EXPECT_DOUBLE_EQ(enu(1), 100.0);  // North = NED.x
    EXPECT_DOUBLE_EQ(enu(2), 50.0);   // Up = -NED.z
}

TEST(TransformsTest, NedToFsdAndBack) {
    // heading=0, pitch=0, roll=0 should be identity
    arma::vec3 ned = {100.0, 200.0, -50.0};
    arma::mat33 J1, J2;
    arma::vec3 fsd = nedToFsd(ned, 0.0, 0.0, 0.0, J1);
    EXPECT_NEAR(arma::norm(ned - fsd), 0.0, 1e-12);
    arma::vec3 nedBack = fsdToNed(fsd, 0.0, 0.0, 0.0, J2);
    EXPECT_NEAR(arma::norm(ned - nedBack), 0.0, 1e-12);
}

TEST(TransformsTest, NedToFsdJacobianNumerical) {
    arma::vec3 ned = {100.0, 200.0, -50.0};
    double heading = 0.5, pitch = 0.1, roll = -0.2;

    arma::mat33 Janalytic;
    nedToFsd(ned, heading, pitch, roll, Janalytic);

    auto f = [&](const arma::vec& x) -> arma::vec {
        arma::mat33 J;
        return nedToFsd(x, heading, pitch, roll, J);
    };
    arma::mat Jnum = numericalJacobian(f, ned);
    EXPECT_NEAR(arma::norm(Janalytic - Jnum, "fro"), 0.0, 1e-4);
}

TEST(TransformsTest, FsdToSensorAndBack) {
    arma::vec3 fsd = {100.0, 50.0, -20.0};
    double azBias = 0.01, elBias = -0.005, rollBias = 0.002;
    arma::mat33 J1, J2;
    arma::vec3 sensor = fsdToSensor(fsd, azBias, elBias, rollBias, J1);
    arma::vec3 fsdBack = sensorToFsd(sensor, azBias, elBias, rollBias, J2);
    EXPECT_NEAR(arma::norm(fsd - fsdBack), 0.0, 1e-9);
}

TEST(TransformsTest, EcefToLlaAndBack) {
    // Reference: Bowring iterative method (spec:L801)
    arma::vec3 lla = {refLat, refLon, refAlt};
    arma::mat33 J1;
    arma::vec3 ecef = llaToEcef(lla, J1);
    arma::mat33 J2;
    arma::vec3 llaBack = ecefToLla(ecef, J2);
    EXPECT_NEAR(llaBack(0), refLat, 1e-12);
    EXPECT_NEAR(llaBack(1), refLon, 1e-12);
    EXPECT_NEAR(llaBack(2), refAlt, 1e-3);  // altitude precision ~mm
}

TEST(TransformsTest, LlaToEcefJacobianNumerical) {
    arma::vec3 lla = {refLat, refLon, 100.0};
    arma::mat33 Janalytic;
    llaToEcef(lla, Janalytic);

    auto f = [](const arma::vec& x) -> arma::vec {
        arma::mat33 J;
        return llaToEcef(x, J);
    };
    arma::mat Jnum = numericalJacobian(f, lla);
    EXPECT_NEAR(arma::norm(Janalytic - Jnum, "fro"), 0.0, 1e-2);
}

TEST(TransformsTest, EcefToLlaJacobianNumerical) {
    arma::vec3 ecef = llaToEcef({refLat, refLon, 100.0});
    arma::mat33 Janalytic;
    ecefToLla(ecef, Janalytic);

    auto f = [](const arma::vec& x) -> arma::vec {
        arma::mat33 J;
        return ecefToLla(x, J);
    };
    arma::mat Jnum = numericalJacobian(f, ecef);
    EXPECT_NEAR(arma::norm(Janalytic - Jnum, "fro"), 0.0, 1e-4);
}
```

- [ ] **Step 2: Add test to CMakeLists.txt**

Add to `tests/CMakeLists.txt`:
```cmake
stt_add_test(test_transforms unit/test_transforms.cpp)
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cd build && cmake .. && cmake --build . --target test_transforms 2>&1 | head -20`
Expected: FAIL — `stt/frames/transforms.hpp` not found

- [ ] **Step 4: Write transforms implementation**

All transforms reference the spec (spec:L788-801) and use WGS-84 parameters (spec:L1138). The `ecefToLla` uses Bowring's iterative method (spec:L801, L1136). All Jacobians are analytic, verified against numerical differentiation in the tests. Free functions, thread-safe (spec:L23).

```cpp
// include/stt/frames/transforms.hpp
#ifndef STT_FRAMES_TRANSFORMS_HPP
#define STT_FRAMES_TRANSFORMS_HPP

// Coordinate frame transforms with analytic Jacobians.
//
// All conversions use WGS-84 ellipsoid parameters.
// ecefToLla uses the Bowring iterative method.
//
// References:
//   Groves (2013) "Principles of GNSS, Inertial, and Multisensor Integrated
//     Navigation Systems" — ECEF/NED/ENU conversions (spec:L1130-1131)
//   Farrell (2008) "Aided Navigation" — supplementary frame definitions (spec:L1132-1133)
//   Titterton & Weston (2004) "Strapdown Inertial Navigation" — FSD/Sensor frames (spec:L1134)
//   Bowring (1976) — ecefToLla iterative method (spec:L1136)
//   NIMA (2000) WGS-84 TR8350.2 — ellipsoid parameters (spec:L1138)

#include <armadillo>
#include <cmath>

namespace stt {

// WGS-84 ellipsoid constants (spec:L1138)
namespace wgs84 {
    static constexpr double a = 6378137.0;               // semi-major axis (m)
    static constexpr double f = 1.0 / 298.257223563;     // flattening
    static constexpr double b = a * (1.0 - f);           // semi-minor axis
    static constexpr double e2 = 2.0 * f - f * f;        // first eccentricity squared
    static constexpr double ep2 = (a * a - b * b) / (b * b);  // second eccentricity squared
}

// -------------------------------------------------------------------
// LLA <-> ECEF  (spec:L796-797)
// -------------------------------------------------------------------

// llaToEcef: [lat, lon, alt] -> [x, y, z] in ECEF meters
// lat, lon in radians, alt in meters above ellipsoid
inline arma::vec3 llaToEcef(const arma::vec3& lla, arma::mat33& J) {
    const double lat = lla(0), lon = lla(1), alt = lla(2);
    const double slat = std::sin(lat), clat = std::cos(lat);
    const double slon = std::sin(lon), clon = std::cos(lon);

    const double N = wgs84::a / std::sqrt(1.0 - wgs84::e2 * slat * slat);

    arma::vec3 ecef;
    ecef(0) = (N + alt) * clat * clon;
    ecef(1) = (N + alt) * clat * slon;
    ecef(2) = (N * (1.0 - wgs84::e2) + alt) * slat;

    // Jacobian d(ecef)/d(lla)
    const double dN_dlat = wgs84::a * wgs84::e2 * slat * clat /
                           std::pow(1.0 - wgs84::e2 * slat * slat, 1.5);

    // dx/dlat, dx/dlon, dx/dalt
    J(0, 0) = dN_dlat * clat * clon - (N + alt) * slat * clon;
    J(0, 1) = -(N + alt) * clat * slon;
    J(0, 2) = clat * clon;

    // dy/dlat, dy/dlon, dy/dalt
    J(1, 0) = dN_dlat * clat * slon - (N + alt) * slat * slon;
    J(1, 1) = (N + alt) * clat * clon;
    J(1, 2) = clat * slon;

    // dz/dlat, dz/dlon, dz/dalt
    const double dNe2_dlat = (1.0 - wgs84::e2) * dN_dlat;
    J(2, 0) = dNe2_dlat * slat + (N * (1.0 - wgs84::e2) + alt) * clat;
    J(2, 1) = 0.0;
    J(2, 2) = slat;

    return ecef;
}

// Overload without Jacobian
inline arma::vec3 llaToEcef(const arma::vec3& lla) {
    arma::mat33 J;
    return llaToEcef(lla, J);
}

// ecefToLla: [x, y, z] -> [lat, lon, alt]
// Uses Bowring iterative method (spec:L801, L1136)
// Converges in one iteration for terrestrial altitudes.
inline arma::vec3 ecefToLla(const arma::vec3& ecef, arma::mat33& J) {
    const double x = ecef(0), y = ecef(1), z = ecef(2);
    const double p = std::sqrt(x * x + y * y);
    const double lon = std::atan2(y, x);

    // Bowring iteration (one iteration sufficient for terrestrial altitudes)
    double beta = std::atan2(z, (1.0 - wgs84::f) * p);
    double lat = std::atan2(
        z + wgs84::ep2 * wgs84::b * std::pow(std::sin(beta), 3),
        p - wgs84::e2 * wgs84::a * std::pow(std::cos(beta), 3)
    );

    // One refinement iteration
    beta = std::atan2((1.0 - wgs84::f) * std::sin(lat), std::cos(lat));
    lat = std::atan2(
        z + wgs84::ep2 * wgs84::b * std::pow(std::sin(beta), 3),
        p - wgs84::e2 * wgs84::a * std::pow(std::cos(beta), 3)
    );

    const double slat = std::sin(lat), clat = std::cos(lat);
    const double N = wgs84::a / std::sqrt(1.0 - wgs84::e2 * slat * slat);
    const double alt = (std::abs(clat) > 1e-10) ? (p / clat - N) : (std::abs(z) / std::abs(slat) - N * (1.0 - wgs84::e2));

    // Jacobian: computed as inverse of d(ecef)/d(lla) from llaToEcef
    arma::vec3 lla = {lat, lon, alt};
    arma::mat33 J_fwd;
    llaToEcef(lla, J_fwd);
    J = arma::inv(J_fwd);

    return lla;
}

inline arma::vec3 ecefToLla(const arma::vec3& ecef) {
    arma::mat33 J;
    return ecefToLla(ecef, J);
}

// -------------------------------------------------------------------
// ECEF <-> NED  (spec:L790-791)
// -------------------------------------------------------------------

// Rotation matrix from ECEF to NED at reference point (lat, lon)
inline arma::mat33 ecefToNedRotation(double refLat, double refLon) {
    const double slat = std::sin(refLat), clat = std::cos(refLat);
    const double slon = std::sin(refLon), clon = std::cos(refLon);

    arma::mat33 R;
    R(0, 0) = -slat * clon;  R(0, 1) = -slat * slon;  R(0, 2) = clat;
    R(1, 0) = -slon;         R(1, 1) = clon;           R(1, 2) = 0.0;
    R(2, 0) = -clat * clon;  R(2, 1) = -clat * slon;  R(2, 2) = -slat;

    return R;
}

inline arma::vec3 ecefToNed(const arma::vec3& ecef, double refLat, double refLon,
                            double refAlt, arma::mat33& J) {
    arma::vec3 ecefRef = llaToEcef({refLat, refLon, refAlt});
    arma::mat33 R = ecefToNedRotation(refLat, refLon);
    J = R;  // Jacobian is the constant rotation matrix
    return R * (ecef - ecefRef);
}

inline arma::vec3 ecefToNed(const arma::vec3& ecef, double refLat, double refLon, double refAlt) {
    arma::mat33 J;
    return ecefToNed(ecef, refLat, refLon, refAlt, J);
}

inline arma::vec3 nedToEcef(const arma::vec3& ned, double refLat, double refLon,
                            double refAlt, arma::mat33& J) {
    arma::vec3 ecefRef = llaToEcef({refLat, refLon, refAlt});
    arma::mat33 R = ecefToNedRotation(refLat, refLon);
    J = R.t();  // Jacobian is R^T
    return R.t() * ned + ecefRef;
}

inline arma::vec3 nedToEcef(const arma::vec3& ned, double refLat, double refLon, double refAlt) {
    arma::mat33 J;
    return nedToEcef(ned, refLat, refLon, refAlt, J);
}

// -------------------------------------------------------------------
// NED <-> ENU  (spec:L793-794)
// -------------------------------------------------------------------

// Simple axis swap: ENU = [NED.y, NED.x, -NED.z]
inline arma::vec3 nedToEnu(const arma::vec3& ned, arma::mat33& J) {
    J = {{0, 1, 0}, {1, 0, 0}, {0, 0, -1}};
    return {ned(1), ned(0), -ned(2)};
}

inline arma::vec3 nedToEnu(const arma::vec3& ned) {
    arma::mat33 J;
    return nedToEnu(ned, J);
}

inline arma::vec3 enuToNed(const arma::vec3& enu, arma::mat33& J) {
    // Same swap matrix (self-inverse)
    J = {{0, 1, 0}, {1, 0, 0}, {0, 0, -1}};
    return {enu(1), enu(0), -enu(2)};
}

inline arma::vec3 enuToNed(const arma::vec3& enu) {
    arma::mat33 J;
    return enuToNed(enu, J);
}

// -------------------------------------------------------------------
// NED <-> FSD  (spec:L795-796)
// -------------------------------------------------------------------

// FSD rotation: R_fsd = R_roll * R_pitch * R_heading
// Heading: rotation about z-axis (down in NED)
// Pitch: rotation about y-axis (East in NED)
// Roll: rotation about x-axis (North in NED)
// Convention: ZYX Euler angles applied as heading first, then pitch, then roll
inline arma::mat33 nedToFsdRotation(double heading, double pitch, double roll) {
    const double ch = std::cos(heading), sh = std::sin(heading);
    const double cp = std::cos(pitch),   sp = std::sin(pitch);
    const double cr = std::cos(roll),    sr = std::sin(roll);

    arma::mat33 R;
    R(0, 0) = ch * cp;
    R(0, 1) = sh * cp;
    R(0, 2) = -sp;
    R(1, 0) = ch * sp * sr - sh * cr;
    R(1, 1) = sh * sp * sr + ch * cr;
    R(1, 2) = cp * sr;
    R(2, 0) = ch * sp * cr + sh * sr;
    R(2, 1) = sh * sp * cr - ch * sr;
    R(2, 2) = cp * cr;

    return R;
}

inline arma::vec3 nedToFsd(const arma::vec3& ned, double heading, double pitch,
                           double roll, arma::mat33& J) {
    arma::mat33 R = nedToFsdRotation(heading, pitch, roll);
    J = R;  // Jacobian w.r.t. position is the rotation matrix
    return R * ned;
}

inline arma::vec3 nedToFsd(const arma::vec3& ned, double heading, double pitch, double roll) {
    arma::mat33 J;
    return nedToFsd(ned, heading, pitch, roll, J);
}

inline arma::vec3 fsdToNed(const arma::vec3& fsd, double heading, double pitch,
                           double roll, arma::mat33& J) {
    arma::mat33 R = nedToFsdRotation(heading, pitch, roll);
    J = R.t();
    return R.t() * fsd;
}

inline arma::vec3 fsdToNed(const arma::vec3& fsd, double heading, double pitch, double roll) {
    arma::mat33 J;
    return fsdToNed(fsd, heading, pitch, roll, J);
}

// -------------------------------------------------------------------
// FSD <-> Sensor  (spec:L798-799)
// -------------------------------------------------------------------

// Sensor frame is related to FSD by fixed mounting angles (same rotation structure)
inline arma::vec3 fsdToSensor(const arma::vec3& fsd, double azBias, double elBias,
                              double rollBias, arma::mat33& J) {
    arma::mat33 R = nedToFsdRotation(azBias, elBias, rollBias);
    J = R;
    return R * fsd;
}

inline arma::vec3 fsdToSensor(const arma::vec3& fsd, double azBias, double elBias, double rollBias) {
    arma::mat33 J;
    return fsdToSensor(fsd, azBias, elBias, rollBias, J);
}

inline arma::vec3 sensorToFsd(const arma::vec3& sensor, double azBias, double elBias,
                              double rollBias, arma::mat33& J) {
    arma::mat33 R = nedToFsdRotation(azBias, elBias, rollBias);
    J = R.t();
    return R.t() * sensor;
}

inline arma::vec3 sensorToFsd(const arma::vec3& sensor, double azBias, double elBias, double rollBias) {
    arma::mat33 J;
    return sensorToFsd(sensor, azBias, elBias, rollBias, J);
}

}  // namespace stt

#endif  // STT_FRAMES_TRANSFORMS_HPP
```

- [ ] **Step 5: Run test to verify it passes**

Run: `cd build && cmake .. && cmake --build . --target test_transforms && ctest -R test_transforms -V`
Expected: All tests PASS

- [ ] **Step 6: Commit**

```bash
git add include/stt/frames/transforms.hpp tests/unit/test_transforms.cpp tests/CMakeLists.txt
git commit -m "feat: add coordinate transforms with analytic Jacobians (WGS-84)"
```

---

## Task 5: State Traits Infrastructure

**Files:**
- Create: `include/stt/models/motion/state_traits.hpp`

`state_traits<MotionModel>` is a compile-time trait struct that bridges motion models and measurement models (spec:L104-117). This task creates the base template; each motion model will specialize it when implemented.

- [ ] **Step 1: Write state_traits base template**

```cpp
// include/stt/models/motion/state_traits.hpp
#ifndef STT_MODELS_MOTION_STATE_TRAITS_HPP
#define STT_MODELS_MOTION_STATE_TRAITS_HPP

// state_traits<MotionModel> — compile-time trait bridging motion and measurement models.
//
// Each motion model specializes this trait with:
//   kStateDim        — total state dimension (spec:L108)
//   positionIndices() — indices of primary position triple (spec:L109)
//   velocity(x)      — extract/compute [vx, vy, vz] from state (spec:L110)
//   velocityJacobian(x) — 3×n Jacobian of velocity(x) (spec:L111)
//   kIsCartesianVelocity — true for CV/CA/Singer, false for CTRV/AngleSpaceState (spec:L112)
//   kIsAngleSpace    — true only for AngleSpaceState variants (spec:L113)
//
// Reference: spec lines 104-117

#include <armadillo>
#include <array>
#include <type_traits>

namespace stt {

// Primary template — intentionally incomplete.
// Each motion model must provide a specialization.
template <typename MotionModel>
struct state_traits;

// Helper type trait to detect if a motion model is IMM
template <typename T>
struct is_imm : std::false_type {};

}  // namespace stt

#endif  // STT_MODELS_MOTION_STATE_TRAITS_HPP
```

- [ ] **Step 2: Verify it compiles**

Run: `echo '#include <stt/models/motion/state_traits.hpp>
int main() {}' > /tmp/test_st.cpp && cd build && g++ -std=c++11 -I../include /tmp/test_st.cpp -o /dev/null`
Expected: Compiles successfully

- [ ] **Step 3: Commit**

```bash
git add include/stt/models/motion/state_traits.hpp
git commit -m "feat: add state_traits base template for motion-measurement model bridging"
```

---

## Task 6: Platform Types

**Files:**
- Create: `include/stt/platform/none_platform.hpp`
- Create: `include/stt/platform/truth_platform.hpp`
- Create: `include/stt/platform/augmented_state.hpp`
- Create: `include/stt/platform/considered_state.hpp`
- Create: `include/stt/platform/covariance_platform.hpp`

Platform policy is the optional third template parameter on the filter (spec:L45-47). `TruthPlatform` carries exact sensor position + velocity (spec:L203-204). `CovariancePlatform` carries uncertain sensor position (spec:L207-211). `AugmentedState<N>` and `ConsideredState<N>` are template tags. `NonePlatform` is the default (spec:L45).

- [ ] **Step 1: Write NonePlatform**

```cpp
// include/stt/platform/none_platform.hpp
#ifndef STT_PLATFORM_NONE_PLATFORM_HPP
#define STT_PLATFORM_NONE_PLATFORM_HPP

// NonePlatform — default platform policy tag.
// When used, platform type is determined at the call site (spec:L45).

namespace stt {

struct NonePlatform {};

}  // namespace stt

#endif  // STT_PLATFORM_NONE_PLATFORM_HPP
```

- [ ] **Step 2: Write TruthPlatform**

```cpp
// include/stt/platform/truth_platform.hpp
#ifndef STT_PLATFORM_TRUTH_PLATFORM_HPP
#define STT_PLATFORM_TRUTH_PLATFORM_HPP

// TruthPlatform — sensor position known exactly (spec:L203-204).
// Carries position and velocity. Velocity defaults to zero (stationary sensor).

#include <armadillo>

namespace stt {

struct TruthPlatform {
    arma::vec3 position;
    arma::vec3 velocity;

    // Platform heading/pitch/roll for FSD/Sensor frame measurement models
    double heading = 0.0;
    double pitch = 0.0;
    double roll = 0.0;

    // Sensor mounting angles for Sensor frame
    double azBias = 0.0;
    double elBias = 0.0;
    double rollBias = 0.0;

    TruthPlatform()
        : position(arma::zeros<arma::vec>(3))
        , velocity(arma::zeros<arma::vec>(3)) {}

    explicit TruthPlatform(const arma::vec3& pos)
        : position(pos)
        , velocity(arma::zeros<arma::vec>(3)) {}

    TruthPlatform(const arma::vec3& pos, const arma::vec3& vel)
        : position(pos)
        , velocity(vel) {}
};

}  // namespace stt

#endif  // STT_PLATFORM_TRUTH_PLATFORM_HPP
```

- [ ] **Step 3: Write AugmentedState tag**

```cpp
// include/stt/platform/augmented_state.hpp
#ifndef STT_PLATFORM_AUGMENTED_STATE_HPP
#define STT_PLATFORM_AUGMENTED_STATE_HPP

// AugmentedState<N> — platform policy that enlarges the state vector by N states.
// N=3: sensor position [sx, sy, sz]
// N=6: sensor position + velocity [sx, sy, sz, svx, svy, svz]
// Must be specified in the tracker template signature (spec:L45-53).

#include <type_traits>

namespace stt {

template <int N>
struct AugmentedState {
    static_assert(N == 3 || N == 6, "AugmentedState only supports N=3 (position) or N=6 (position+velocity)");
    static constexpr int kAugDim = N;
};

// Type trait to detect AugmentedState
template <typename T>
struct is_augmented_state : std::false_type {};

template <int N>
struct is_augmented_state<AugmentedState<N>> : std::true_type {};

}  // namespace stt

#endif  // STT_PLATFORM_AUGMENTED_STATE_HPP
```

- [ ] **Step 4: Write ConsideredState tag**

```cpp
// include/stt/platform/considered_state.hpp
#ifndef STT_PLATFORM_CONSIDERED_STATE_HPP
#define STT_PLATFORM_CONSIDERED_STATE_HPP

// ConsideredState<N> — platform policy for Schmidt-Kalman filter.
// Considered parameters contribute to covariance but are never estimated (spec:L293-329).
// Mutually exclusive with AugmentedState<N> (spec:L329).
// Only valid with SchmidtKF (spec:L329).

#include <type_traits>

namespace stt {

template <int N>
struct ConsideredState {
    static_assert(N > 0, "ConsideredState dimension must be positive");
    static constexpr int kConsideredDim = N;
};

// Type trait to detect ConsideredState
template <typename T>
struct is_considered_state : std::false_type {};

template <int N>
struct is_considered_state<ConsideredState<N>> : std::true_type {};

}  // namespace stt

#endif  // STT_PLATFORM_CONSIDERED_STATE_HPP
```

- [ ] **Step 5: Write CovariancePlatform shell**

```cpp
// include/stt/platform/covariance_platform.hpp
#ifndef STT_PLATFORM_COVARIANCE_PLATFORM_HPP
#define STT_PLATFORM_COVARIANCE_PLATFORM_HPP

// CovariancePlatform<Policy> — sensor position with uncertainty (spec:L207-211).
//
// Policy determines how uncertainty is handled:
//   MeasNoiseProp — propagated into R_effective (spec:L59)
//   AugmentedState<N> — enlarges state vector (spec:L45-53)
//
// Accepts 3x3 (position-only) or 6x6 (position+velocity) covariance (spec:L768).

#include <armadillo>
#include <stdexcept>

namespace stt {

// MeasNoiseProp tag — sensor uncertainty propagated into measurement noise (spec:L59)
struct MeasNoiseProp {};

template <typename Policy = MeasNoiseProp>
struct CovariancePlatform {
    arma::vec3 position;
    arma::vec3 velocity;
    arma::mat covariance;  // 3x3 or 6x6

    // Platform attitude for FSD/Sensor frames
    double heading = 0.0;
    double pitch = 0.0;
    double roll = 0.0;

    // Sensor mounting angles
    double azBias = 0.0;
    double elBias = 0.0;
    double rollBias = 0.0;

    // Single constructor accepting 3x3 or 6x6 covariance (spec:L768)
    // arma::mat33 and arma::mat overloads collapsed to avoid C++11 ambiguity
    CovariancePlatform(const arma::vec3& pos, const arma::vec3& vel, const arma::mat& cov)
        : position(pos)
        , velocity(vel)
        , covariance(cov) {
        if (cov.n_rows != 3 && cov.n_rows != 6) {
            throw std::invalid_argument(
                "CovariancePlatform covariance must be 3x3 or 6x6");
        }
        if (cov.n_rows != cov.n_cols) {
            throw std::invalid_argument(
                "CovariancePlatform covariance must be square");
        }
    }
};

}  // namespace stt

#endif  // STT_PLATFORM_COVARIANCE_PLATFORM_HPP
```

- [ ] **Step 6: Verify all platform headers compile**

Run: `echo '#include <stt/platform/none_platform.hpp>
#include <stt/platform/truth_platform.hpp>
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/platform/covariance_platform.hpp>
int main() {
    stt::NonePlatform np;
    stt::TruthPlatform tp({0,0,0});
    stt::AugmentedState<3> as3;
    stt::ConsideredState<2> cs2;
    stt::CovariancePlatform<stt::MeasNoiseProp> cp({0,0,0}, {0,0,0}, arma::eye(3,3));
    (void)np; (void)tp; (void)as3; (void)cs2; (void)cp;
}' > /tmp/test_plat.cpp && cd build && g++ -std=c++11 -I../include /tmp/test_plat.cpp -larmadillo -o /dev/null`
Expected: Compiles successfully

- [ ] **Step 7: Commit**

```bash
git add include/stt/platform/none_platform.hpp include/stt/platform/truth_platform.hpp include/stt/platform/augmented_state.hpp include/stt/platform/considered_state.hpp include/stt/platform/covariance_platform.hpp
git commit -m "feat: add platform types (TruthPlatform, CovariancePlatform, AugmentedState, ConsideredState)"
```

---

## End of Stage 1

After completing all tasks, the project should:
1. Build with CMake + CPM, linking Armadillo and Google Test
2. Have all coordinate frame tag types
3. Have full coordinate transforms with verified Jacobians
4. Have the `state_traits` infrastructure ready for motion models
5. Have all platform type shells ready for use by filters
6. Pass all unit tests for AngleWrap and transforms

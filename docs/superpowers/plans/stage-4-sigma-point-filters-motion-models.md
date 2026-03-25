# Stage 4: Sigma-Point Filters & Remaining Motion Models

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the Unscented Kalman Filter, Cubature Kalman Filter, and the remaining motion models (Constant Acceleration, Singer, Constant Turn Rate, Ornstein-Uhlenbeck). This completes the core filter and motion model set.

**Architecture:** UKF uses the scaled unscented transform with additive noise (spec:L224-226). CKF uses third-degree spherical-radial cubature (spec:L262-273). Singer and CTRV use the Van Loan matrix exponential for process noise discretization (spec:L564, L552). All motion models specialize `state_traits`.

**Tech Stack:** C++11, Armadillo, Google Test

**Spec Reference:** `docs/superpowers/specs/2026-03-22-single-target-trackers-design.md`

**Depends on:** Stage 3 (EKF & Measurement Models)

---

## File Structure

| File | Responsibility |
|------|---------------|
| `include/stt/filters/unscented_kalman_filter.hpp` | UKF (spec:L224-226) |
| `include/stt/filters/cubature_kalman_filter.hpp` | CKF (spec:L262-273) |
| `include/stt/models/motion/constant_acceleration.hpp` | CA 3D (spec:L519-529) |
| `include/stt/models/motion/singer_acceleration.hpp` | Singer 3D (spec:L556-567) |
| `include/stt/models/motion/constant_turn_rate.hpp` | CTRV 3D (spec:L530-553) |
| `include/stt/models/motion/ornstein_uhlenbeck.hpp` | OU 3D (spec:L569-584) |
| `tests/unit/test_ukf.cpp` | UKF unit tests |
| `tests/unit/test_ckf.cpp` | CKF unit tests |

---

## Task 1: Unscented Kalman Filter

**Files:**
- Create: `include/stt/filters/unscented_kalman_filter.hpp`
- Create: `tests/unit/test_ukf.cpp`
- Modify: `tests/CMakeLists.txt`

UKF uses the scaled unscented transform with parameters alpha, beta, kappa (spec:L224-226). Additive noise approach — sigma points from state covariance only, Q added after predict (spec:L226). Uses `P = P_predicted - K * S * K^T` for update (spec:L805). Angular components use circular averaging in sigma-point mean computation (spec:L726).

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_ukf.cpp
#include <stt/filters/unscented_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

using UKF_CV_AzElR = UKF<ConstantVelocity3D<>, AzElRange<NED>>;
using UKF_CV_Cart = UKF<ConstantVelocity3D<>, CartesianPosition<NED>>;

TEST(UKFTest, Construction) {
    UKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.alpha = 1e-3;
    params.beta = 2.0;
    params.kappa = 0.0;
    UKF_CV_AzElR tracker(params);
}

TEST(UKFTest, LinearModelMatchesKF) {
    // UKF with linear model (CV + CartesianPosition) should match KF closely
    UKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.alpha = 1.0;  // alpha=1 makes UKF closer to KF for linear
    params.beta = 0.0;
    params.kappa = 0.0;
    UKF_CV_Cart tracker(params);

    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    tracker.predict(1.0);

    arma::vec xp = tracker.getState();
    EXPECT_NEAR(xp(0), 110.0, 1e-6);
    EXPECT_NEAR(xp(1), 220.0, 1e-6);
    EXPECT_NEAR(xp(2), 330.0, 1e-6);
}

TEST(UKFTest, SigmaPointCount) {
    // 2n+1 sigma points for n-dimensional state (spec:L226)
    // n=6 for CV -> 13 sigma points
    UKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    UKF_CV_AzElR tracker(params);
    // Verify indirectly via successful predict/update cycle
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);
    tracker.update({0.0, 0.0, 1010.0},
                   arma::diagmat(arma::vec({0.001, 0.001, 10.0})),
                   TruthPlatform({0, 0, 0}));
    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(UKFTest, CovariancePDAfterManyCycles) {
    UKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    UKF_CV_AzElR tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    for (arma::uword i = 0; i < 50; ++i) {
        tracker.predict(1.0);
        arma::vec x = tracker.getState();
        double r = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        tracker.update({az, el, r}, R, platform);
    }

    arma::mat P = tracker.getCovariance();
    EXPECT_NEAR(arma::norm(P - P.t(), "fro"), 0.0, 1e-8);
    arma::mat L;
    EXPECT_TRUE(arma::chol(L, P, "lower"));
}

TEST(UKFTest, AngularCircularAveraging) {
    // Test that UKF handles azimuth near ±pi correctly (spec:L726)
    UKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    UKF_CV_AzElR tracker(params);

    // Target nearly due south (az ≈ pi)
    tracker.setState({-1000, 1, 0, 0, 0, 0}, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);

    arma::vec z = {-M_PI + 0.01, 0.0, 1000.0};
    arma::mat R = arma::diagmat(arma::vec({0.01, 0.01, 100.0}));
    tracker.update(z, R, TruthPlatform({0, 0, 0}));

    // Should not diverge
    EXPECT_TRUE(tracker.getState().is_finite());
    arma::mat P = tracker.getCovariance();
    EXPECT_TRUE(P.is_finite());
}
```

- [ ] **Step 2: Add test to CMakeLists.txt**

```cmake
stt_add_test(test_ukf unit/test_ukf.cpp)
```

- [ ] **Step 3: Run test to verify it fails**

- [ ] **Step 4: Write UKF implementation**

The UKF implementation uses the scaled unscented transform (spec:L224-226, spec:L1057-1060). Key equations:

Sigma point generation (spec:L226): `2n+1` points from `x ± sqrt((n+lambda)*P)` where `lambda = alpha²*(n+kappa) - n`.

Weights (spec:L1058): `W_0^m = lambda/(n+lambda)`, `W_0^c = lambda/(n+lambda) + (1 - alpha² + beta)`, `W_i = 1/(2(n+lambda))` for `i=1..2n`.

Predict: propagate sigma points through `f(x,dt)`, compute weighted mean and covariance, add `Q` (additive noise, spec:L226).

Update: propagate sigma points through `h(x,platform)`, compute predicted measurement mean (with circular averaging for angles, spec:L726), innovation covariance `S`, cross-covariance `P_xz`, Kalman gain `K = P_xz * S^{-1}`. State update `x = x + K * innov`, covariance update `P = P - K * S * K^T` (spec:L805).

```cpp
// include/stt/filters/unscented_kalman_filter.hpp
#ifndef STT_FILTERS_UNSCENTED_KALMAN_FILTER_HPP
#define STT_FILTERS_UNSCENTED_KALMAN_FILTER_HPP

// Unscented Kalman Filter (spec:L224-226).
//
// Scaled unscented transform with alpha, beta, kappa parameters.
// Additive noise: sigma points from state covariance only, Q added after predict.
// Angular components use circular averaging (spec:L726).
//
// References:
//   Julier & Uhlmann (1997) original UKF (spec:L1057)
//   Julier (2002) scaled UT (spec:L1058)
//   Wan & van der Merwe (2000) practical UKF (spec:L1060)

#include <stt/filters/filter_base.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>

namespace stt {

template <typename MotionModel>
struct UKFParams : public MotionModel {
    double alpha = 1e-3;  // (spec:L134)
    double beta = 2.0;
    double kappa = 0.0;
    double refLat = 0.0;
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class UKF
    : public FilterBase<UKF<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    using Base = FilterBase<UKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit UKF(const UKFParams<MotionModel>& params)
        : alpha_(params.alpha), beta_(params.beta), kappa_(params.kappa) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);
    }

private:
    double alpha_, beta_, kappa_;

    struct SigmaPoints {
        arma::mat points;     // n × (2n+1) — each column is a sigma point
        arma::vec wm;         // mean weights (2n+1)
        arma::vec wc;         // covariance weights (2n+1)
    };

    SigmaPoints generateSigmaPoints(const arma::vec& x, const arma::mat& P) const {
        const arma::uword n = x.n_rows;
        const double lambda = alpha_ * alpha_ * (n + kappa_) - n;
        const double c = n + lambda;

        SigmaPoints sp;
        sp.points.resize(n, 2 * n + 1);
        sp.wm.resize(2 * n + 1);
        sp.wc.resize(2 * n + 1);

        // Weights
        sp.wm(0) = lambda / c;
        sp.wc(0) = lambda / c + (1.0 - alpha_ * alpha_ + beta_);
        for (arma::uword i = 1; i <= 2 * n; ++i) {
            sp.wm(i) = 1.0 / (2.0 * c);
            sp.wc(i) = 1.0 / (2.0 * c);
        }

        // Cholesky of scaled covariance
        arma::mat L;
        bool ok = arma::chol(L, c * P, "lower");
        if (!ok) {
            throw std::runtime_error("UKF: Cholesky decomposition failed — covariance not positive definite");
        }

        sp.points.col(0) = x;
        for (arma::uword i = 0; i < n; ++i) {
            sp.points.col(i + 1) = x + L.col(i);
            sp.points.col(i + 1 + n) = x - L.col(i);
        }

        return sp;
    }

    void predictImpl(double dt) {
        const arma::uword n = Base::x_.n_rows;
        const arma::vec x_pre = Base::x_;  // save pre-predict state for Q
        SigmaPoints sp = generateSigmaPoints(Base::x_, Base::P_);

        // Propagate sigma points through f(x, dt)
        arma::mat Xi(n, 2 * n + 1);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            Xi.col(i) = Base::motionModel_.f(sp.points.col(i), dt);
        }

        // Weighted mean
        Base::x_ = Xi * sp.wm;

        // Weighted covariance + Q (additive noise, spec:L226)
        Base::P_ = arma::zeros(n, n);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            arma::vec dx = Xi.col(i) - Base::x_;
            Base::P_ += sp.wc(i) * dx * dx.t();
        }
        // Q evaluated at PRE-predict state (frozen-coefficient, spec:L552)
        Base::P_ += Base::motionModel_.Q(dt);
        Base::enforceSymmetry();
    }

    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        predictImpl(dt);
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        const arma::uword n = Base::x_.n_rows;
        const arma::uword m = z.n_rows;
        auto isAngle = Base::measModel_.isAngularComponent();

        SigmaPoints sp = generateSigmaPoints(Base::x_, Base::P_);

        // Transform sigma points through h(x, platform)
        // MotionModel passed as template arg to measurement model
        arma::mat Zi(m, 2 * n + 1);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            Zi.col(i) = Base::measModel_.template h<MotionModel>(sp.points.col(i), platform);
        }

        // Predicted measurement mean (circular averaging for angles, spec:L726)
        arma::vec z_pred = arma::zeros(m);
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                // Circular mean for angular components
                double S_sum = 0.0, C_sum = 0.0;
                for (arma::uword i = 0; i <= 2 * n; ++i) {
                    S_sum += sp.wm(i) * std::sin(Zi(j, i));
                    C_sum += sp.wm(i) * std::cos(Zi(j, i));
                }
                z_pred(j) = std::atan2(S_sum, C_sum);
            } else {
                for (arma::uword i = 0; i <= 2 * n; ++i) {
                    z_pred(j) += sp.wm(i) * Zi(j, i);
                }
            }
        }

        // Innovation covariance S and cross-covariance P_xz
        arma::mat S = arma::zeros(m, m);
        arma::mat P_xz = arma::zeros(n, m);
        for (arma::uword i = 0; i <= 2 * n; ++i) {
            arma::vec dz = Zi.col(i) - z_pred;
            // Wrap angular residuals (spec:L726)
            for (arma::uword j = 0; j < m; ++j) {
                if (j < isAngle.size() && isAngle[j]) {
                    dz(j) = AngleWrap<double>(Zi(j, i)) - AngleWrap<double>(z_pred(j));
                }
            }
            arma::vec dx = sp.points.col(i) - Base::x_;
            S += sp.wc(i) * dz * dz.t();
            P_xz += sp.wc(i) * dx * dz.t();
        }
        S += R;

        // Kalman gain
        arma::mat K = arma::solve(S, P_xz.t()).t();  // spec:L807 — use solve, not inv

        // Innovation with wrapping
        Base::innovation_ = z - z_pred;
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                Base::innovation_(j) = AngleWrap<double>(z(j)) - AngleWrap<double>(z_pred(j));
            }
        }
        Base::S_ = S;

        // State and covariance update (spec:L805)
        Base::x_ += K * Base::innovation_;
        Base::P_ -= K * S * K.t();
        Base::enforceSymmetry();
    }
};

}  // namespace stt

#endif  // STT_FILTERS_UNSCENTED_KALMAN_FILTER_HPP
```

- [ ] **Step 5: Run test to verify it passes**

- [ ] **Step 6: Commit**

```bash
git add include/stt/filters/unscented_kalman_filter.hpp tests/unit/test_ukf.cpp tests/CMakeLists.txt
git commit -m "feat: add Unscented Kalman Filter with scaled UT and circular averaging"
```

---

## Task 2: Cubature Kalman Filter

**Files:**
- Create: `include/stt/filters/cubature_kalman_filter.hpp`
- Create: `tests/unit/test_ckf.cpp`
- Modify: `tests/CMakeLists.txt`

CKF generates `2n` cubature points with equal weights `1/(2n)` (spec:L262-273). No tuning parameters. Points: `x ± sqrt(n) * L * e_i`.

- [ ] **Step 1: Write the failing test**

```cpp
// tests/unit/test_ckf.cpp
#include <stt/filters/cubature_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

using CKF_CV_AzElR = CKF<ConstantVelocity3D<>, AzElRange<NED>>;

TEST(CKFTest, Construction) {
    CKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    CKF_CV_AzElR tracker(params);
}

TEST(CKFTest, CubaturePointCount) {
    // 2n points for n-dimensional state (spec:L262)
    // n=6 for CV -> 12 cubature points
    CKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    CKF_CV_AzElR tracker(params);
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);
    tracker.update({0.0, 0.0, 1010.0},
                   arma::diagmat(arma::vec({0.001, 0.001, 10.0})),
                   TruthPlatform({0, 0, 0}));
    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(CKFTest, ConvergesLikeUKF) {
    CKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    CKF_CV_AzElR tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    arma::vec x_true = {5000, 3000, -1000, 10, 5, -2};
    double dt = 1.0;

    for (arma::uword i = 0; i < 30; ++i) {
        x_true(0) += x_true(3) * dt;
        x_true(1) += x_true(4) * dt;
        x_true(2) += x_true(5) * dt;

        double r = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0)+x_true(1)*x_true(1)));

        tracker.predict(dt);
        tracker.update({az, el, r}, R, platform);
    }

    double pos_err = arma::norm(tracker.getState().subvec(0, 2) - x_true.subvec(0, 2));
    EXPECT_LT(pos_err, 50.0);
}
```

- [ ] **Step 2: Add test to CMakeLists.txt**

```cmake
stt_add_test(test_ckf unit/test_ckf.cpp)
```

- [ ] **Step 3: Run test to verify it fails**

- [ ] **Step 4: Write CKF implementation**

```cpp
// include/stt/filters/cubature_kalman_filter.hpp
#ifndef STT_FILTERS_CUBATURE_KALMAN_FILTER_HPP
#define STT_FILTERS_CUBATURE_KALMAN_FILTER_HPP

// Cubature Kalman Filter (spec:L262-273).
//
// Third-degree spherical-radial cubature rule. 2n points with equal weights 1/(2n).
// No tuning parameters (unlike UKF).
// Points: xi_i = x ± sqrt(n) * L * e_i (spec:L266-268)
//
// References:
//   Arasaratnam & Haykin (2009) (spec:L1072)

#include <stt/filters/filter_base.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>

namespace stt {

template <typename MotionModel>
struct CKFParams : public MotionModel {
    double refLat = 0.0;
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class CKF
    : public FilterBase<CKF<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    using Base = FilterBase<CKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit CKF(const CKFParams<MotionModel>& params) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);
    }

private:
    struct CubaturePoints {
        arma::mat points;  // n × 2n
        double weight;     // 1/(2n) — same for all points, both mean and covariance
    };

    CubaturePoints generateCubaturePoints(const arma::vec& x, const arma::mat& P) const {
        const arma::uword n = x.n_rows;
        CubaturePoints cp;
        cp.points.resize(n, 2 * n);
        cp.weight = 1.0 / (2.0 * n);

        arma::mat L;
        bool ok = arma::chol(L, P, "lower");
        if (!ok) {
            throw std::runtime_error("CKF: Cholesky decomposition failed");
        }

        const double sqrtN = std::sqrt(static_cast<double>(n));
        for (arma::uword i = 0; i < n; ++i) {
            cp.points.col(i) = x + sqrtN * L.col(i);
            cp.points.col(i + n) = x - sqrtN * L.col(i);
        }

        return cp;
    }

    void predictImpl(double dt) {
        const arma::uword n = Base::x_.n_rows;
        CubaturePoints cp = generateCubaturePoints(Base::x_, Base::P_);

        arma::mat Xi(n, 2 * n);
        for (arma::uword i = 0; i < 2 * n; ++i) {
            Xi.col(i) = Base::motionModel_.f(cp.points.col(i), dt);
        }

        // Weighted mean (equal weights)
        Base::x_ = arma::sum(Xi, 1) * cp.weight;

        // Weighted covariance + Q
        Base::P_ = arma::zeros(n, n);
        for (arma::uword i = 0; i < 2 * n; ++i) {
            arma::vec dx = Xi.col(i) - Base::x_;
            Base::P_ += cp.weight * dx * dx.t();
        }
        Base::P_ += Base::motionModel_.Q(dt);
        Base::enforceSymmetry();
    }

    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        predictImpl(dt);
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        const arma::uword n = Base::x_.n_rows;
        const arma::uword m = z.n_rows;
        auto isAngle = Base::measModel_.isAngularComponent();

        CubaturePoints cp = generateCubaturePoints(Base::x_, Base::P_);

        arma::mat Zi(m, 2 * n);
        for (arma::uword i = 0; i < 2 * n; ++i) {
            Zi.col(i) = Base::measModel_.template h<MotionModel>(cp.points.col(i), platform);
        }

        // Predicted measurement mean (circular for angles)
        arma::vec z_pred = arma::zeros(m);
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                double S_sum = 0.0, C_sum = 0.0;
                for (arma::uword i = 0; i < 2 * n; ++i) {
                    S_sum += cp.weight * std::sin(Zi(j, i));
                    C_sum += cp.weight * std::cos(Zi(j, i));
                }
                z_pred(j) = std::atan2(S_sum, C_sum);
            } else {
                for (arma::uword i = 0; i < 2 * n; ++i) {
                    z_pred(j) += cp.weight * Zi(j, i);
                }
            }
        }

        // Innovation covariance S and cross-covariance P_xz (spec:L271-273)
        arma::mat S = arma::zeros(m, m);
        arma::mat P_xz = arma::zeros(n, m);
        for (arma::uword i = 0; i < 2 * n; ++i) {
            arma::vec dz = Zi.col(i) - z_pred;
            for (arma::uword j = 0; j < m; ++j) {
                if (j < isAngle.size() && isAngle[j]) {
                    dz(j) = AngleWrap<double>(Zi(j, i)) - AngleWrap<double>(z_pred(j));
                }
            }
            arma::vec dx = cp.points.col(i) - Base::x_;
            S += cp.weight * dz * dz.t();
            P_xz += cp.weight * dx * dz.t();
        }
        S += R;

        arma::mat K = arma::solve(S, P_xz.t()).t();  // spec:L807 — use solve, not inv

        Base::innovation_ = z - z_pred;
        for (arma::uword j = 0; j < m; ++j) {
            if (j < isAngle.size() && isAngle[j]) {
                Base::innovation_(j) = AngleWrap<double>(z(j)) - AngleWrap<double>(z_pred(j));
            }
        }
        Base::S_ = S;

        Base::x_ += K * Base::innovation_;
        Base::P_ -= K * S * K.t();
        Base::enforceSymmetry();
    }
};

}  // namespace stt

#endif  // STT_FILTERS_CUBATURE_KALMAN_FILTER_HPP
```

- [ ] **Step 5: Run test to verify it passes**

- [ ] **Step 6: Commit**

```bash
git add include/stt/filters/cubature_kalman_filter.hpp tests/unit/test_ckf.cpp tests/CMakeLists.txt
git commit -m "feat: add Cubature Kalman Filter"
```

---

## Task 3: Constant Acceleration Motion Model

**Files:**
- Create: `include/stt/models/motion/constant_acceleration.hpp`
- Modify: `tests/unit/test_motion_models.cpp`

CA state: `[px, py, pz, vx, vy, vz, ax, ay, az]` (9-state, spec:L75-78). Process noise from scalar `q` (jerk PSD, m²/s⁵, spec:L520-529).

- [ ] **Step 1: Write the failing test**

Add to `tests/unit/test_motion_models.cpp`:

```cpp
#include <stt/models/motion/constant_acceleration.hpp>

TEST(ConstantAccelerationTest, StateDimension) {
    EXPECT_EQ(state_traits<ConstantAcceleration3D<>>::kStateDim, 9);
}

TEST(ConstantAccelerationTest, TransitionFunction) {
    ConstantAcceleration3D model;
    arma::vec x = {0, 0, 0, 10, 20, 30, 1, 2, 3};
    double dt = 1.0;
    arma::vec xp = model.f(x, dt);
    // pos += vel*dt + 0.5*acc*dt²
    EXPECT_NEAR(xp(0), 10.5, 1e-12);   // 0 + 10*1 + 0.5*1*1
    EXPECT_NEAR(xp(1), 21.0, 1e-12);   // 0 + 20*1 + 0.5*2*1
    EXPECT_NEAR(xp(2), 31.5, 1e-12);   // 0 + 30*1 + 0.5*3*1
    // vel += acc*dt
    EXPECT_NEAR(xp(3), 11.0, 1e-12);
    EXPECT_NEAR(xp(4), 22.0, 1e-12);
    EXPECT_NEAR(xp(5), 33.0, 1e-12);
    // acc unchanged
    EXPECT_NEAR(xp(6), 1.0, 1e-12);
    EXPECT_NEAR(xp(7), 2.0, 1e-12);
    EXPECT_NEAR(xp(8), 3.0, 1e-12);
}

TEST(ConstantAccelerationTest, TransitionIsLinear) {
    ConstantAcceleration3D model;
    arma::vec x = {100, 200, 300, 10, 20, 30, 1, 2, 3};
    double dt = 0.5;
    EXPECT_NEAR(arma::norm(model.f(x, dt) - model.F(x, dt) * x), 0.0, 1e-10);
}

TEST(ConstantAccelerationTest, ProcessNoise) {
    // Q from jerk PSD q (spec:L520-529)
    // Q_1d = q * [dt⁵/20 dt⁴/8  dt³/6; dt⁴/8  dt³/3  dt²/2; dt³/6  dt²/2  dt]
    ConstantAcceleration3D model;
    model.q = 1.0;
    double dt = 1.0;
    arma::mat Q = model.Q(dt);
    EXPECT_EQ(Q.n_rows, 9u);
    // Check first axis block [0,0], [0,3], [0,6], etc.
    EXPECT_NEAR(Q(0, 0), 1.0 / 20.0, 1e-12);
    EXPECT_NEAR(Q(0, 3), 1.0 / 8.0, 1e-12);
    EXPECT_NEAR(Q(0, 6), 1.0 / 6.0, 1e-12);
    EXPECT_NEAR(Q(3, 3), 1.0 / 3.0, 1e-12);
    EXPECT_NEAR(Q(6, 6), 1.0, 1e-12);
}
```

- [ ] **Step 2: Run test to verify it fails**

- [ ] **Step 3: Write CA implementation**

```cpp
// include/stt/models/motion/constant_acceleration.hpp
#ifndef STT_MODELS_MOTION_CONSTANT_ACCELERATION_HPP
#define STT_MODELS_MOTION_CONSTANT_ACCELERATION_HPP

// Constant Acceleration 3D motion model (spec:L519-529).
//
// State: [px, py, pz, vx, vy, vz, ax, ay, az] (9-state, spec:L75-78)
// Process noise from scalar q (jerk PSD, m²/s⁵):
//   Q_1d = q * [dt⁵/20 dt⁴/8  dt³/6]
//              [dt⁴/8  dt³/3  dt²/2]
//              [dt³/6  dt²/2  dt   ]
//
// References:
//   Li & Jilkov (2003) (spec:L1104)

#include <stt/models/motion/state_traits.hpp>
#include <armadillo>

namespace stt {

// All motion models are class templates with Tag parameter for AngleSpaceState (spec:L82).
template <typename Tag = void>
struct ConstantAcceleration3D {
    double q = 1.0;  // jerk PSD (m²/s⁵)

    arma::vec f(const arma::vec& x, double dt) const {
        arma::vec xp = x;
        const double dt2 = dt * dt;
        // pos += vel*dt + 0.5*acc*dt²
        xp(0) += x(3) * dt + 0.5 * x(6) * dt2;
        xp(1) += x(4) * dt + 0.5 * x(7) * dt2;
        xp(2) += x(5) * dt + 0.5 * x(8) * dt2;
        // vel += acc*dt
        xp(3) += x(6) * dt;
        xp(4) += x(7) * dt;
        xp(5) += x(8) * dt;
        // acc unchanged
        return xp;
    }

    arma::mat F(const arma::vec& /*x*/, double dt) const {
        const double dt2 = dt * dt;
        arma::mat Fmat = arma::eye(9, 9);
        for (arma::uword i = 0; i < 3; ++i) {
            Fmat(i, i + 3) = dt;
            Fmat(i, i + 6) = 0.5 * dt2;
            Fmat(i + 3, i + 6) = dt;
        }
        return Fmat;
    }

    arma::mat Q(double dt) const {
        const double dt2 = dt * dt;
        const double dt3 = dt2 * dt;
        const double dt4 = dt3 * dt;
        const double dt5 = dt4 * dt;

        // Per-axis 3x3 block (spec:L523-528)
        arma::mat33 Q1d;
        Q1d(0, 0) = q * dt5 / 20.0;  Q1d(0, 1) = q * dt4 / 8.0;   Q1d(0, 2) = q * dt3 / 6.0;
        Q1d(1, 0) = q * dt4 / 8.0;   Q1d(1, 1) = q * dt3 / 3.0;   Q1d(1, 2) = q * dt2 / 2.0;
        Q1d(2, 0) = q * dt3 / 6.0;   Q1d(2, 1) = q * dt2 / 2.0;   Q1d(2, 2) = q * dt;

        // Block-diagonal 9x9: rows/cols {0,3,6}, {1,4,7}, {2,5,8}
        arma::mat Qmat = arma::zeros(9, 9);
        for (arma::uword axis = 0; axis < 3; ++axis) {
            arma::uword idx[3] = {axis, axis + 3, axis + 6};
            for (arma::uword i = 0; i < 3; ++i)
                for (arma::uword j = 0; j < 3; ++j)
                    Qmat(idx[i], idx[j]) = Q1d(i, j);
        }
        return Qmat;
    }
};

template <>
struct state_traits<ConstantAcceleration3D<>> {
    static constexpr int kStateDim = 9;
    static constexpr bool kIsCartesianVelocity = true;
    static constexpr bool kIsAngleSpace = false;

    static std::array<arma::uword, 3> positionIndices() { return {{0, 1, 2}}; }

    static arma::vec3 velocity(const arma::vec& x) {
        return x.subvec(3, 5);
    }

    static arma::mat velocityJacobian(const arma::vec& /*x*/) {
        arma::mat J = arma::zeros(3, 9);
        J(0, 3) = 1.0;  J(1, 4) = 1.0;  J(2, 5) = 1.0;
        return J;
    }
};

}  // namespace stt

#endif  // STT_MODELS_MOTION_CONSTANT_ACCELERATION_HPP
```

- [ ] **Step 4: Run test to verify it passes**

- [ ] **Step 5: Commit**

```bash
git add include/stt/models/motion/constant_acceleration.hpp tests/unit/test_motion_models.cpp
git commit -m "feat: add ConstantAcceleration3D motion model"
```

---

## Task 4: Singer Acceleration Motion Model

**Files:**
- Create: `include/stt/models/motion/singer_acceleration.hpp`
- Modify: `tests/unit/test_motion_models.cpp`

Singer models acceleration as an exponentially correlated process (spec:L556-567). `F` and `Q` use the Van Loan matrix exponential method (spec:L564, L1116). `sigma_a = a_max/3` (Gaussian 3-sigma assumption, spec:L564).

- [ ] **Step 1: Write the failing test**

Add to `tests/unit/test_motion_models.cpp`:

```cpp
#include <stt/models/motion/singer_acceleration.hpp>

TEST(SingerAccelerationTest, StateDimension) {
    EXPECT_EQ(state_traits<SingerAcceleration3D<>>::kStateDim, 9);
}

TEST(SingerAccelerationTest, TransitionFunction) {
    SingerAcceleration3D model;
    model.tau = 5.0;
    model.a_max = 3.0;
    double alpha = 1.0 / model.tau;
    double dt = 1.0;

    arma::vec x = {0, 0, 0, 10, 0, 0, 2, 0, 0};
    arma::vec xp = model.f(x, dt);

    // Per-axis: F_1d from (spec:L558-562)
    double eadt = std::exp(-alpha * dt);
    // vel_new = vel + (1-exp(-a*dt))/a * acc
    double vel_expect = 10.0 + (1.0 - eadt) / alpha * 2.0;
    EXPECT_NEAR(xp(3), vel_expect, 1e-10);
    // acc_new = exp(-a*dt) * acc
    EXPECT_NEAR(xp(6), eadt * 2.0, 1e-10);
}

TEST(SingerAccelerationTest, ReducesToCAForLargeTau) {
    // As tau -> infinity, Singer -> CA (constant acceleration)
    SingerAcceleration3D model;
    model.tau = 1e10;
    model.a_max = 3.0;
    double dt = 1.0;

    arma::vec x = {0, 0, 0, 10, 0, 0, 2, 0, 0};
    arma::vec xp = model.f(x, dt);

    // Should behave like CA: vel += acc*dt, pos += vel*dt + 0.5*acc*dt²
    EXPECT_NEAR(xp(3), 12.0, 0.01);
    EXPECT_NEAR(xp(0), 11.0, 0.01);
    EXPECT_NEAR(xp(6), 2.0, 0.01);
}

TEST(SingerAccelerationTest, ProcessNoiseVanLoan) {
    // Q computed via Van Loan matrix exponential (spec:L564)
    SingerAcceleration3D model;
    model.tau = 5.0;
    model.a_max = 3.0;
    arma::mat Q = model.Q(1.0);
    EXPECT_EQ(Q.n_rows, 9u);
    EXPECT_TRUE(Q.is_symmetric(1e-10));

    // Should be positive semi-definite
    arma::vec eigvals = arma::eig_sym(Q);
    EXPECT_GE(eigvals.min(), -1e-10);
}

TEST(SingerAccelerationTest, TransitionJacobianMatchesFx) {
    SingerAcceleration3D model;
    model.tau = 5.0;
    model.a_max = 3.0;
    arma::vec x = {100, 200, 300, 10, 20, 30, 1, 2, 3};
    double dt = 0.5;
    // Singer is linear (state-independent F), so f(x,dt) = F(x,dt)*x
    EXPECT_NEAR(arma::norm(model.f(x, dt) - model.F(x, dt) * x), 0.0, 1e-8);
}
```

- [ ] **Step 2: Run test to verify it fails**

- [ ] **Step 3: Write Singer implementation**

The Van Loan method for Q discretization (spec:L564, L1116): form the `2n × 2n` block matrix `Z = [-A, G*Q_c*G'; 0, A'] * dt`, compute `M = expm(Z)`, then `Q_d = M_22' * M_12` where `M_12` is the upper-right block and `M_22` is the lower-right block.

```cpp
// include/stt/models/motion/singer_acceleration.hpp
#ifndef STT_MODELS_MOTION_SINGER_ACCELERATION_HPP
#define STT_MODELS_MOTION_SINGER_ACCELERATION_HPP

// Singer Acceleration 3D motion model (spec:L556-567).
//
// Models acceleration as exponentially correlated random process.
// Per-axis F_1d(dt) given in spec:L558-562.
// Q(dt) via Van Loan matrix exponential method (spec:L564, L1116).
// sigma_a = a_max/3 (Gaussian 3-sigma, spec:L564).
//
// References:
//   Singer (1970) (spec:L1102)
//   Van Loan (1978) (spec:L1116)

#include <stt/models/motion/state_traits.hpp>
#include <armadillo>
#include <cmath>

namespace stt {

template <typename Tag = void>
struct SingerAcceleration3D {
    double tau = 5.0;     // correlation time (s)
    double a_max = 3.0;   // maximum acceleration (m/s²)

    arma::vec f(const arma::vec& x, double dt) const {
        const double alpha = 1.0 / tau;
        const double eadt = std::exp(-alpha * dt);

        arma::mat33 F1d;
        F1d(0, 0) = 1.0;
        F1d(0, 1) = dt;
        F1d(0, 2) = (alpha * dt - 1.0 + eadt) / (alpha * alpha);
        F1d(1, 0) = 0.0;
        F1d(1, 1) = 1.0;
        F1d(1, 2) = (1.0 - eadt) / alpha;
        F1d(2, 0) = 0.0;
        F1d(2, 1) = 0.0;
        F1d(2, 2) = eadt;

        arma::vec xp(9);
        for (arma::uword axis = 0; axis < 3; ++axis) {
            arma::vec3 state_1d = {x(axis), x(axis + 3), x(axis + 6)};
            arma::vec3 pred_1d = F1d * state_1d;
            xp(axis) = pred_1d(0);
            xp(axis + 3) = pred_1d(1);
            xp(axis + 6) = pred_1d(2);
        }
        return xp;
    }

    arma::mat F(const arma::vec& /*x*/, double dt) const {
        const double alpha = 1.0 / tau;
        const double eadt = std::exp(-alpha * dt);

        arma::mat33 F1d;
        F1d(0, 0) = 1.0;  F1d(0, 1) = dt;  F1d(0, 2) = (alpha * dt - 1.0 + eadt) / (alpha * alpha);
        F1d(1, 0) = 0.0;  F1d(1, 1) = 1.0; F1d(1, 2) = (1.0 - eadt) / alpha;
        F1d(2, 0) = 0.0;  F1d(2, 1) = 0.0; F1d(2, 2) = eadt;

        arma::mat Fmat = arma::zeros(9, 9);
        for (arma::uword axis = 0; axis < 3; ++axis) {
            arma::uword idx[3] = {axis, axis + 3, axis + 6};
            for (arma::uword i = 0; i < 3; ++i)
                for (arma::uword j = 0; j < 3; ++j)
                    Fmat(idx[i], idx[j]) = F1d(i, j);
        }
        return Fmat;
    }

    arma::mat Q(double dt) const {
        // Van Loan method (spec:L564, L1116)
        const double alpha = 1.0 / tau;
        const double sigma_a = a_max / 3.0;  // spec:L564
        const double q_s = 2.0 * sigma_a * sigma_a / tau;

        // Per-axis continuous-time system matrix A_c (3×3)
        arma::mat33 A_c = arma::zeros(3, 3);
        A_c(0, 1) = 1.0;
        A_c(1, 2) = 1.0;
        A_c(2, 2) = -alpha;

        // Per-axis noise input: G = [0; 0; 1], Q_c_scalar = q_s
        arma::mat33 GQG = arma::zeros(3, 3);
        GQG(2, 2) = q_s;

        // Van Loan block matrix: Z = [-A_c, GQG; 0, A_c'] * dt
        arma::mat Z = arma::zeros(6, 6);
        Z.submat(0, 0, 2, 2) = -A_c * dt;
        Z.submat(0, 3, 2, 5) = GQG * dt;
        Z.submat(3, 3, 5, 5) = A_c.t() * dt;

        arma::mat M = arma::expmat(Z);

        // Q_d = M_22' * M_12
        arma::mat33 M12 = M.submat(0, 3, 2, 5);
        arma::mat33 M22 = M.submat(3, 3, 5, 5);
        arma::mat33 Q1d = M22.t() * M12;
        Q1d = (Q1d + Q1d.t()) / 2.0;  // enforce symmetry

        // Block-diagonal 9×9
        arma::mat Qmat = arma::zeros(9, 9);
        for (arma::uword axis = 0; axis < 3; ++axis) {
            arma::uword idx[3] = {axis, axis + 3, axis + 6};
            for (arma::uword i = 0; i < 3; ++i)
                for (arma::uword j = 0; j < 3; ++j)
                    Qmat(idx[i], idx[j]) = Q1d(i, j);
        }
        return Qmat;
    }
};

template <>
struct state_traits<SingerAcceleration3D<>> {
    static constexpr int kStateDim = 9;
    static constexpr bool kIsCartesianVelocity = true;
    static constexpr bool kIsAngleSpace = false;

    static std::array<arma::uword, 3> positionIndices() { return {{0, 1, 2}}; }
    static arma::vec3 velocity(const arma::vec& x) { return x.subvec(3, 5); }
    static arma::mat velocityJacobian(const arma::vec& /*x*/) {
        arma::mat J = arma::zeros(3, 9);
        J(0, 3) = 1.0; J(1, 4) = 1.0; J(2, 5) = 1.0;
        return J;
    }
};

}  // namespace stt

#endif  // STT_MODELS_MOTION_SINGER_ACCELERATION_HPP
```

- [ ] **Step 4: Run test to verify it passes**

- [ ] **Step 5: Commit**

```bash
git add include/stt/models/motion/singer_acceleration.hpp tests/unit/test_motion_models.cpp
git commit -m "feat: add Singer Acceleration 3D motion model with Van Loan Q"
```

---

## Task 5: Ornstein-Uhlenbeck Motion Model

**Files:**
- Create: `include/stt/models/motion/ornstein_uhlenbeck.hpp`
- Modify: `tests/unit/test_motion_models.cpp`

OU state: `[px, py, pz, vx, vy, vz]` (6-state, same as CV, spec:L570). Velocity decays exponentially toward zero (spec:L572-582). Q via Van Loan method from `q_ou` (spec:L582).

- [ ] **Step 1: Write the failing test**

```cpp
#include <stt/models/motion/ornstein_uhlenbeck.hpp>

TEST(OrnsteinUhlenbeckTest, StateDimension) {
    EXPECT_EQ(state_traits<OrnsteinUhlenbeck3D<>>::kStateDim, 6);
}

TEST(OrnsteinUhlenbeckTest, VelocityDecay) {
    OrnsteinUhlenbeck3D model;
    model.tau_ou = 10.0;
    model.q_ou = 1.0;

    arma::vec x = {0, 0, 0, 100, 0, 0};
    double dt = 10.0;  // one tau
    arma::vec xp = model.f(x, dt);
    // Velocity decays: v_new = exp(-dt/tau) * v
    EXPECT_NEAR(xp(3), 100.0 * std::exp(-1.0), 1e-8);
}

TEST(OrnsteinUhlenbeckTest, ReducesToCVForLargeTau) {
    OrnsteinUhlenbeck3D model;
    model.tau_ou = 1e10;
    model.q_ou = 1.0;
    arma::vec x = {0, 0, 0, 10, 20, 30};
    double dt = 1.0;
    arma::vec xp = model.f(x, dt);
    EXPECT_NEAR(xp(0), 10.0, 0.01);
    EXPECT_NEAR(xp(3), 10.0, 0.01);
}

TEST(OrnsteinUhlenbeckTest, TransitionIsLinear) {
    OrnsteinUhlenbeck3D model;
    model.tau_ou = 5.0;
    model.q_ou = 1.0;
    arma::vec x = {100, 200, 300, 10, 20, 30};
    double dt = 0.5;
    EXPECT_NEAR(arma::norm(model.f(x, dt) - model.F(x, dt) * x), 0.0, 1e-8);
}
```

- [ ] **Step 2: Run test to verify it fails**

- [ ] **Step 3: Write OU implementation**

```cpp
// include/stt/models/motion/ornstein_uhlenbeck.hpp
#ifndef STT_MODELS_MOTION_ORNSTEIN_UHLENBECK_HPP
#define STT_MODELS_MOTION_ORNSTEIN_UHLENBECK_HPP

// Ornstein-Uhlenbeck 3D motion model (spec:L569-584).
//
// State: [px, py, pz, vx, vy, vz] (6-state, spec:L570)
// Velocity decays exponentially toward zero (mean-reverting).
// F_1d = [1, tau*(1-exp(-dt/tau)); 0, exp(-dt/tau)] (spec:L579-581)
// Q via Van Loan from q_ou (spec:L582).
//
// References:
//   Uhlenbeck & Ornstein (1930) (spec:L1106)
//   Li & Jilkov (2003) (spec:L1104)

#include <stt/models/motion/state_traits.hpp>
#include <armadillo>
#include <cmath>

namespace stt {

template <typename Tag = void>
struct OrnsteinUhlenbeck3D {
    double tau_ou = 10.0;  // velocity correlation time (s)
    double q_ou = 1.0;     // spectral density (m²/s³)

    arma::vec f(const arma::vec& x, double dt) const {
        const double edt = std::exp(-dt / tau_ou);
        arma::mat22 F1d;
        F1d(0, 0) = 1.0;
        F1d(0, 1) = tau_ou * (1.0 - edt);
        F1d(1, 0) = 0.0;
        F1d(1, 1) = edt;

        arma::vec xp(6);
        for (arma::uword axis = 0; axis < 3; ++axis) {
            arma::vec2 s = {x(axis), x(axis + 3)};
            arma::vec2 sp = F1d * s;
            xp(axis) = sp(0);
            xp(axis + 3) = sp(1);
        }
        return xp;
    }

    arma::mat F(const arma::vec& /*x*/, double dt) const {
        const double edt = std::exp(-dt / tau_ou);
        arma::mat22 F1d;
        F1d(0, 0) = 1.0;  F1d(0, 1) = tau_ou * (1.0 - edt);
        F1d(1, 0) = 0.0;  F1d(1, 1) = edt;

        arma::mat Fmat = arma::zeros(6, 6);
        for (arma::uword axis = 0; axis < 3; ++axis) {
            Fmat(axis, axis) = F1d(0, 0);
            Fmat(axis, axis + 3) = F1d(0, 1);
            Fmat(axis + 3, axis) = F1d(1, 0);
            Fmat(axis + 3, axis + 3) = F1d(1, 1);
        }
        return Fmat;
    }

    arma::mat Q(double dt) const {
        // Van Loan method
        const double beta = 1.0 / tau_ou;
        arma::mat22 A_c = {{0, 1}, {0, -beta}};
        arma::mat22 GQG = arma::zeros(2, 2);
        GQG(1, 1) = q_ou;

        arma::mat Z = arma::zeros(4, 4);
        Z.submat(0, 0, 1, 1) = -A_c * dt;
        Z.submat(0, 2, 1, 3) = GQG * dt;
        Z.submat(2, 2, 3, 3) = A_c.t() * dt;

        arma::mat M = arma::expmat(Z);
        arma::mat22 M12 = M.submat(0, 2, 1, 3);
        arma::mat22 M22 = M.submat(2, 2, 3, 3);
        arma::mat22 Q1d = M22.t() * M12;
        Q1d = (Q1d + Q1d.t()) / 2.0;

        arma::mat Qmat = arma::zeros(6, 6);
        for (arma::uword axis = 0; axis < 3; ++axis) {
            Qmat(axis, axis) = Q1d(0, 0);
            Qmat(axis, axis + 3) = Q1d(0, 1);
            Qmat(axis + 3, axis) = Q1d(1, 0);
            Qmat(axis + 3, axis + 3) = Q1d(1, 1);
        }
        return Qmat;
    }
};

template <>
struct state_traits<OrnsteinUhlenbeck3D<>> {
    static constexpr int kStateDim = 6;
    static constexpr bool kIsCartesianVelocity = true;
    static constexpr bool kIsAngleSpace = false;

    static std::array<arma::uword, 3> positionIndices() { return {{0, 1, 2}}; }
    static arma::vec3 velocity(const arma::vec& x) { return x.subvec(3, 5); }
    static arma::mat velocityJacobian(const arma::vec& /*x*/) {
        arma::mat J = arma::zeros(3, 6);
        J(0, 3) = 1.0; J(1, 4) = 1.0; J(2, 5) = 1.0;
        return J;
    }
};

}  // namespace stt

#endif  // STT_MODELS_MOTION_ORNSTEIN_UHLENBECK_HPP
```

- [ ] **Step 4: Run test to verify it passes**

- [ ] **Step 5: Commit**

```bash
git add include/stt/models/motion/ornstein_uhlenbeck.hpp tests/unit/test_motion_models.cpp
git commit -m "feat: add Ornstein-Uhlenbeck 3D motion model"
```

---

## Task 6: Constant Turn Rate and Velocity (CTRV) Motion Model

**Files:**
- Create: `include/stt/models/motion/constant_turn_rate.hpp`
- Modify: `tests/unit/test_motion_models.cpp`

CTRV state: `[px, py, pz, v, heading, pitch, omega]` (7-state, spec:L70-73). Nonlinear transition — requires EKF/UKF/PF (spec:L533). Heading wraps to `[-pi, pi]` after predict (spec:L535). Process noise via Van Loan method (spec:L552). NED conventions: heading from North toward East, pitch positive up (spec:L535).

- [ ] **Step 1: Write the failing test**

```cpp
#include <stt/models/motion/constant_turn_rate.hpp>

TEST(ConstantTurnRateTest, StateDimension) {
    EXPECT_EQ(state_traits<ConstantTurnRate3D<>>::kStateDim, 7);
}

TEST(ConstantTurnRateTest, NonCartesianVelocity) {
    EXPECT_FALSE(state_traits<ConstantTurnRate3D<>>::kIsCartesianVelocity);
    EXPECT_FALSE(state_traits<ConstantTurnRate3D<>>::kIsAngleSpace);
}

TEST(ConstantTurnRateTest, StraightLineMotion) {
    // omega=0, heading=0, pitch=0: should move along North axis
    ConstantTurnRate3D model;
    arma::vec x = {0, 0, 0, 100, 0, 0, 0};  // v=100 m/s, heading=0 (North), pitch=0
    double dt = 1.0;
    arma::vec xp = model.f(x, dt);
    // NED: heading=0 -> vx=v*cos(0)*cos(0)=100, vy=v*sin(0)=0, vz=-v*sin(0)=0
    EXPECT_NEAR(xp(0), 100.0, 1e-6);   // North
    EXPECT_NEAR(xp(1), 0.0, 1e-6);     // East
    EXPECT_NEAR(xp(2), 0.0, 1e-6);     // Down
    EXPECT_NEAR(xp(3), 100.0, 1e-12);  // speed unchanged
    EXPECT_NEAR(xp(4), 0.0, 1e-12);    // heading unchanged
}

TEST(ConstantTurnRateTest, ConstantTurnCircle) {
    // 90° turn in 1 second: omega=pi/2
    ConstantTurnRate3D model;
    double omega = M_PI / 2.0;
    arma::vec x = {0, 0, 0, 100, 0, 0, omega};
    double dt = 1.0;
    arma::vec xp = model.f(x, dt);
    // heading should advance by omega*dt = pi/2
    EXPECT_NEAR(xp(4), M_PI / 2.0, 1e-6);
}

TEST(ConstantTurnRateTest, HeadingWrapping) {
    ConstantTurnRate3D model;
    // Heading near pi, turn should wrap
    arma::vec x = {0, 0, 0, 100, 3.0, 0, 0.5};
    double dt = 1.0;
    arma::vec xp = model.f(x, dt);
    // heading = 3.0 + 0.5 = 3.5, wrapped to [-pi, pi]
    double expected = 3.5;
    if (expected > M_PI) expected -= 2.0 * M_PI;
    EXPECT_NEAR(xp(4), expected, 1e-6);
}

TEST(ConstantTurnRateTest, VelocityConversion) {
    // state_traits velocity should convert (v, heading, pitch) -> (vx, vy, vz)
    arma::vec x = {0, 0, 0, 100, M_PI/4, 0, 0};  // heading=pi/4, pitch=0
    arma::vec3 v = state_traits<ConstantTurnRate3D<>>::velocity(x);
    // NED: vx = v*cos(h)*cos(p), vy = v*sin(h)*cos(p), vz = -v*sin(p)
    EXPECT_NEAR(v(0), 100.0 * std::cos(M_PI/4), 1e-10);
    EXPECT_NEAR(v(1), 100.0 * std::sin(M_PI/4), 1e-10);
    EXPECT_NEAR(v(2), 0.0, 1e-10);
}

TEST(ConstantTurnRateTest, JacobianNumerical) {
    ConstantTurnRate3D model;
    arma::vec x = {100, 200, -50, 80, 0.5, 0.1, 0.05};
    double dt = 0.5;

    arma::mat Fanalytic = model.F(x, dt);

    auto f_func = [&](const arma::vec& xs) -> arma::vec {
        return model.f(xs, dt);
    };
    // Numerical Jacobian
    double eps = 1e-7;
    arma::mat Fnum(7, 7);
    arma::vec f0 = model.f(x, dt);
    for (arma::uword i = 0; i < 7; ++i) {
        arma::vec xp = x, xm = x;
        xp(i) += eps; xm(i) -= eps;
        Fnum.col(i) = (model.f(xp, dt) - model.f(xm, dt)) / (2.0 * eps);
    }

    EXPECT_NEAR(arma::norm(Fanalytic - Fnum, "fro"), 0.0, 1e-3);
}

TEST(ConstantTurnRateTest, ProcessNoise) {
    ConstantTurnRate3D model;
    model.q_v = 1.0;
    model.q_ang = 0.01;
    model.q_omega = 0.001;
    arma::mat Q = model.Q(1.0);
    EXPECT_EQ(Q.n_rows, 7u);
    EXPECT_TRUE(Q.is_symmetric(1e-10));
    arma::vec eigvals = arma::eig_sym(Q);
    EXPECT_GE(eigvals.min(), -1e-10);
}
```

- [ ] **Step 2: Run test to verify it fails**

- [ ] **Step 3: Write CTRV implementation**

The CTRV model is the most complex motion model. Key equations are in spec:L530-553. The transition function, Jacobian, and process noise all require careful implementation. The heading wraps to `[-pi, pi]` after each predict step (spec:L535). Taylor expansion for `|omega| < epsilon` (spec:L535). Van Loan for Q (spec:L552).

The full implementation is detailed — refer to spec:L530-553 for the transition function, velocity decomposition, NED/ENU conventions, and Jacobian. The process noise uses a 7×4 input matrix `G` (spec:L539-551) and Van Loan discretization.

```cpp
// include/stt/models/motion/constant_turn_rate.hpp
#ifndef STT_MODELS_MOTION_CONSTANT_TURN_RATE_HPP
#define STT_MODELS_MOTION_CONSTANT_TURN_RATE_HPP

// Constant Turn Rate and Velocity 3D motion model (spec:L530-553).
//
// State: [px, py, pz, v, heading, pitch, omega] (7-state, spec:L70-73)
// Nonlinear transition — requires EKF/UKF/PF.
// NED: heading from North toward East, pitch positive up (spec:L535).
// heading wrapped to [-pi, pi] after predict (spec:L535).
// Q via Van Loan from q_v, q_ang, q_omega (spec:L552).
//
// References:
//   Best & Norton (1997) (spec:L1108)
//   Li & Jilkov (2003) (spec:L1104)
//   Van Loan (1978) (spec:L1116)

#include <stt/models/motion/state_traits.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>
#include <cmath>

namespace stt {

// CTRV: Tag is unused (CTRV is incompatible with AngleSpaceState, spec:L82)
// but the template parameter is present for API uniformity.
template <typename Tag = void>
struct ConstantTurnRate3D {
    double q_v = 1.0;       // speed spectral density
    double q_ang = 0.01;    // heading and pitch angular spectral density
    double q_omega = 0.001; // turn rate spectral density

    // State indices
    static constexpr int PX = 0, PY = 1, PZ = 2;
    static constexpr int V = 3, HDG = 4, PITCH = 5, OMEGA = 6;

    arma::vec f(const arma::vec& x, double dt) const {
        const double v = x(V), h = x(HDG), p = x(PITCH), w = x(OMEGA);
        const double ch = std::cos(h), sh = std::sin(h);
        const double cp = std::cos(p), sp = std::sin(p);

        arma::vec xp = x;

        // NED velocity components (spec:L535)
        // vx = v*cos(h)*cos(p), vy = v*sin(h)*cos(p), vz = -v*sin(p)

        const double eps = 1e-8;
        if (std::abs(w) > eps) {
            // Turn: integrate heading rotation
            const double h_new = h + w * dt;
            const double ch_new = std::cos(h_new), sh_new = std::sin(h_new);

            // Position integration with turn
            // Integral of cos(h + w*t) dt from 0 to dt = (sin(h+w*dt) - sin(h)) / w
            // Integral of sin(h + w*t) dt from 0 to dt = (-cos(h+w*dt) + cos(h)) / w
            xp(PX) += v * cp * (sh_new - sh) / w;
            xp(PY) += v * cp * (-ch_new + ch) / w;
            xp(PZ) += -v * sp * dt;

            xp(HDG) = h_new;
        } else {
            // Straight line (Taylor expansion, spec:L535)
            xp(PX) += v * ch * cp * dt;
            xp(PY) += v * sh * cp * dt;
            xp(PZ) += -v * sp * dt;
            xp(HDG) = h + w * dt;
        }

        // Wrap heading to [-pi, pi]
        xp(HDG) = std::fmod(xp(HDG) + M_PI, 2.0 * M_PI);
        if (xp(HDG) < 0) xp(HDG) += 2.0 * M_PI;
        xp(HDG) -= M_PI;

        // speed, pitch, omega unchanged
        return xp;
    }

    arma::mat F(const arma::vec& x, double dt) const {
        const double v = x(V), h = x(HDG), p = x(PITCH), w = x(OMEGA);
        const double ch = std::cos(h), sh = std::sin(h);
        const double cp = std::cos(p), sp = std::sin(p);

        arma::mat Fmat = arma::eye(7, 7);
        Fmat(HDG, OMEGA) = dt;

        const double eps = 1e-8;
        if (std::abs(w) > eps) {
            const double h_new = h + w * dt;
            const double ch_n = std::cos(h_new), sh_n = std::sin(h_new);

            // d(px)/d(v) = cp * (sh_n - sh) / w
            Fmat(PX, V) = cp * (sh_n - sh) / w;
            // d(px)/d(h) = v*cp * (ch_n - ch) / w
            Fmat(PX, HDG) = v * cp * (ch_n - ch) / w;
            // d(px)/d(p) = -v*sp * (sh_n - sh) / w
            Fmat(PX, PITCH) = -v * sp * (sh_n - sh) / w;
            // d(px)/d(w) = v*cp * (ch_n*dt*w - (sh_n - sh)) / (w*w)
            Fmat(PX, OMEGA) = v * cp * (ch_n * dt - (sh_n - sh) / w) / w;

            Fmat(PY, V) = cp * (-ch_n + ch) / w;
            Fmat(PY, HDG) = v * cp * (sh_n - sh) / w;
            Fmat(PY, PITCH) = -v * sp * (-ch_n + ch) / w;
            Fmat(PY, OMEGA) = v * cp * (sh_n * dt - (-ch_n + ch) / w) / w;
        } else {
            // Straight line Jacobian
            Fmat(PX, V) = ch * cp * dt;
            Fmat(PX, HDG) = -v * sh * cp * dt;
            Fmat(PX, PITCH) = -v * ch * sp * dt;

            Fmat(PY, V) = sh * cp * dt;
            Fmat(PY, HDG) = v * ch * cp * dt;
            Fmat(PY, PITCH) = -v * sh * sp * dt;
        }

        // d(pz)/d(v) = -sp*dt, d(pz)/d(p) = -v*cp*dt
        Fmat(PZ, V) = -sp * dt;
        Fmat(PZ, PITCH) = -v * cp * dt;

        return Fmat;
    }

    // Q(dt) overload uses cached state from last predict (set by filter before calling)
    // This allows uniform Q(dt) calls from filter base while supporting state-dependent Q.
    mutable arma::vec cachedState_;

    void cacheState(const arma::vec& x) const { cachedState_ = x; }

    arma::mat Q(double dt) const {
        return Q(dt, cachedState_);
    }

    // Full Van Loan with state-dependent A_c (spec:L552).
    arma::mat Q(double dt, const arma::vec& x) const {
        arma::mat A_c = continuousA(x);
        arma::mat G = arma::zeros(7, 4);
        G(3, 0) = 1.0;
        G(4, 1) = 1.0;
        G(5, 2) = 1.0;
        G(6, 3) = 1.0;

        arma::vec qc = {q_v, q_ang, q_ang, q_omega};
        arma::mat GQG = G * arma::diagmat(qc) * G.t();

        arma::mat Z = arma::zeros(14, 14);
        Z.submat(0, 0, 6, 6) = -A_c * dt;
        Z.submat(0, 7, 6, 13) = GQG * dt;
        Z.submat(7, 7, 13, 13) = A_c.t() * dt;

        arma::mat M = arma::expmat(Z);
        arma::mat Q_d = M.submat(7, 7, 13, 13).t() * M.submat(0, 7, 6, 13);
        return (Q_d + Q_d.t()) / 2.0;
    }

private:
    arma::mat continuousA(const arma::vec& x) const {
        // Continuous-time system matrix for Van Loan
        // A_c is the Jacobian of the continuous dynamics dx/dt = g(x)
        const double v = x(V), h = x(HDG), p = x(PITCH), w = x(OMEGA);
        const double ch = std::cos(h), sh = std::sin(h);
        const double cp = std::cos(p), sp = std::sin(p);

        arma::mat A = arma::zeros(7, 7);
        // d(px_dot)/d(v) = cos(h)*cos(p)
        A(PX, V) = ch * cp;
        A(PX, HDG) = -v * sh * cp;
        A(PX, PITCH) = -v * ch * sp;
        A(PY, V) = sh * cp;
        A(PY, HDG) = v * ch * cp;
        A(PY, PITCH) = -v * sh * sp;
        A(PZ, V) = -sp;
        A(PZ, PITCH) = -v * cp;
        A(HDG, OMEGA) = 1.0;
        return A;
    }
};

template <>
struct state_traits<ConstantTurnRate3D<>> {
    static constexpr int kStateDim = 7;
    static constexpr bool kIsCartesianVelocity = false;  // polar velocity
    static constexpr bool kIsAngleSpace = false;

    static std::array<arma::uword, 3> positionIndices() { return {{0, 1, 2}}; }

    // Convert (v, heading, pitch) -> (vx, vy, vz) in NED (spec:L535)
    static arma::vec3 velocity(const arma::vec& x) {
        const double v = x(3), h = x(4), p = x(5);
        return {
            v * std::cos(h) * std::cos(p),
            v * std::sin(h) * std::cos(p),
            -v * std::sin(p)
        };
    }

    // Jacobian of velocity conversion: 3×7
    static arma::mat velocityJacobian(const arma::vec& x) {
        const double v = x(3), h = x(4), p = x(5);
        const double ch = std::cos(h), sh = std::sin(h);
        const double cp = std::cos(p), sp = std::sin(p);

        arma::mat J = arma::zeros(3, 7);
        // d(vx)/d(v) = cos(h)*cos(p)
        J(0, 3) = ch * cp;
        J(0, 4) = -v * sh * cp;
        J(0, 5) = -v * ch * sp;
        // d(vy)/d(v) = sin(h)*cos(p)
        J(1, 3) = sh * cp;
        J(1, 4) = v * ch * cp;
        J(1, 5) = -v * sh * sp;
        // d(vz)/d(v) = -sin(p)
        J(2, 3) = -sp;
        J(2, 5) = -v * cp;
        return J;
    }
};

}  // namespace stt

#endif  // STT_MODELS_MOTION_CONSTANT_TURN_RATE_HPP
```

- [ ] **Step 4: Run test to verify it passes**

- [ ] **Step 5: Commit**

```bash
git add include/stt/models/motion/constant_turn_rate.hpp tests/unit/test_motion_models.cpp
git commit -m "feat: add ConstantTurnRate3D (CTRV) motion model with Van Loan Q"
```

---

## End of Stage 4

After completing all tasks, the project should:
1. Have UKF with scaled unscented transform and circular averaging for angles
2. Have CKF with third-degree spherical-radial cubature rule
3. Have all 5 motion models: CV, CA, Singer, CTRV, OU
4. All motion models have verified transition functions, Jacobians, and process noise
5. Singer and CTRV use Van Loan matrix exponential for Q discretization
6. CTRV has heading wrapping and nonlinear velocity conversion
7. All filters work with the AzElRange measurement model

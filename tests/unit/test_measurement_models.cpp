#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/models/measurement/measurement_primitives.hpp>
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
#include <stt/models/measurement/variable_measurement.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>

using namespace stt;
using namespace stt::meas;

TEST(CartesianPositionTest, MeasurementDimension) {
    using MeasModel = CartesianPosition<NED>;
    EXPECT_EQ(MeasModel::kMeasDim, 3);
}

TEST(CartesianPositionTest, ObservationFunction) {
    CartesianPosition<NED> meas;
    arma::vec x = {100, 200, 300, 10, 20, 30};
    TruthPlatform platform({0, 0, 0});
    arma::vec z = meas.template h<ConstantVelocity3D<>>(x, platform);
    EXPECT_EQ(z.n_rows, 3u);
    EXPECT_DOUBLE_EQ(z(0), 100.0);
    EXPECT_DOUBLE_EQ(z(1), 200.0);
    EXPECT_DOUBLE_EQ(z(2), 300.0);
}

TEST(CartesianPositionTest, Jacobian) {
    CartesianPosition<NED> meas;
    arma::vec x = {100, 200, 300, 10, 20, 30};
    TruthPlatform platform({0, 0, 0});
    arma::mat H = meas.template H<ConstantVelocity3D<>>(x, platform);
    EXPECT_EQ(H.n_rows, 3u);
    EXPECT_EQ(H.n_cols, 6u);
    arma::mat Hexpected = arma::zeros(3, 6);
    Hexpected(0, 0) = 1.0;
    Hexpected(1, 1) = 1.0;
    Hexpected(2, 2) = 1.0;
    EXPECT_NEAR(arma::norm(H - Hexpected, "fro"), 0.0, 1e-12);
}

TEST(CartesianPositionTest, IsLinear) {
    CartesianPosition<NED> meas;
    arma::vec x = {100, 200, 300, 10, 20, 30};
    TruthPlatform platform({0, 0, 0});
    arma::vec hx = meas.template h<ConstantVelocity3D<>>(x, platform);
    arma::vec Hx = meas.template H<ConstantVelocity3D<>>(x, platform) * x;
    EXPECT_NEAR(arma::norm(hx - Hx), 0.0, 1e-12);
}

// Helper: numerical Jacobian for measurement functions
template <typename Func>
arma::mat numJac(Func f, const arma::vec& x, double eps = 1e-7) {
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

TEST(MeasPrimitivesTest, AzimuthComputation) {
    // Target at [1000, 1000, 0], sensor at origin, NED frame
    // azimuth = atan2(east, north) = atan2(1000, 1000) = pi/4
    arma::vec x = {1000, 1000, 0, 0, 0, 0};
    TruthPlatform platform({0, 0, 0});
    double az = azimuthNED<ConstantVelocity3D<>>(x, platform);
    EXPECT_NEAR(az, M_PI / 4.0, 1e-10);
}

TEST(MeasPrimitivesTest, ElevationComputation) {
    // Target at [1000, 0, -500], sensor at origin, NED
    // In NED: down is positive z, so target is above (z=-500)
    // elevation = atan2(-(-500), 1000) = atan2(500, 1000)
    arma::vec x = {1000, 0, -500, 0, 0, 0};
    TruthPlatform platform({0, 0, 0});
    double el = elevationNED<ConstantVelocity3D<>>(x, platform);
    EXPECT_NEAR(el, std::atan2(500.0, 1000.0), 1e-10);
}

TEST(MeasPrimitivesTest, RangeComputation) {
    arma::vec x = {3000, 4000, 0, 0, 0, 0};
    TruthPlatform platform({0, 0, 0});
    double r = range<ConstantVelocity3D<>, NED>(x, platform);
    EXPECT_NEAR(r, 5000.0, 1e-10);
}

TEST(MeasPrimitivesTest, RangeRateComputation) {
    // Target moving directly away from sensor at 100 m/s (spec:L762-766)
    // h_rr = (v_target - v_platform) . (x_target - x_platform) / ||x - x_p||
    arma::vec x = {1000, 0, 0, 100, 0, 0};  // moving along x
    TruthPlatform platform({0, 0, 0});
    double rr = rangeRate<ConstantVelocity3D<>, NED>(x, platform);
    EXPECT_NEAR(rr, 100.0, 1e-10);
}

TEST(MeasPrimitivesTest, RangeRateWithMovingSensor) {
    // Target stationary, sensor moving toward it (spec:L762-766)
    arma::vec x = {1000, 0, 0, 0, 0, 0};
    TruthPlatform platform({0, 0, 0}, {50, 0, 0});  // sensor moving at 50 m/s toward target
    double rr = rangeRate<ConstantVelocity3D<>, NED>(x, platform);
    // Range rate = (v_target - v_platform) . los = (0 - 50) * 1 = -50
    EXPECT_NEAR(rr, -50.0, 1e-10);
}

TEST(MeasPrimitivesTest, AzimuthJacobianNumerical) {
    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0});
    arma::rowvec Hrow = azimuthJacobianNED<ConstantVelocity3D<>>(x, platform);

    auto f = [&](const arma::vec& xs) -> arma::vec {
        return {azimuthNED<ConstantVelocity3D<>>(xs, platform)};
    };
    arma::mat Jnum = numJac(f, x);
    EXPECT_NEAR(arma::norm(Hrow - Jnum, "fro"), 0.0, 1e-4);
}

TEST(MeasPrimitivesTest, ElevationJacobianNumerical) {
    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0});
    arma::rowvec Hrow = elevationJacobianNED<ConstantVelocity3D<>>(x, platform);

    auto f = [&](const arma::vec& xs) -> arma::vec {
        return {elevationNED<ConstantVelocity3D<>>(xs, platform)};
    };
    arma::mat Jnum = numJac(f, x);
    EXPECT_NEAR(arma::norm(Hrow - Jnum, "fro"), 0.0, 1e-4);
}

TEST(MeasPrimitivesTest, RangeJacobianNumerical) {
    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0});
    arma::rowvec Hrow = rangeJacobian<ConstantVelocity3D<>, NED>(x, platform);

    auto f = [&](const arma::vec& xs) -> arma::vec {
        return {range<ConstantVelocity3D<>, NED>(xs, platform)};
    };
    arma::mat Jnum = numJac(f, x);
    EXPECT_NEAR(arma::norm(Hrow - Jnum, "fro"), 0.0, 1e-4);
}

TEST(MeasPrimitivesTest, RangeRateJacobianNumerical) {
    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0}, {5, -3, 1});
    arma::rowvec Hrow = rangeRateJacobian<ConstantVelocity3D<>, NED>(x, platform);

    auto f = [&](const arma::vec& xs) -> arma::vec {
        return {rangeRate<ConstantVelocity3D<>, NED>(xs, platform)};
    };
    arma::mat Jnum = numJac(f, x);
    EXPECT_NEAR(arma::norm(Hrow - Jnum, "fro"), 0.0, 1e-3);
}

TEST(VariableMeasurementTest, FullMaskMatchesFixed) {
    // VariableMeasurement with all observables active should match AzElRange
    VariableMeasurement<NED, ObsAz, ObsEl, ObsR> varMeas;
    AzElRange<NED> fixedMeas;

    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0});

    arma::vec h_var = varMeas.template h<ConstantVelocity3D<>>(x, platform, Az | El | R);
    arma::vec h_fixed = fixedMeas.template h<ConstantVelocity3D<>>(x, platform);
    EXPECT_NEAR(arma::norm(h_var - h_fixed), 0.0, 1e-12);

    arma::mat H_var = varMeas.template H<ConstantVelocity3D<>>(x, platform, Az | El | R);
    arma::mat H_fixed = fixedMeas.template H<ConstantVelocity3D<>>(x, platform);
    EXPECT_NEAR(arma::norm(H_var - H_fixed, "fro"), 0.0, 1e-12);
}

TEST(VariableMeasurementTest, SubsetSelection) {
    VariableMeasurement<NED, ObsAz, ObsEl, ObsR, ObsRr> varMeas;

    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0}, {5, -3, 1});

    // Az+El only (2D)
    arma::vec h_azel = varMeas.template h<ConstantVelocity3D<>>(x, platform, Az | El);
    EXPECT_EQ(h_azel.n_rows, 2u);

    arma::mat H_azel = varMeas.template H<ConstantVelocity3D<>>(x, platform, Az | El);
    EXPECT_EQ(H_azel.n_rows, 2u);

    // R only (1D)
    arma::vec h_r = varMeas.template h<ConstantVelocity3D<>>(x, platform, R);
    EXPECT_EQ(h_r.n_rows, 1u);
}

TEST(VariableMeasurementTest, ObservableOrdering) {
    // Elements follow canonical order Az, El, R, Rr (spec:L703)
    VariableMeasurement<NED, ObsAz, ObsEl, ObsR, ObsRr> varMeas;
    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0}, {5, -3, 1});

    arma::vec h_full = varMeas.template h<ConstantVelocity3D<>>(x, platform, Az | El | R | Rr);
    arma::vec h_skip_el = varMeas.template h<ConstantVelocity3D<>>(x, platform, Az | R | Rr);

    // Az|R|Rr should be [az, r, rr] (3D, skipping El)
    EXPECT_EQ(h_skip_el.n_rows, 3u);
    EXPECT_NEAR(h_skip_el(0), h_full(0), 1e-12);  // az
    EXPECT_NEAR(h_skip_el(1), h_full(2), 1e-12);  // r
    EXPECT_NEAR(h_skip_el(2), h_full(3), 1e-12);  // rr
}

// AllJacobians: verify analytic Jacobian matches numerical differentiation for all 15 models

template <typename MeasModel>
void verifyJacobian() {
    MeasModel meas;
    arma::vec x = {1000, 500, -200, 10, 20, 30};
    TruthPlatform platform({100, 50, 0}, {5, -3, 1});
    arma::mat Hanalytic = meas.template H<ConstantVelocity3D<>>(x, platform);
    auto f = [&](const arma::vec& xs) -> arma::vec {
        return meas.template h<ConstantVelocity3D<>>(xs, platform);
    };
    arma::mat Hnum = numJac(f, x);
    EXPECT_NEAR(arma::norm(Hanalytic - Hnum, "fro"), 0.0, 1e-3);
}

TEST(MeasModelsTest, AllJacobians) {
    verifyJacobian<Azimuth<NED>>();
    verifyJacobian<Elevation<NED>>();
    verifyJacobian<Range<NED>>();
    verifyJacobian<RangeRate<NED>>();
    verifyJacobian<AzEl<NED>>();
    verifyJacobian<AzRange<NED>>();
    verifyJacobian<AzRangeRate<NED>>();
    verifyJacobian<ElRange<NED>>();
    verifyJacobian<ElRangeRate<NED>>();
    verifyJacobian<RangeRangeRate<NED>>();
    verifyJacobian<AzElRange<NED>>();
    verifyJacobian<AzElRangeRate<NED>>();
    verifyJacobian<AzRangeRangeRate<NED>>();
    verifyJacobian<ElRangeRangeRate<NED>>();
    verifyJacobian<AzElRangeRangeRate<NED>>();
}

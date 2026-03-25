#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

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

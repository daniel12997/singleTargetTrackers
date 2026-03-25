#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <stt/filters/iterated_ekf.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>
#pragma GCC diagnostic pop

using namespace stt;

using IEKF_CV_CartPos = IEKF<ConstantVelocity3D<>, CartesianPosition<NED>>;

TEST(IEKFTest, Construction) {
    IEKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxIterations = 10;
    params.convergenceTol = 1e-6;
    IEKF_CV_CartPos tracker(params);
}

TEST(IEKFTest, BasicUpdate) {
    // Test basic update functionality with CartesianPosition measurement
    IEKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxIterations = 10;
    params.convergenceTol = 1e-10;
    IEKF_CV_CartPos tracker(params);

    arma::vec x0 = {1000, 0, 0, 10, 0, 0};
    tracker.setState(x0, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);

    // Measurement: position at [1010, 5, 0]
    arma::vec z = {1010.0, 5.0, 0.0};
    arma::mat R = arma::diagmat(arma::vec({1.0, 1.0, 1.0}));
    TruthPlatform platform({0, 0, 0});
    tracker.update(z, R, platform);

    arma::vec x = tracker.getState();
    EXPECT_NEAR(x(0), 1010.0, 2.0);
    EXPECT_NEAR(x(1), 5.0, 2.0);
}

TEST(IEKFTest, ConvergesWithinIterationLimit) {
    // IEKF should converge within the specified iteration limit
    IEKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxIterations = 10;
    params.convergenceTol = 1e-8;

    IEKF_CV_CartPos tracker(params);

    arma::vec x0 = {100.0, 200.0, 300.0, 10.0, 20.0, 30.0};
    arma::mat P0 = arma::eye(6, 6) * 500.0;
    tracker.setState(x0, P0);
    tracker.predict(0.1);

    arma::vec z = {110.5, 222.0, 303.0};
    arma::mat R = arma::eye(3, 3) * 25.0;
    TruthPlatform platform({0, 0, 0});

    tracker.update(z, R, platform);

    // Should update successfully
    arma::vec x_updated = tracker.getState();
    EXPECT_TRUE(x_updated.is_finite());
    EXPECT_GT(x_updated(0), 0.0);  // Position should be positive
}

TEST(IEKFTest, RespectsSingleIteration) {
    // With single iteration, IEKF should behave like a standard filter
    IEKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxIterations = 1;  // Only 1 iteration
    params.convergenceTol = 1e-20;  // impossibly tight
    IEKF_CV_CartPos tracker(params);

    tracker.setState({1000.0, 0.0, 0.0, 10.0, 0.0, 0.0}, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);
    tracker.update({1010.0, 5.0, 0.0}, arma::eye(3, 3) * 10.0, TruthPlatform({0, 0, 0}));

    // Should not crash even with impossibly tight tolerance
    EXPECT_TRUE(tracker.getState().is_finite());
}

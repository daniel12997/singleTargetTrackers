#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/covariance_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>

using namespace stt;

// Test Task 1: MeasNoiseProp
TEST(MeasNoisePropTest, IntegrationWithEKF) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;

    EKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);

    CovariancePlatform<MeasNoiseProp> platform({0, 0, 0}, {0, 0, 0}, arma::eye(3, 3) * 25.0);
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    tracker.predict(1.0);
    arma::vec x = tracker.getState();
    double r = arma::norm(x.subvec(0, 2));
    double az = std::atan2(x(1), x(0));
    double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
    tracker.update({az, el, r}, R, platform);

    // Should work without error, covariance should be larger than with TruthPlatform
    EXPECT_TRUE(tracker.getState().is_finite());
}

// Test Task 2: AugmentedState
TEST(AugmentedStateTest, StateDimensionIncrease) {
    // AugmentedState<3> should add 3 to state dimension
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.initialSensorCov = arma::eye(3, 3) * 100.0;

    EKF<ConstantVelocity3D<>, AzElRange<NED>, AugmentedState<3>> tracker(params);

    arma::vec x0 = {1000, 0, 0, 10, 0, 0};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);

    // getState() returns target-only (6-state) (spec:L183)
    EXPECT_EQ(tracker.getState().n_rows, 6u);
    // getCovariance() returns target-only (6×6)
    EXPECT_EQ(tracker.getCovariance().n_rows, 6u);
    // getSensorState() returns augmented sensor state (3-state)
    EXPECT_EQ(tracker.getSensorState().n_rows, 3u);
}

TEST(AugmentedStateTest, PredictUpdateCycle) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.initialSensorCov = arma::eye(3, 3) * 100.0;

    EKF<ConstantVelocity3D<>, AzElRange<NED>, AugmentedState<3>> tracker(params);
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);

    CovariancePlatform<AugmentedState<3>> platform({50, 30, -10}, {0, 0, 0}, arma::eye(3, 3) * 25.0);
    tracker.predict(1.0);

    arma::vec z = {0.0, 0.0, 960.0};
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    tracker.update(z, R, platform);

    EXPECT_TRUE(tracker.getState().is_finite());
    EXPECT_TRUE(tracker.getCovariance().is_symmetric(1e-8));
}

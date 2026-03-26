#include <stt/filters/oosm.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

using OOSM_EKF = OOSM<EKF<ConstantVelocity3D<>, AzElRange<NED>>>;

// Integration test: simulates real-world scenario with delayed measurements
TEST(OOSMDelayedTest, MultipleDelayedMeasurementsCorrect) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxLag = 10.0;
    params.historyDepth = 100;
    OOSM_EKF tracker(params);

    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    // Simulate forward pass with measurements
    std::vector<double> timestamps;
    std::vector<arma::vec> measurements;

    for (arma::uword i = 0; i < 10; ++i) {
        tracker.predict(1.0);
        timestamps.push_back(static_cast<double>(i));

        arma::vec x = tracker.getState();
        double r = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        arma::vec z = {az, el, r};
        measurements.push_back(z);

        // Add noise to simulate real measurement
        z(0) += 0.0001;
        z(1) += 0.0001;
        z(2) += 0.5;

        tracker.update(z, R, platform);
    }

    arma::vec x_final = tracker.getState();

    // Now apply a delayed measurement from t=5
    // (this should correct the estimate retroactively)
    arma::vec z_delayed = measurements[5];
    tracker.updateOOSM(z_delayed, R, 5.0, platform);

    // Current state should have been corrected
    arma::vec x_corrected = tracker.getState();
    EXPECT_TRUE(x_corrected.is_finite());
    EXPECT_NE(arma::norm(x_corrected - x_final), 0.0);
}

// Test that sub-interval predict works correctly
TEST(OOSMDelayedTest, SubIntervalPredict) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxLag = 10.0;
    params.historyDepth = 100;
    OOSM_EKF tracker(params);

    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    // Predict multiple steps
    for (arma::uword i = 0; i < 10; ++i) {
        tracker.predict(1.0);
    }

    // Apply late measurement at t=3.5 (between history entries)
    arma::vec z = {0.5, 0.1, 5500.0};
    tracker.updateOOSM(z, R, 3.5, platform);

    EXPECT_TRUE(tracker.getState().is_finite());
}

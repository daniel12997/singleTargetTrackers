#include <stt/filters/oosm.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>

using namespace stt;

using OOSM_EKF = OOSM<EKF<ConstantVelocity3D<>, AzElRange<NED>>>;

TEST(OOSMTest, Construction) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxLag = 5.0;
    params.historyDepth = 50;
    OOSM_EKF tracker(params);
}

TEST(OOSMTest, NormalUpdateStillWorks) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxLag = 5.0;
    params.historyDepth = 50;
    OOSM_EKF tracker(params);

    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    tracker.predict(1.0);

    arma::vec x = tracker.getState();
    double r = arma::norm(x.subvec(0, 2));
    double az = std::atan2(x(1), x(0));
    double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
    tracker.update({az, el, r}, arma::diagmat(arma::vec({0.001, 0.001, 10.0})),
                   TruthPlatform({0, 0, 0}));
    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(OOSMTest, LateMessageRetroactive) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxLag = 10.0;
    params.historyDepth = 100;
    OOSM_EKF tracker(params);

    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    // Advance to t=5
    for (arma::uword i = 0; i < 5; ++i) {
        tracker.predict(1.0);
        arma::vec x = tracker.getState();
        double r = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        tracker.update({az, el, r}, R, platform);
    }

    arma::vec x_before = tracker.getState();

    // Late measurement from t=2
    tracker.updateOOSM({0.5, -0.2, 5800.0}, R, 2.0, platform);

    // State should have changed (retroactive correction propagated forward)
    EXPECT_GT(arma::norm(tracker.getState() - x_before), 1e-6);
    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(OOSMTest, TooOldMessageDiscarded) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.maxLag = 3.0;
    params.historyDepth = 50;
    OOSM_EKF tracker(params);

    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    for (arma::uword i = 0; i < 10; ++i) tracker.predict(1.0);

    arma::vec x_before = tracker.getState();

    // Measurement from t=2, but maxLag=3 and current time=10 -> too old, discarded
    tracker.updateOOSM({0.5, -0.2, 5800.0}, R, 2.0, platform);

    // State should be unchanged
    EXPECT_NEAR(arma::norm(tracker.getState() - x_before), 0.0, 1e-12);
}

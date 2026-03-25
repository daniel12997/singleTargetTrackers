#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>

using namespace stt;

using EKF_CV_AzElR = EKF<ConstantVelocity3D<>, AzElRange<NED>>;

TEST(EKFTest, Construction) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    EKF_CV_AzElR tracker(params);
}

TEST(EKFTest, PredictMatchesKF) {
    // EKF predict with linear model should match KF predict exactly
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    EKF_CV_AzElR tracker(params);

    arma::vec x0 = {1000, 2000, -500, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    tracker.predict(1.0);

    arma::vec xp = tracker.getState();
    EXPECT_NEAR(xp(0), 1010.0, 1e-10);
    EXPECT_NEAR(xp(1), 2020.0, 1e-10);
    EXPECT_NEAR(xp(2), -470.0, 1e-10);
}

TEST(EKFTest, UpdateWithNonlinearMeasurement) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    EKF_CV_AzElR tracker(params);

    arma::vec x0 = {1000, 0, 0, 10, 0, 0};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    tracker.predict(1.0);

    // Measurement: target at [1010, 0, 0] -> az=0, el=0, r=1010
    arma::vec z = {0.0, 0.0, 1010.0};
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    TruthPlatform platform({0, 0, 0});
    tracker.update(z, R, platform);

    arma::vec x = tracker.getState();
    // Position should be near [1010, 0, 0]
    EXPECT_NEAR(x(0), 1010.0, 5.0);
}

TEST(EKFTest, CovarianceSymmetryAndPD) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    EKF_CV_AzElR tracker(params);
    tracker.setState({1000, 2000, -500, 10, 20, 30}, arma::eye(6, 6) * 100.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    for (arma::uword i = 0; i < 50; ++i) {
        tracker.predict(0.1);
        arma::vec x = tracker.getState();
        // Generate az/el/r from state
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        double r = arma::norm(x.subvec(0, 2));
        tracker.update({az, el, r}, R, platform);
    }

    arma::mat P = tracker.getCovariance();
    EXPECT_NEAR(arma::norm(P - P.t(), "fro"), 0.0, 1e-10);
    arma::mat L;
    EXPECT_TRUE(arma::chol(L, P, "lower"));
}

TEST(EKFTest, InnovationAngleWrapping) {
    // Test that innovation wraps azimuth near ±pi boundary (spec:L725)
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    EKF_CV_AzElR tracker(params);

    // Target at az ≈ pi (nearly due south in NED)
    arma::vec x0 = {-1000, 1, 0, 0, 0, 0};
    tracker.setState(x0, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);

    // Measurement at az ≈ -pi (also nearly due south, other side of boundary)
    arma::vec z = {-M_PI + 0.01, 0.0, 1000.0};
    arma::mat R = arma::diagmat(arma::vec({0.01, 0.01, 100.0}));
    TruthPlatform platform({0, 0, 0});
    tracker.update(z, R, platform);

    // Innovation azimuth should be small (wrapped), not ~2*pi
    arma::vec innov = tracker.getInnovation();
    EXPECT_LT(std::abs(innov(0)), 1.0);  // should be near 0, not near 2*pi
}

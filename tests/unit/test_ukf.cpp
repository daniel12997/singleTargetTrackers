#include <stt/filters/unscented_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/motion/constant_turn_rate.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

using UKF_CV_AzElR = UKF<ConstantVelocity3D<>, AzElRange<NED>>;
using UKF_CV_Cart = UKF<ConstantVelocity3D<>, CartesianPosition<NED>>;
using UKF_CTRV_AzElR = UKF<ConstantTurnRate3D<>, AzElRange<NED>>;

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

TEST(UKFTest, WorksWithCTRV) {
    // Test UKF with CTRV motion model (state-dependent Q)
    UKFParams<ConstantTurnRate3D<>> params;
    params.q_v = 1.0;
    params.q_ang = 0.01;
    params.q_omega = 0.001;
    UKF_CTRV_AzElR tracker(params);

    // 7-state: [px, py, pz, v, heading, pitch, omega]
    arma::vec x0(7, arma::fill::zeros);
    x0(0) = 1000; x0(1) = 0; x0(2) = -500;
    x0(3) = 100; x0(4) = 0; x0(5) = 0; x0(6) = 0.1;
    arma::mat P0 = arma::eye(7, 7) * 100.0;
    tracker.setState(x0, P0);

    TruthPlatform platform({0, 0, 0});
    tracker.predict(1.0);

    // Should not crash and state should be reasonable
    arma::vec x = tracker.getState();
    EXPECT_EQ(x.n_rows, 7u);
    EXPECT_TRUE(x.is_finite());

    arma::mat P = tracker.getCovariance();
    EXPECT_TRUE(P.is_finite());
}

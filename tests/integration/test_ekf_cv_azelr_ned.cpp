// tests/integration/test_ekf_cv_azelr_ned.cpp
// Integration tests for KF and EKF with ConstantVelocity3D in NED frame.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <stt/filters/kalman_filter.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>
#pragma GCC diagnostic pop

using namespace stt;

TEST(IntegrationKFCVCartNED, TrackConverges) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;

    KalmanFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    // True initial state: pos=[0,0,0], vel=[10,5,-2] m/s
    arma::vec x_true = {0, 0, 0, 10, 5, -2};

    // Initialize tracker with noisy estimate
    arma::vec x0 = {5, -3, 2, 8, 7, 0};
    arma::mat P0 = arma::eye(6, 6) * 500.0;
    tracker.setState(x0, P0);

    double dt = 0.1;
    arma::mat R = arma::eye(3, 3) * 25.0;
    TruthPlatform platform({0, 0, 0});

    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 100; ++k) {
        x_true(0) += x_true(3) * dt;
        x_true(1) += x_true(4) * dt;
        x_true(2) += x_true(5) * dt;

        arma::vec z = x_true.subvec(0, 2) + arma::randn(3) * 5.0;

        tracker.predict(dt);
        tracker.update(z, R, platform);
    }

    arma::vec x_est = tracker.getState();

    double pos_err = arma::norm(x_est.subvec(0, 2) - x_true.subvec(0, 2));
    EXPECT_LT(pos_err, 10.0);

    double vel_err = arma::norm(x_est.subvec(3, 5) - x_true.subvec(3, 5));
    EXPECT_LT(vel_err, 3.0);
}

TEST(IntegrationEKFCVAzElRNED, TrackConverges) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;

    EKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    arma::vec x_true = {5000, 3000, -1000, 10, 5, -2};
    arma::vec x0 = {5100, 2900, -1050, 8, 7, 0};
    arma::mat P0 = arma::diagmat(arma::vec({500, 500, 500, 50, 50, 50}));
    tracker.setState(x0, P0);

    double dt = 1.0;
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));  // ~1mrad, 10m range
    TruthPlatform platform({0, 0, 0});

    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 60; ++k) {
        x_true(0) += x_true(3) * dt;
        x_true(1) += x_true(4) * dt;
        x_true(2) += x_true(5) * dt;

        double range = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0) + x_true(1)*x_true(1)));

        arma::vec z = {az + arma::randn() * 0.001,
                       el + arma::randn() * 0.001,
                       range + arma::randn() * 10.0};

        tracker.predict(dt);
        tracker.update(z, R, platform);
    }

    arma::vec x_est = tracker.getState();
    double pos_err = arma::norm(x_est.subvec(0, 2) - x_true.subvec(0, 2));
    double vel_err = arma::norm(x_est.subvec(3, 5) - x_true.subvec(3, 5));

    EXPECT_LT(pos_err, 50.0);
    EXPECT_LT(vel_err, 5.0);
}

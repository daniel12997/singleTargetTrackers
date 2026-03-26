// tests/e2e/test_e2e_linear.cpp
// End-to-end linear tracking: KF/EKF/UKF + ConstantVelocity + CartesianPosition/AzElRange in NED
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <stt/filters/kalman_filter.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/filters/unscented_kalman_filter.hpp>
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

// E2E test for KF + CV + CartesianPosition in NED
TEST(E2ELinearTrackingTest, KFCartesianPositionNED) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 0.1;

    KalmanFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    // True constant velocity motion
    arma::vec x_true = {0, 0, 0, 20, 15, -5};

    // Initialize with noisy estimate
    tracker.setState({5, -5, 2, 18, 16, -4}, arma::eye(6, 6) * 100.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 10.0;
    arma::arma_rng::set_seed(42);

    std::vector<arma::vec> true_states;
    std::vector<arma::vec> est_states;

    for (arma::uword k = 0; k < 100; ++k) {
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 0.1;
        true_states.push_back(x_true);

        tracker.predict(0.1);
        tracker.update(x_true.subvec(0, 2) + arma::randn(3) * std::sqrt(10.0), R, platform);
        est_states.push_back(tracker.getState());
    }

    // Compute RMSE over final 30 steps
    double rmse_pos = 0.0, rmse_vel = 0.0;
    for (arma::uword k = 70; k < 100; ++k) {
        arma::vec pos_err = est_states[k].subvec(0, 2) - true_states[k].subvec(0, 2);
        arma::vec vel_err = est_states[k].subvec(3, 5) - true_states[k].subvec(3, 5);
        rmse_pos += arma::dot(pos_err, pos_err);
        rmse_vel += arma::dot(vel_err, vel_err);
    }
    rmse_pos = std::sqrt(rmse_pos / 30.0);
    rmse_vel = std::sqrt(rmse_vel / 30.0);

    EXPECT_LT(rmse_pos, 5.0);
    EXPECT_LT(rmse_vel, 2.0);
}

// E2E test for EKF + CV + AzElRange in NED
TEST(E2ELinearTrackingTest, EKFAzElRangeNED) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 0.5;

    EKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    // True motion: moving northeast, descending
    arma::vec x_true = {1000, 500, -100, 30, 20, 5};
    tracker.setState({1050, 450, -120, 28, 22, 4}, arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.0001, 0.0001, 25.0}));
    arma::arma_rng::set_seed(42);

    std::vector<double> filtered_nees, filtered_rmse;

    for (arma::uword k = 0; k < 100; ++k) {
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 0.1;

        double range = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0) + x_true(1)*x_true(1)));

        arma::vec z = {
            az + arma::randn() * 0.01,
            el + arma::randn() * 0.01,
            range + arma::randn() * 5.0
        };

        tracker.predict(0.1);
        tracker.update(z, R, platform);

        // Compute NEES for final 30 steps
        if (k >= 70) {
            arma::vec x_est = tracker.getState();
            arma::mat P_est = tracker.getCovariance();
            arma::vec err = x_est - x_true;
            arma::mat P_inv = arma::inv(P_est);
            double nees = arma::dot(err, P_inv * err);
            filtered_nees.push_back(nees);

            double pos_err = arma::norm(x_est.subvec(0, 2) - x_true.subvec(0, 2));
            filtered_rmse.push_back(pos_err);
        }
    }

    // ANEES should be around DOF=6, chi-squared critical value ~12.6 for 30 samples
    double anees = 0.0;
    for (double n : filtered_nees) anees += n;
    anees /= static_cast<double>(filtered_nees.size());
    EXPECT_GT(anees, 2.0);
    EXPECT_LT(anees, 20.0);

    // RMSE on position
    double rmse = 0.0;
    for (double r : filtered_rmse) rmse += r * r;
    rmse = std::sqrt(rmse / static_cast<double>(filtered_rmse.size()));
    EXPECT_LT(rmse, 50.0);
}

// E2E test for UKF + CV + AzElRange in NED
TEST(E2ELinearTrackingTest, UKFAzElRangeNED) {
    UKFParams<ConstantVelocity3D<>> params;
    params.q = 0.5;

    UKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    // True motion
    arma::vec x_true = {2000, 1000, -200, 25, 15, 3};
    tracker.setState({2100, 950, -220, 23, 17, 2}, arma::eye(6, 6) * 400.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.0001, 0.0001, 25.0}));
    arma::arma_rng::set_seed(42);

    double final_pos_err = 0.0;

    for (arma::uword k = 0; k < 100; ++k) {
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 0.1;

        double range = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0) + x_true(1)*x_true(1)));

        arma::vec z = {
            az + arma::randn() * 0.01,
            el + arma::randn() * 0.01,
            range + arma::randn() * 5.0
        };

        tracker.predict(0.1);
        tracker.update(z, R, platform);

        if (k == 99) {
            arma::vec x_est = tracker.getState();
            final_pos_err = arma::norm(x_est.subvec(0, 2) - x_true.subvec(0, 2));
        }
    }

    EXPECT_LT(final_pos_err, 60.0);
}

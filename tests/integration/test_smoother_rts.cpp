#include <gtest/gtest.h>

#include <stt/smoothers/kalman_smoother.hpp>
#include <stt/smoothers/extended_kalman_smoother.hpp>
#include <stt/smoothers/unscented_kalman_smoother.hpp>
#include <stt/filters/kalman_filter.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/filters/unscented_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>

using namespace stt;

// Integration test: RTS backward pass maintains error reduction
TEST(SmootherIntegrationTest, KFRTSBackwardPass) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 0.1;
    params.enableSmoothing = true;

    KalmanFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
    arma::vec x_true = {0, 0, 0, 1, 0, 0};
    tracker.setState(x_true + arma::vec({10, 10, 10, 0.5, 0.5, 0.5}), arma::eye(6, 6) * 100.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 1.0;

    arma::arma_rng::set_seed(123);
    for (int k = 0; k < 100; ++k) {
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 0.1;
        tracker.predict(0.1);
        tracker.update(x_true.subvec(0, 2) + arma::randn(3) * 1.0, R, platform);
    }

    TrackHistory history = tracker.getTrackHistory();
    EXPECT_GT(history.size(), 0u);

    KalmanSmoother smoother;
    TrackHistory smoothed = smoother.smooth(history);

    // Compute RMSE for filtered vs smoothed
    double filtered_rmse = 0, smoothed_rmse = 0;
    for (size_t k = 0; k < history.size(); ++k) {
        // Recompute true state at step k
        arma::vec x_k = {0, 0, 0, 1, 0, 0};
        for (size_t j = 0; j < k; ++j) {
            x_k.subvec(0, 2) += x_k.subvec(3, 5) * 0.1;
        }
        arma::vec err_f = history[k].x_filtered - x_k;
        arma::vec err_s = smoothed[k].x_filtered - x_k;
        filtered_rmse += arma::dot(err_f, err_f);
        smoothed_rmse += arma::dot(err_s, err_s);
    }
    filtered_rmse = std::sqrt(filtered_rmse / static_cast<double>(history.size()));
    smoothed_rmse = std::sqrt(smoothed_rmse / static_cast<double>(history.size()));

    // Smoothed should be better (lower RMSE)
    EXPECT_LT(smoothed_rmse, filtered_rmse * 1.01);  // Allow 1% tolerance for numerical effects
}

TEST(SmootherIntegrationTest, EKFRTSBackwardPass) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 0.1;
    params.enableSmoothing = true;

    EKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    arma::vec x_true = {100, 100, -10, 1, 0, 0};
    tracker.setState(x_true + arma::vec({5, 5, 1, 0.1, 0.1, 0.1}), arma::eye(6, 6) * 50.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.01, 0.01, 1.0}));

    arma::arma_rng::set_seed(456);
    for (int k = 0; k < 50; ++k) {
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 0.1;
        tracker.predict(0.1);

        double r = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0)+x_true(1)*x_true(1)));

        tracker.update({az + 0.01 * arma::randn(), el + 0.01 * arma::randn(), r + 1.0 * arma::randn()}, R, platform);
    }

    TrackHistory history = tracker.getTrackHistory();
    EXPECT_GT(history.size(), 0u);

    ExtendedKalmanSmoother smoother;
    TrackHistory smoothed = smoother.smooth(history);

    // Verify smoothed covariance trace is smaller
    double filtered_trace = 0, smoothed_trace = 0;
    for (size_t k = 0; k < history.size(); ++k) {
        filtered_trace += arma::trace(history[k].P_filtered);
        smoothed_trace += arma::trace(smoothed[k].P_filtered);
    }

    EXPECT_LT(smoothed_trace, filtered_trace * 1.01);
}

TEST(SmootherIntegrationTest, UKFRTSBackwardPass) {
    // Integration test: Build a realistic TrackHistory for UKF smoother
    // and verify RTS backward pass produces sensible results
    UnscentedKalmanSmoother smoother;
    TrackHistory history;

    // Simulate 40 time steps with realistic motion
    const double dt = 0.1;
    arma::vec x_true = {100, 50, -10, 5, 3, -1};  // State: [pos, vel]

    for (int k = 0; k < 40; ++k) {
        // Propagate true state
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * dt;

        TrackPoint pt;
        pt.timestamp = k * dt;

        // Predicted state (from constant velocity propagation)
        pt.x_predicted = x_true + arma::vec({0.1, 0.1, -0.05, 0.01, 0.01, -0.005});
        pt.P_predicted = arma::eye(6, 6) * (5.0 + k * 0.5);

        // Filtered state (measurement update improves it)
        pt.x_filtered = pt.x_predicted * 0.98 + x_true * 0.02;
        pt.P_filtered = arma::eye(6, 6) * (4.0 + k * 0.4);

        // Realistic cross-covariance (correlation between consecutive predictions)
        if (k > 0) {
            // Upper-left: position block correlates well
            // Lower-right: velocity block has some decay
            arma::mat P_cross = arma::zeros(6, 6);
            P_cross.submat(0, 0, 2, 2) = arma::eye(3, 3) * 4.0;
            P_cross.submat(3, 3, 5, 5) = arma::eye(3, 3) * 3.8;
            P_cross.submat(0, 3, 2, 5) = arma::eye(3, 3) * 0.5;  // Coupling
            P_cross.submat(3, 0, 5, 2) = arma::eye(3, 3) * 0.5;
            pt.P_cross = P_cross;
            pt.hasCrossCovariance = true;
        } else {
            pt.P_cross = pt.P_predicted;
            pt.hasCrossCovariance = false;
        }

        // State transition Jacobian for CV model
        pt.F = arma::eye(6, 6);
        pt.F(0, 3) = dt;
        pt.F(1, 4) = dt;
        pt.F(2, 5) = dt;
        pt.hasJacobian = true;

        history.push_back(pt);
    }

    EXPECT_EQ(history.size(), 40u);

    // Run UKF smoother
    TrackHistory smoothed = smoother.smooth(history);

    // Verify output dimensions and size
    EXPECT_EQ(smoothed.size(), 40u);
    EXPECT_EQ(smoothed[0].x_filtered.n_rows, 6u);
    EXPECT_EQ(smoothed[0].P_filtered.n_rows, 6u);
    EXPECT_EQ(smoothed[0].P_filtered.n_cols, 6u);

    // Verify smoothed states are finite
    for (size_t k = 0; k < smoothed.size(); ++k) {
        EXPECT_TRUE(smoothed[k].x_filtered.is_finite());
        EXPECT_TRUE(smoothed[k].P_filtered.is_finite());
    }

    // Verify that smoothed covariances don't blow up
    // (should be reasonable multiples of filtered covariances)
    for (size_t k = 0; k < history.size(); ++k) {
        double filtered_trace = arma::trace(history[k].P_filtered);
        double smoothed_trace = arma::trace(smoothed[k].P_filtered);
        // Smoothed should not be drastically larger
        EXPECT_LT(smoothed_trace, filtered_trace * 2.0)
            << "Smoothed covariance at k=" << k << " exploded";
        // Smoothed should be non-negative
        EXPECT_GT(smoothed_trace, 0.0);
    }

    // Verify backward pass consistency: smoothed error at later time
    // should not be worse than filtered by a large margin
    double filtered_err_sum = 0, smoothed_err_sum = 0;
    for (size_t k = 20; k < 40; ++k) {
        // Reconstruct expected truth for comparison
        arma::vec x_k = {100, 50, -10, 5, 3, -1};
        for (size_t j = 0; j < k; ++j) {
            x_k.subvec(0, 2) += x_k.subvec(3, 5) * dt;
        }

        arma::vec err_f = history[k].x_filtered.subvec(0, 2) - x_k.subvec(0, 2);
        arma::vec err_s = smoothed[k].x_filtered.subvec(0, 2) - x_k.subvec(0, 2);
        filtered_err_sum += arma::norm(err_f);
        smoothed_err_sum += arma::norm(err_s);
    }

    // Smoothed should not be dramatically worse than filtered
    // (may not improve much on synthetic linear motion, but shouldn't diverge)
    EXPECT_LT(smoothed_err_sum, filtered_err_sum * 1.2);
}

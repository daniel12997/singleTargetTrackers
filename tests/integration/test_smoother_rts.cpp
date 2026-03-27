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
    // Integration test: Build synthetic TrackHistory for UKF smoother
    // and verify RTS backward pass produces sensible results
    UnscentedKalmanSmoother smoother;
    TrackHistory history;

    // Simulate 40 time steps with constant velocity motion
    const double dt = 0.1;
    const double q = 0.01;  // Small process noise for stable CV model
    arma::mat Q = arma::eye(6, 6) * q;

    // CV transition matrix
    arma::mat F = arma::eye(6, 6);
    F(0, 3) = dt; F(1, 4) = dt; F(2, 5) = dt;

    // Start with identity covariance and perfect state estimate
    arma::vec x_state = {100, 50, -10, 5, 3, -1};
    arma::mat P_cov = arma::eye(6, 6) * 1.0;

    for (int k = 0; k < 40; ++k) {
        TrackPoint pt;
        pt.timestamp = k * dt;
        pt.F = F;
        pt.hasJacobian = true;

        // Store current state/covariance as filtered
        pt.x_filtered = x_state;
        pt.P_filtered = P_cov;

        // Predict: x_{k+1|k} = F * x_{k|k}
        arma::vec x_predicted = F * x_state;
        arma::mat P_predicted = F * P_cov * F.t() + Q;

        pt.x_predicted = x_predicted;
        pt.P_predicted = P_predicted;

        // Cross-covariance: P_{k,k+1} = F * P_{k|k}
        pt.P_cross = F * P_cov;
        pt.hasCrossCovariance = true;

        // For next iteration: simulate a small update
        // filtered = predicted (no measurement) - just propagate forward
        x_state = x_predicted;
        P_cov = P_predicted;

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

    // Verify smoothed states and covariances are finite
    for (size_t k = 0; k < smoothed.size(); ++k) {
        EXPECT_TRUE(smoothed[k].x_filtered.is_finite());
        EXPECT_TRUE(smoothed[k].P_filtered.is_finite());
        EXPECT_GT(arma::trace(smoothed[k].P_filtered), 0.0);
    }

    // Verify covariances don't blow up (basic sanity check)
    // For a stable backward pass with proper P_cross, smoothed covariance
    // should not exceed filtered by large amounts
    double max_ratio = 0.0;
    for (size_t k = 0; k < history.size(); ++k) {
        double filtered_trace = arma::trace(history[k].P_filtered);
        double smoothed_trace = arma::trace(smoothed[k].P_filtered);
        double ratio = smoothed_trace / filtered_trace;
        max_ratio = std::max(max_ratio, ratio);
    }

    // With proper cross-covariance, backward pass should not blow up
    // Allow some numerical slack
    EXPECT_LT(max_ratio, 5.0)
        << "Smoothed covariance trace ratio " << max_ratio << " is too large";
}

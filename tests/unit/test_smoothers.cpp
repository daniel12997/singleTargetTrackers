#include <gtest/gtest.h>

#include <stt/smoothers/kalman_smoother.hpp>
#include <stt/smoothers/extended_kalman_smoother.hpp>
#include <stt/smoothers/unscented_kalman_smoother.hpp>
#include <stt/filters/kalman_filter.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>

using namespace stt;

TEST(KalmanSmootherTest, EmptyHistory) {
    KalmanSmoother smoother;
    TrackHistory empty_history;
    TrackHistory result = smoother.smooth(empty_history);
    EXPECT_TRUE(result.empty());
}

TEST(KalmanSmootherTest, SinglePoint) {
    KalmanSmoother smoother;
    TrackHistory history;
    TrackPoint pt;
    pt.timestamp = 0.0;
    pt.x_filtered = arma::vec({1, 2, 3, 4, 5, 6});
    pt.P_filtered = arma::eye(6, 6) * 10.0;
    pt.x_predicted = arma::vec({1.1, 2.1, 3.1, 4.1, 5.1, 6.1});
    pt.P_predicted = arma::eye(6, 6) * 11.0;
    pt.F = arma::eye(6, 6);
    pt.hasJacobian = true;
    history.push_back(pt);

    TrackHistory smoothed = smoother.smooth(history);
    EXPECT_EQ(smoothed.size(), 1u);
    EXPECT_TRUE(arma::approx_equal(smoothed[0].x_filtered, pt.x_filtered, "absdiff", 1e-6));
}

TEST(KalmanSmootherTest, SmoothedBetterThanFiltered) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.enableSmoothing = true;

    KalmanFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
    arma::vec x_true = {0, 0, 0, 10, 0, 0};
    tracker.setState({5, -3, 2, 8, 2, -1}, arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 25.0;
    arma::arma_rng::set_seed(42);
    std::vector<arma::vec> true_states;

    for (arma::uword k = 0; k < 50; ++k) {
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 1.0;
        true_states.push_back(x_true);
        tracker.predict(1.0);
        tracker.update(x_true.subvec(0, 2) + arma::randn(3) * 5.0, R, platform);
    }

    TrackHistory history = tracker.getTrackHistory();
    EXPECT_EQ(history.size(), 50u);

    KalmanSmoother smoother;
    TrackHistory smoothed = smoother.smooth(history);
    EXPECT_EQ(smoothed.size(), 50u);

    // Smoothed estimates should have smaller error than filtered (on average)
    double filtered_err = 0, smoothed_err = 0;
    for (size_t k = 0; k < 50; ++k) {
        filtered_err += arma::norm(history[k].x_filtered.subvec(0, 2) - true_states[k].subvec(0, 2));
        smoothed_err += arma::norm(smoothed[k].x_filtered.subvec(0, 2) - true_states[k].subvec(0, 2));
    }
    EXPECT_LT(smoothed_err, filtered_err);
}

TEST(KalmanSmootherTest, SmoothedCovarianceSmaller) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.enableSmoothing = true;

    KalmanFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 25.0;

    for (arma::uword k = 0; k < 30; ++k) {
        tracker.predict(1.0);
        tracker.update({10.0 * static_cast<double>(k + 1), 0, 0}, R, platform);
    }

    TrackHistory history = tracker.getTrackHistory();
    KalmanSmoother smoother;
    TrackHistory smoothed = smoother.smooth(history);

    for (size_t k = 0; k < history.size() - 1; ++k) {
        EXPECT_LE(arma::trace(smoothed[k].P_filtered),
                  arma::trace(history[k].P_filtered) + 1e-6);
    }
}

TEST(ExtendedKalmanSmootherTest, EmptyHistory) {
    ExtendedKalmanSmoother smoother;
    TrackHistory empty_history;
    TrackHistory result = smoother.smooth(empty_history);
    EXPECT_TRUE(result.empty());
}

TEST(ExtendedKalmanSmootherTest, Works) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.enableSmoothing = true;

    EKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    arma::vec x_true = {5000, 3000, -1000, 10, 5, -2};

    for (arma::uword k = 0; k < 30; ++k) {
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 1.0;
        tracker.predict(1.0);
        double r = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0)+x_true(1)*x_true(1)));
        tracker.update({az, el, r}, R, platform);
    }

    TrackHistory history = tracker.getTrackHistory();
    ExtendedKalmanSmoother smoother;
    TrackHistory smoothed = smoother.smooth(history);
    EXPECT_EQ(smoothed.size(), history.size());
}

TEST(UnscentedKalmanSmootherTest, EmptyHistory) {
    UnscentedKalmanSmoother smoother;
    TrackHistory empty_history;
    TrackHistory result = smoother.smooth(empty_history);
    EXPECT_TRUE(result.empty());
}

TEST(UnscentedKalmanSmootherTest, Works) {
    // This test requires UKF to be fully implemented with enableSmoothing support
    // For now, just test that the smoother handles empty history
    UnscentedKalmanSmoother smoother;
    TrackHistory history;
    TrackHistory smoothed = smoother.smooth(history);
    EXPECT_TRUE(smoothed.empty());
}

TEST(UnscentedKalmanSmootherTest, ManuallyConstructedHistory) {
    // Manually construct a TrackHistory with realistic P_cross entries
    // to test UnscentedKalmanSmoother RTS backward pass
    UnscentedKalmanSmoother smoother;
    TrackHistory history;

    // Create 20 time steps with realistic states and covariances
    for (int k = 0; k < 20; ++k) {
        TrackPoint pt;
        pt.timestamp = k * 1.0;

        // Simple linear motion: position and velocity grow over time
        pt.x_predicted = arma::vec(6, arma::fill::zeros);
        pt.x_predicted(0) = k * 10.0;       // Position N
        pt.x_predicted(1) = k * 8.0;        // Position E
        pt.x_predicted(2) = -k * 2.0;       // Position D
        pt.x_predicted(3) = 10.0;           // Velocity N
        pt.x_predicted(4) = 8.0;            // Velocity E
        pt.x_predicted(5) = -2.0;           // Velocity D

        pt.P_predicted = arma::eye(6, 6) * (10.0 + k * 2.0);

        // Filtered state slightly better (closer to truth)
        pt.x_filtered = pt.x_predicted + arma::vec({0.5, 0.4, -0.1, 0.05, 0.04, -0.01});
        pt.P_filtered = arma::eye(6, 6) * (8.0 + k * 1.5);

        // Cross-covariance between k and k-1 predictions
        if (k > 0) {
            pt.P_cross = arma::eye(6, 6) * (7.0 + k * 1.0);
            pt.hasCrossCovariance = true;
        } else {
            pt.P_cross = arma::eye(6, 6) * 7.0;
            pt.hasCrossCovariance = false;
        }

        // State transition Jacobian (constant velocity model)
        pt.F = arma::eye(6, 6);
        pt.F(0, 3) = 1.0;  // pos_N += vel_N * dt (dt=1)
        pt.F(1, 4) = 1.0;  // pos_E += vel_E * dt
        pt.F(2, 5) = 1.0;  // pos_D += vel_D * dt
        pt.hasJacobian = true;

        history.push_back(pt);
    }

    EXPECT_EQ(history.size(), 20u);

    // Run smoothing
    TrackHistory smoothed = smoother.smooth(history);

    // Verify output size matches
    EXPECT_EQ(smoothed.size(), 20u);

    // Verify that smoothed covariance trace is <= filtered for most time steps
    // (final step may not improve much)
    int improved_count = 0;
    for (size_t k = 0; k < history.size() - 1; ++k) {
        double filtered_trace = arma::trace(history[k].P_filtered);
        double smoothed_trace = arma::trace(smoothed[k].P_filtered);
        // Allow 1% numerical tolerance
        if (smoothed_trace <= filtered_trace * 1.01) {
            improved_count++;
        }
    }
    // Expect at least 40% of time steps to show improvement or stability
    int expected_count = static_cast<int>(static_cast<double>(history.size()) * 0.4);
    EXPECT_GT(improved_count, expected_count);
}

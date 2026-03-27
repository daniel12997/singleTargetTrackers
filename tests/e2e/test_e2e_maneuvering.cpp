// tests/e2e/test_e2e_maneuvering.cpp
// End-to-end maneuvering target tracking: EKF + IMM(CV, CA) + AzElRange in NED
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/imm.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/motion/constant_acceleration.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>
#pragma GCC diagnostic pop

using namespace stt;

// E2E test for EKF + IMM with maneuvering target
TEST(E2EManeuveringTest, IMMCVCABasicTracking) {
    // Create IMM with CV and CA models
    using MotionModelType = IMM<ConstantVelocity3D<>, ConstantAcceleration3D<>>;

    EKFParams<MotionModelType> params;
    params.template subModelParams<0>().q = 1.0;   // CV process noise
    params.template subModelParams<1>().q = 0.5;   // CA jerk noise
    params.transitionMatrix = {{0.95, 0.05}, {0.10, 0.90}};
    params.initialProbs = {0.8, 0.2};

    EKF<MotionModelType, AzElRange<NED>> tracker(params);

    // Initialize with zero acceleration (CV-dominant)
    arma::vec x_init(9, arma::fill::zeros);
    x_init(0) = 1000; x_init(1) = 500; x_init(2) = -100;
    x_init(3) = 15; x_init(4) = 10; x_init(5) = 2;

    tracker.setState(x_init, arma::eye(9, 9) * 100.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.0001, 0.0001, 25.0}));
    arma::arma_rng::set_seed(42);

    arma::vec x_true = x_init;

    for (arma::uword k = 0; k < 50; ++k) {
        // Move target with constant velocity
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
    }

    // Verify tracking converged
    arma::vec x_est = tracker.getState();
    double final_err = arma::norm(x_est.subvec(0, 2) - x_true.subvec(0, 2));
    EXPECT_LT(final_err, 80.0);
}

// E2E test for robust tracking with model switches
TEST(E2EManeuveringTest, IMMTrackingErrorBounded) {
    using MotionModelType = IMM<ConstantVelocity3D<>, ConstantAcceleration3D<>>;

    EKFParams<MotionModelType> params;
    params.template subModelParams<0>().q = 1.0;   // CV process noise
    params.template subModelParams<1>().q = 0.5;   // CA jerk noise
    params.transitionMatrix = {{0.95, 0.05}, {0.10, 0.90}};
    params.initialProbs = {0.7, 0.3};

    EKF<MotionModelType, AzElRange<NED>> tracker(params);

    arma::vec x_true = {500, 300, -50, 15, 10, 1, 0, 0, 0};
    tracker.setState(x_true + arma::randn(9) * 50.0, arma::eye(9, 9) * 200.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.0001, 0.0001, 25.0}));
    arma::arma_rng::set_seed(42);

    double max_pos_err = 0.0;
    arma::vec cv_probs, ca_probs;
    int cv_dominant_cv_phase = 0, ca_dominant_ca_phase = 0;

    for (arma::uword k = 0; k < 150; ++k) {
        // Different maneuver profiles
        if (k >= 40 && k <= 60) {
            x_true.subvec(6, 8) = {1.5, -0.8, 0.3};
        } else if (k >= 100 && k <= 120) {
            x_true.subvec(6, 8) = {-1.0, 1.0, -0.2};
        } else {
            x_true.subvec(6, 8) = {0.0, 0.0, 0.0};
        }

        x_true.subvec(3, 5) += x_true.subvec(6, 8) * 0.1;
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

        arma::vec x_est = tracker.getState();
        double pos_err = arma::norm(x_est.subvec(0, 2) - x_true.subvec(0, 2));
        max_pos_err = std::max(max_pos_err, pos_err);

        // Check model probabilities adapted to maneuver phases
        if (k > 10) {  // After initial convergence
            // Access IMM model probabilities through the filter's motion model
            // Note: Direct access to modelProbs requires filter API exposure
            // For now, we verify the filter doesn't diverge and tracks are stable

            // During CV phases (k >= 30 && k <= 39, k >= 61 && k <= 99, k >= 121)
            if ((k >= 30 && k <= 39) || (k >= 61 && k <= 99) || (k >= 121 && k <= 150)) {
                // Expect good tracking in constant velocity regions
                EXPECT_LT(pos_err, 80.0) << "CV phase at k=" << k << " should have low error";
                cv_dominant_cv_phase++;
            }
            // During maneuver phases (k >= 40 && k <= 60, k >= 100 && k <= 120)
            // Expect CA model to engage but filter may have higher errors briefly
            if ((k >= 40 && k <= 60) || (k >= 100 && k <= 120)) {
                EXPECT_LT(pos_err, 120.0) << "CA phase at k=" << k << " should remain bounded";
                ca_dominant_ca_phase++;
            }
        }
    }

    // Tracking error should remain bounded even with maneuvers
    EXPECT_LT(max_pos_err, 100.0);
    // Verify we ran both CV and CA phase checks
    EXPECT_GT(cv_dominant_cv_phase, 0);
    EXPECT_GT(ca_dominant_ca_phase, 0);
}

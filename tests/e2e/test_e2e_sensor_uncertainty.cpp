// tests/e2e/test_e2e_sensor_uncertainty.cpp
// End-to-end sensor uncertainty: EKF + CV + AzElRange with MeasNoiseProp and AugmentedState
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/covariance_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>
#pragma GCC diagnostic pop

using namespace stt;

// E2E test with AugmentedState sensor uncertainty
TEST(E2ESensorUncertaintyTest, AugmentedStateHandlesSensorNoise) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 0.5;
    params.initialSensorCov = arma::eye(3, 3) * 50.0;

    using AugStateType = AugmentedState<3>;

    EKF<ConstantVelocity3D<>, AzElRange<NED>, AugStateType> tracker(params);

    // True state: 6D position/velocity
    arma::vec x_true = {1000, 500, -100, 20, 10, 2};

    // Initialize with uncertainty
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x_true + arma::randn(6) * 20.0, P0);

    // Platform with 3D augmented sensor position state
    CovariancePlatform<AugStateType> platform({0, 0, 0}, {0, 0, 0}, arma::eye(3, 3) * 50.0);

    // Base measurement noise
    arma::mat R = arma::diagmat(arma::vec({0.0001, 0.0001, 25.0}));

    arma::arma_rng::set_seed(42);
    std::vector<double> covariance_trace;

    for (arma::uword k = 0; k < 80; ++k) {
        // Evolve true state with constant velocity
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 0.1;

        // Generate measurement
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

        arma::mat P = tracker.getCovariance();
        covariance_trace.push_back(arma::trace(P));
    }

    // Covariance should remain bounded and not diverge
    double final_trace = covariance_trace.back();
    EXPECT_LT(final_trace, 5000.0);
    EXPECT_GT(final_trace, 10.0);

    // Check that early and late covariance traces don't diverge too much
    double early_avg = 0.0;
    for (arma::uword i = 0; i < 10; ++i) early_avg += covariance_trace[i];
    early_avg /= 10.0;

    double late_avg = 0.0;
    for (arma::uword i = 70; i < 80; ++i) late_avg += covariance_trace[i];
    late_avg /= 10.0;

    // Ratio should be reasonable (not massive growth)
    EXPECT_LT(late_avg / early_avg, 3.0);
}

// E2E test with CovariancePlatform (measurement noise propagation)
TEST(E2ESensorUncertaintyTest, CovariancePlatformMeasNoiseTracking) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 0.5;

    EKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    arma::vec x_true = {800, 600, -150, 25, 15, 3};
    tracker.setState(x_true + arma::randn(6) * 30.0, arma::eye(6, 6) * 150.0);

    // Platform with covariance-augmented sensor uncertainty
    arma::vec sensor_std = {0.005, 0.005, 15.0};  // Azimuth, elevation, range std devs
    CovariancePlatform<MeasNoiseProp> platform({0, 0, 0}, {0, 0, 0}, arma::diagmat(sensor_std % sensor_std));

    arma::mat R = arma::diagmat(sensor_std % sensor_std);  // Base R

    arma::arma_rng::set_seed(42);
    std::vector<arma::vec> est_states;

    for (arma::uword k = 0; k < 100; ++k) {
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 0.1;

        double range = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0) + x_true(1)*x_true(1)));

        arma::vec z = {
            az + arma::randn() * 0.005,
            el + arma::randn() * 0.005,
            range + arma::randn() * 15.0
        };

        tracker.predict(0.1);
        tracker.update(z, R, platform);
        est_states.push_back(tracker.getState());
    }

    // Track convergence: final error should be small
    arma::vec x_est_final = est_states.back();
    double pos_err = arma::norm(x_est_final.subvec(0, 2) - x_true.subvec(0, 2));
    double vel_err = arma::norm(x_est_final.subvec(3, 5) - x_true.subvec(3, 5));

    EXPECT_LT(pos_err, 60.0);
    EXPECT_LT(vel_err, 10.0);
}

// E2E test comparing AugmentedState vs CovariancePlatform robustness
TEST(E2ESensorUncertaintyTest, BothApproachesRobust) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 0.5;

    using AugStateType = AugmentedState<3>;

    params.initialSensorCov = arma::eye(3, 3) * 50.0;
    EKF<ConstantVelocity3D<>, AzElRange<NED>, AugStateType> aug_tracker(params);

    EKFParams<ConstantVelocity3D<>> params2;
    params2.q = 0.5;
    EKF<ConstantVelocity3D<>, AzElRange<NED>> cov_tracker(params2);

    arma::vec x_true = {1200, 400, -80, 18, 12, 4};

    aug_tracker.setState(x_true + arma::randn(6) * 25.0, arma::eye(6, 6) * 120.0);
    cov_tracker.setState(x_true + arma::randn(6) * 25.0, arma::eye(6, 6) * 120.0);

    CovariancePlatform<AugStateType> aug_platform({0, 0, 0}, {0, 0, 0}, arma::eye(3, 3) * 50.0);

    arma::mat R = arma::diagmat(arma::vec({0.000025, 0.000025, 225.0}));

    arma::arma_rng::set_seed(42);
    std::vector<arma::vec> aug_estimates, cov_estimates;

    for (arma::uword k = 0; k < 100; ++k) {
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 0.1;

        double range = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0) + x_true(1)*x_true(1)));

        arma::vec z = {
            az + arma::randn() * 0.005,
            el + arma::randn() * 0.005,
            range + arma::randn() * 15.0
        };

        aug_tracker.predict(0.1);
        aug_tracker.update(z, R, aug_platform);
        aug_estimates.push_back(aug_tracker.getState());

        TruthPlatform truth_platform({0, 0, 0});
        cov_tracker.predict(0.1);
        cov_tracker.update(z, R, truth_platform);
        cov_estimates.push_back(cov_tracker.getState());
    }

    // Both approaches should produce reasonable tracking
    arma::vec aug_final_err = aug_estimates.back().subvec(0, 2) - x_true.subvec(0, 2);
    arma::vec cov_final_err = cov_estimates.back().subvec(0, 2) - x_true.subvec(0, 2);

    double aug_pos_err = arma::norm(aug_final_err);
    double cov_pos_err = arma::norm(cov_final_err);

    EXPECT_LT(aug_pos_err, 80.0);
    EXPECT_LT(cov_pos_err, 80.0);
}

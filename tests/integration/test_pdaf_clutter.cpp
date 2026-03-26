// tests/integration/test_pdaf_clutter.cpp
// Integration tests for PDAF in clutter scenarios.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <stt/filters/pdaf.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>
#pragma GCC diagnostic pop

using namespace stt;

TEST(IntegrationPDAFClutter, TrackingWithClutter) {
    // Test PDAF tracking with simulated clutter
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.detectionProbability = 0.95;
    params.clutterDensity = 1e-6;
    params.pdaGateThreshold = 9.21;

    PDAF<EKF<ConstantVelocity3D<>, AzElRange<NED>>> tracker(params);

    arma::vec x_true = {5000, 3000, -1000, 10, 5, -2};
    arma::vec x0 = {5100, 2900, -1050, 8, 7, 0};
    arma::mat P0 = arma::diagmat(arma::vec({500, 500, 500, 50, 50, 50}));
    tracker.setState(x0, P0);

    double dt = 1.0;
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    TruthPlatform platform({0, 0, 0});

    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 50; ++k) {
        x_true(0) += x_true(3) * dt;
        x_true(1) += x_true(4) * dt;
        x_true(2) += x_true(5) * dt;

        // Compute expected measurement
        double r = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0)+x_true(1)*x_true(1)));
        arma::vec z_true = {az, el, r};

        // Add measurement noise
        z_true += arma::randn(3) % arma::vec({0.01, 0.01, 5.0});

        // Simulate clutter returns (roughly 2-3 per scan in the gate)
        std::vector<arma::vec> candidates;

        // Add true target measurement if detected (90% probability)
        if (arma::randu() < 0.9) {
            candidates.push_back(z_true);
        }

        // Add clutter returns uniformly in measurement space
        arma::uword num_clutter = static_cast<arma::uword>(std::floor(arma::randu() * 3.0));
        for (arma::uword i = 0; i < num_clutter; ++i) {
            arma::vec clutter = {
                arma::randu() * 2.0 - 1.0,        // az in [-1, 1]
                arma::randu() * 2.0 - 1.0,        // el in [-1, 1]
                arma::randu() * 500.0 + 4000.0    // r in [4000, 4500]
            };
            candidates.push_back(clutter);
        }

        tracker.predict(dt);
        if (!candidates.empty()) {
            tracker.updatePDA(candidates, R, platform);
        } else {
            // Missed detection
            tracker.updatePDA({}, R, platform);
        }
    }

    arma::vec x_est = tracker.getState();

    // PDAF should maintain reasonable estimate even with clutter
    double pos_err = arma::norm(x_est.subvec(0, 2) - x_true.subvec(0, 2));
    EXPECT_LT(pos_err, 200.0);  // Relaxed threshold due to clutter

    EXPECT_TRUE(x_est.is_finite());
}

TEST(IntegrationPDAFMissedDetections, HandlesGaps) {
    // Test PDAF with extended missed detections
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.detectionProbability = 0.85;
    params.clutterDensity = 1e-7;
    params.pdaGateThreshold = 9.21;

    PDAF<EKF<ConstantVelocity3D<>, AzElRange<NED>>> tracker(params);

    arma::vec x_true = {5000, 3000, -1000, 10, 5, -2};
    arma::vec x0 = {5050, 2950, -1050, 10, 5, -2};
    arma::mat P0 = arma::diagmat(arma::vec({100, 100, 100, 10, 10, 10}));
    tracker.setState(x0, P0);

    double dt = 1.0;
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    TruthPlatform platform({0, 0, 0});

    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 40; ++k) {
        x_true(0) += x_true(3) * dt;
        x_true(1) += x_true(4) * dt;
        x_true(2) += x_true(5) * dt;

        double r = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0)+x_true(1)*x_true(1)));

        // Create candidate with possible missed detection
        std::vector<arma::vec> candidates;
        if (arma::randu() < 0.85) {  // 85% detection probability
            arma::vec z = {az, el, r};
            z += arma::randn(3) % arma::vec({0.001, 0.001, 5.0});
            candidates.push_back(z);
        }

        tracker.predict(dt);
        tracker.updatePDA(candidates, R, platform);
    }

    arma::vec x_est = tracker.getState();
    EXPECT_TRUE(x_est.is_finite());

    // Should still maintain approximate track
    double pos_err = arma::norm(x_est.subvec(0, 2) - x_true.subvec(0, 2));
    EXPECT_LT(pos_err, 100.0);
}

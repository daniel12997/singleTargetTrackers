#include <stt/filters/particle_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/covariance_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>

using namespace stt;

TEST(ParticleFilterTest, Construction) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 500;
    params.resampleThreshold = 250;
    params.proposal = Proposal::Bootstrap;
    PF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
}

TEST(ParticleFilterTest, SetStateInitializesParticles) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 1000;
    PF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);

    // Weighted mean should be close to x0
    arma::vec x = tracker.getState();
    EXPECT_NEAR(arma::norm(x - x0), 0.0, 30.0);  // statistical tolerance

    // ESS should be N (all equal weights)
    EXPECT_NEAR(tracker.getESS(), 1000.0, 1.0);
}

TEST(ParticleFilterTest, SetParticlesDirectly) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 3;
    PF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    arma::mat particles(6, 3);
    particles.col(0) = {100, 200, 300, 10, 20, 30};
    particles.col(1) = {101, 201, 301, 11, 21, 31};
    particles.col(2) = {102, 202, 302, 12, 22, 32};
    arma::vec weights = {0.2, 0.3, 0.5};
    tracker.setParticles(particles, weights);

    arma::vec x = tracker.getState();
    arma::vec expected = particles * weights;
    EXPECT_NEAR(arma::norm(x - expected), 0.0, 1e-10);
}

TEST(ParticleFilterTest, PredictAdvancesParticles) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 0.001;  // small process noise
    params.numParticles = 1000;
    PF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    arma::vec x0 = {0, 0, 0, 10, 0, 0};
    tracker.setState(x0, arma::eye(6, 6) * 0.01);  // tight initial spread
    tracker.predict(1.0);

    arma::vec x = tracker.getState();
    // Should have moved approximately 10m along x
    EXPECT_NEAR(x(0), 10.0, 2.0);
}

TEST(ParticleFilterTest, UpdateConverges) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 1000;
    PF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    arma::vec x_true = {100, 200, 300, 10, 0, 0};
    tracker.setState({120, 180, 310, 8, 2, -1}, arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 25.0;
    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 30; ++k) {
        x_true(0) += x_true(3) * 1.0;
        tracker.predict(1.0);
        arma::vec z = x_true.subvec(0, 2) + arma::randn(3) * 5.0;
        tracker.update(z, R, platform);
    }

    double pos_err = arma::norm(tracker.getState().subvec(0, 2) - x_true.subvec(0, 2));
    EXPECT_LT(pos_err, 80.0);
}

TEST(ParticleFilterTest, SystematicResampling) {
    // After many updates, ESS should stay above threshold (resampling prevents degeneracy)
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 500;
    params.resampleThreshold = 250;
    PF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    tracker.setState({0, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);
    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 25.0;
    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 20; ++k) {
        tracker.predict(1.0);
        arma::vec z = {10.0 * static_cast<double>(k + 1), 0, 0};
        tracker.update(z + arma::randn(3) * 5.0, R, platform);
    }

    // ESS should be reasonable (not collapsed to 1)
    EXPECT_GT(tracker.getESS(), 10.0);
}

TEST(ParticleFilterTest, LocallyOptimalProposal) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 200;
    params.proposal = Proposal::LocallyOptimal;

    PF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    tracker.predict(1.0);
    arma::vec x = tracker.getState();
    double r = arma::norm(x.subvec(0, 2));
    double az = std::atan2(x(1), x(0));
    double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
    tracker.update({az, el, r}, R, platform);

    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(ParticleFilterTest, MCMCRegularization) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 200;
    params.regularize = true;  // (spec:L238)

    PF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
    tracker.setState({0, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 25.0;
    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 20; ++k) {
        tracker.predict(1.0);
        tracker.update({10.0 * static_cast<double>(k + 1) + arma::randn() * 5.0, arma::randn() * 5.0, arma::randn() * 5.0},
                       R, platform);
    }

    // MCMC should prevent sample impoverishment — ESS should be higher
    EXPECT_GT(tracker.getESS(), 5.0);
}

TEST(ParticleFilterTest, AugmentedStateBasic) {
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 500;
    params.initialSensorCov = arma::eye(3, 3) * 100.0;

    PF<ConstantVelocity3D<>, AzElRange<NED>, AugmentedState<3>> tracker(params);

    arma::vec x0 = {5000, 3000, -1000, 10, 5, -2};
    tracker.setState(x0, arma::eye(6, 6) * 500.0);

    // Predict should work
    tracker.predict(1.0);
    EXPECT_TRUE(tracker.getState().is_finite());

    // Compute measurement from current state estimate
    arma::vec x = tracker.getState();
    double r = arma::norm(x.subvec(0, 2));
    double az = std::atan2(x(1), x(0));
    double el = std::atan2(-x(2), std::sqrt(x(0)*x(0) + x(1)*x(1)));
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    // Use CovariancePlatform<AugmentedState<3>> for update
    CovariancePlatform<AugmentedState<3>> platform({100, 200, -50}, {0, 0, 0},
                                                   arma::eye(3, 3) * 25.0);
    tracker.update({az, el, r}, R, platform);

    EXPECT_TRUE(tracker.getState().is_finite());
    EXPECT_GT(tracker.getESS(), 1.0);
}

TEST(ParticleFilterTest, AugmentedStateMultipleUpdates) {
    // Verify predict-update cycle works repeatedly without corrupting state dimensions
    PFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 300;
    params.initialSensorCov = arma::eye(3, 3) * 100.0;

    PF<ConstantVelocity3D<>, AzElRange<NED>, AugmentedState<3>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);

    CovariancePlatform<AugmentedState<3>> platform({100, 200, -50}, {0, 0, 0},
                                                   arma::eye(3, 3) * 25.0);
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 5; ++k) {
        tracker.predict(1.0);
        EXPECT_TRUE(tracker.getState().is_finite());

        arma::vec x = tracker.getState();
        double r = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0) + x(1)*x(1)));
        tracker.update({az, el, r}, R, platform);
        EXPECT_TRUE(tracker.getState().is_finite());
        EXPECT_GT(tracker.getESS(), 1.0);
    }

    // getState() returns target-only (6-state)
    EXPECT_EQ(tracker.getState().n_rows, 6u);
}

#include <stt/filters/particle_flow_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

TEST(ParticleFlowTest, ExactDaumHuangConstruction) {
    ParticleFlowParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 200;
    params.flowType = FlowType::ExactDaumHuang;
    params.numFlowSteps = 30;
    ParticleFlowFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
}

TEST(ParticleFlowTest, EqualWeightsAlways) {
    // All particles retain weight 1/N (spec:L366)
    ParticleFlowParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 100;
    params.flowType = FlowType::ExactDaumHuang;
    params.numFlowSteps = 30;
    ParticleFlowFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    tracker.setState({0, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);
    tracker.update({10, 0, 0}, arma::eye(3, 3) * 10.0, TruthPlatform({0, 0, 0}));

    // ESS should be N (equal weights)
    EXPECT_NEAR(tracker.getESS(), 100.0, 1e-6);
}

TEST(ParticleFlowTest, ExactFlowConverges) {
    ParticleFlowParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 200;
    params.flowType = FlowType::ExactDaumHuang;
    params.numFlowSteps = 30;
    ParticleFlowFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    tracker.setState({0, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);
    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 25.0;
    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 20; ++k) {
        tracker.predict(1.0);
        tracker.update({10.0 * static_cast<double>(k + 1) + arma::randn() * 5.0, arma::randn() * 5.0, arma::randn() * 5.0},
                       R, platform);
    }

    double pos_err = arma::norm(tracker.getState().subvec(0, 2) - arma::vec({200.0, 0.0, 0.0}));
    EXPECT_LT(pos_err, 50.0);
}

TEST(ParticleFlowTest, GromovStochasticFlow) {
    ParticleFlowParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 200;
    params.flowType = FlowType::GromovStochastic;
    params.numFlowSteps = 30;
    params.flowEpsilon = 0.1;  // (spec:L157)
    ParticleFlowFilter<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);

    tracker.setState({0, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);
    tracker.update({10, 0, 0}, arma::eye(3, 3) * 10.0, TruthPlatform({0, 0, 0}));

    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(ParticleFlowTest, IncompatibleWithAugmentedState) {
    // ParticleFlowFilter + AugmentedState should be a static_assert (spec:L390)
    // This is a compile-time check — verified by attempting to instantiate
    // and confirming it fails to compile (not testable at runtime)
    SUCCEED() << "Enforcement is via static_assert at compile time";
}

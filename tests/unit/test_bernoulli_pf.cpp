#include <stt/filters/bernoulli_particle_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

TEST(BernoulliPFTest, Construction) {
    BernoulliPFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.numParticles = 500;
    params.survivalProbability = 0.99;
    params.detectionProbability = 0.9;
    params.clutterDensity = 1e-6;
    BernoulliPF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
}

TEST(BernoulliPFTest, InitialExistenceProbability) {
    BernoulliPFParams<ConstantVelocity3D<>> params;
    params.numParticles = 100;
    params.initialExistenceProbability = 0.5;  // (spec:L155)
    BernoulliPF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);
    EXPECT_NEAR(tracker.getExistenceProbability(), 0.5, 1e-12);
}

TEST(BernoulliPFTest, PredictReducesExistence) {
    // Predict: p_exist_pred = p_S * p_exist (spec:L358)
    BernoulliPFParams<ConstantVelocity3D<>> params;
    params.numParticles = 100;
    params.survivalProbability = 0.99;
    params.initialExistenceProbability = 0.8;
    BernoulliPF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);

    tracker.predict(1.0);
    EXPECT_NEAR(tracker.getExistenceProbability(), 0.99 * 0.8, 1e-10);
}

TEST(BernoulliPFTest, DetectionIncreasesExistence) {
    BernoulliPFParams<ConstantVelocity3D<>> params;
    params.numParticles = 500;
    params.survivalProbability = 0.99;
    params.detectionProbability = 0.9;
    params.clutterDensity = 1e-6;
    params.initialExistenceProbability = 0.5;
    BernoulliPF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);

    tracker.predict(1.0);
    double p_before = tracker.getExistenceProbability();

    arma::vec z = {0.0, 0.0, 1010.0};
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    tracker.update(z, R, TruthPlatform({0, 0, 0}));

    // Detection should increase existence probability (spec:L359)
    EXPECT_GT(tracker.getExistenceProbability(), p_before);
}

TEST(BernoulliPFTest, NoDetectionDecreasesExistence) {
    BernoulliPFParams<ConstantVelocity3D<>> params;
    params.numParticles = 100;
    params.detectionProbability = 0.9;
    params.initialExistenceProbability = 0.8;
    BernoulliPF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);

    tracker.predict(1.0);
    double p_before = tracker.getExistenceProbability();
    tracker.updateNoDetection();  // (spec:L353)

    // No detection with high p_D should decrease existence (spec:L360)
    EXPECT_LT(tracker.getExistenceProbability(), p_before);
}

TEST(BernoulliPFTest, ExistenceClampedAboveZero) {
    // p_exist should never reach exactly zero (spec:L358)
    BernoulliPFParams<ConstantVelocity3D<>> params;
    params.numParticles = 100;
    params.survivalProbability = 0.1;
    params.detectionProbability = 0.99;
    params.initialExistenceProbability = 0.01;
    BernoulliPF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);

    for (arma::uword i = 0; i < 100; ++i) {
        tracker.predict(1.0);
        tracker.updateNoDetection();
    }

    EXPECT_GT(tracker.getExistenceProbability(), 0.0);
}

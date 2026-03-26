#include <stt/filters/unscented_kalman_filter.hpp>
#include <stt/models/motion/imm.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/motion/constant_acceleration.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

// IMM takes instantiated model types (with default Tag):
using MyIMM = IMM<ConstantVelocity3D<>, ConstantAcceleration3D<>>;

TEST(IMMIntegrationTest, Construction) {
    UKFParams<MyIMM> params;
    // Per-sub-model params set via IMM's tuple-like access
    params.template subModelParams<0>().q = 1.0;   // CV process noise
    params.template subModelParams<1>().q = 0.5;   // CA jerk noise
    params.transitionMatrix = {{0.98, 0.02}, {0.02, 0.98}};
    params.initialProbs = {0.9, 0.1};
    UKF<MyIMM, AzElRange<NED>> tracker(params);
    EXPECT_TRUE(true);  // Construction succeeded
}

TEST(IMMIntegrationTest, ModelProbabilities) {
    UKFParams<MyIMM> params;
    params.template subModelParams<0>().q = 1.0;
    params.template subModelParams<1>().q = 0.5;
    params.transitionMatrix = {{0.98, 0.02}, {0.02, 0.98}};
    params.initialProbs = {0.9, 0.1};
    UKF<MyIMM, AzElRange<NED>> tracker(params);

    // IMM<CV, CA> common state is 9D (max of CV=6, CA=9)
    arma::vec x0 = {5000, 3000, -1000, 10, 5, -2, 0, 0, 0};  // 9D with zero accel
    tracker.setState(x0, arma::eye(9, 9) * 500.0);

    arma::vec probs = tracker.getModelProbabilities();
    EXPECT_EQ(probs.n_rows, 2u);
    EXPECT_NEAR(arma::sum(probs), 1.0, 1e-6);
    // After setState with initialProbs = {0.9, 0.1}, CV model should dominate
    EXPECT_NEAR(probs(0), 0.9, 0.05);
}

TEST(IMMIntegrationTest, PredictUpdateCycle) {
    UKFParams<MyIMM> params;
    params.template subModelParams<0>().q = 1.0;
    params.template subModelParams<1>().q = 0.5;
    params.transitionMatrix = {{0.98, 0.02}, {0.02, 0.98}};
    params.initialProbs = {0.9, 0.1};
    UKF<MyIMM, AzElRange<NED>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2, 0, 0, 0}, arma::eye(9, 9) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    for (arma::uword i = 0; i < 10; ++i) {
        tracker.predict(1.0);
        arma::vec x = tracker.getState();
        double r = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        tracker.update({az, el, r}, R, platform);
    }

    EXPECT_TRUE(tracker.getState().is_finite());
    arma::vec probs = tracker.getModelProbabilities();
    EXPECT_NEAR(arma::sum(probs), 1.0, 1e-10);
}

TEST(IMMIntegrationTest, ManeuverDetection) {
    // This test demonstrates IMM structure, though full maneuver detection
    // requires filter-level integration of the IMM algorithm
    UKFParams<MyIMM> params;
    params.template subModelParams<0>().q = 1.0;
    params.template subModelParams<1>().q = 0.5;
    params.transitionMatrix = {{0.98, 0.02}, {0.02, 0.98}};
    params.initialProbs = {0.9, 0.1};
    UKF<MyIMM, AzElRange<NED>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, 0, 0, 0, 0}, arma::eye(9, 9) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    arma::vec x_true = {5000, 3000, -1000, 10, 5, 0, 0, 0, 0};  // 9D truth

    // Phase 1: constant velocity
    for (arma::uword i = 0; i < 20; ++i) {
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 1.0;
        tracker.predict(1.0);
        double r = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0)+x_true(1)*x_true(1)));
        tracker.update({az, el, r}, R, platform);
    }

    auto probs1 = tracker.getModelProbabilities();
    EXPECT_EQ(probs1.n_rows, 2u);
    // After steady CV motion, CV model probability should dominate
    double cv_prob_steady = probs1(0);
    EXPECT_GT(cv_prob_steady, 0.5);

    // Phase 2: maneuver (add acceleration)
    for (arma::uword i = 0; i < 10; ++i) {
        x_true.subvec(3, 5) += arma::vec({2, -1, 0.5}) * 1.0;  // accelerate
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * 1.0;
        tracker.predict(1.0);
        double r = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0)+x_true(1)*x_true(1)));
        tracker.update({az, el, r}, R, platform);
    }

    auto probs2 = tracker.getModelProbabilities();
    EXPECT_EQ(probs2.n_rows, 2u);
    // After maneuver, CA model should have non-trivial probability
    double ca_prob_maneuver = probs2(1);
    EXPECT_GT(ca_prob_maneuver, 0.15);
}

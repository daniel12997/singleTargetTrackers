#include <stt/filters/pdaf.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

using PDAF_EKF = PDAF<EKF<ConstantVelocity3D<>, AzElRange<NED>>>;

TEST(PDAFTest, Construction) {
    // PDAF/OOSM use the base filter's params struct with additional fields
    // for wrapper-specific parameters (spec:L161-162). The params struct is
    // EKFParams<MotionModel> with PDAF fields added (detectionProbability,
    // clutterDensity, pdaGateThreshold).
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.detectionProbability = 0.9;
    params.clutterDensity = 1e-6;
    params.pdaGateThreshold = 9.21;
    PDAF_EKF tracker(params);
}

TEST(PDAFTest, SingleMeasurementUpdate) {
    // update(z, R, platform) should work as standard filter update (spec:L400)
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.detectionProbability = 0.9;
    params.clutterDensity = 1e-6;
    params.pdaGateThreshold = 9.21;
    PDAF_EKF tracker(params);

    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    tracker.predict(1.0);

    arma::vec x = tracker.getState();
    double r = arma::norm(x.subvec(0, 2));
    double az = std::atan2(x(1), x(0));
    double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
    tracker.update({az, el, r}, arma::diagmat(arma::vec({0.001, 0.001, 10.0})),
                   TruthPlatform({0, 0, 0}));

    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(PDAFTest, MultipleCandidates) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.detectionProbability = 0.9;
    params.clutterDensity = 1e-6;
    params.pdaGateThreshold = 16.0;
    PDAF_EKF tracker(params);

    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    tracker.predict(1.0);

    arma::vec x = tracker.getState();
    double r = arma::norm(x.subvec(0, 2));
    double az = std::atan2(x(1), x(0));
    double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));

    std::vector<arma::vec> candidates = {
        {az + 0.001, el + 0.001, r + 5.0},    // close to predicted
        {az + 0.05, el - 0.03, r + 50.0},     // clutter
        {az - 0.02, el + 0.01, r - 20.0},     // another candidate
    };

    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    tracker.updatePDA(candidates, R, TruthPlatform({0, 0, 0}));

    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(PDAFTest, EmptyCandidatesMissedDetection) {
    // Empty candidates = missed detection: state unchanged, P unchanged (spec:L401)
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.detectionProbability = 0.9;
    params.clutterDensity = 1e-6;
    PDAF_EKF tracker(params);

    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    tracker.predict(1.0);

    arma::vec x_before = tracker.getState();
    arma::mat P_before = tracker.getCovariance();

    std::vector<arma::vec> candidates;  // empty
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    tracker.updatePDA(candidates, R, TruthPlatform({0, 0, 0}));

    EXPECT_NEAR(arma::norm(tracker.getState() - x_before), 0.0, 1e-12);
    EXPECT_NEAR(arma::norm(tracker.getCovariance() - P_before, "fro"), 0.0, 1e-12);
}

TEST(PDAFTest, GateMethod) {
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.pdaGateThreshold = 9.21;
    PDAF_EKF tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);
    tracker.predict(1.0);

    arma::vec x = tracker.getState();
    double r = arma::norm(x.subvec(0, 2));
    double az = std::atan2(x(1), x(0));
    double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));

    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    // Close measurement should pass gate
    double d2_close = tracker.gate({az + 0.0001, el + 0.0001, r + 1.0}, R, TruthPlatform({0, 0, 0}));
    EXPECT_LT(d2_close, 9.21);

    // Far measurement should fail gate
    double d2_far = tracker.gate({az + 1.0, el + 1.0, r + 1000.0}, R, TruthPlatform({0, 0, 0}));
    EXPECT_GT(d2_far, 9.21);
}

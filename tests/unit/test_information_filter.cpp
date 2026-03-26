#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <stt/filters/information_kalman_filter.hpp>
#include <stt/filters/kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>
#pragma GCC diagnostic pop

using namespace stt;

using IKF_CV_Cart = IKF<ConstantVelocity3D<>, CartesianPosition<NED>>;
using KF_CV_Cart = KalmanFilter<ConstantVelocity3D<>, CartesianPosition<NED>>;

TEST(IKFTest, Construction) {
    IKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    IKF_CV_Cart tracker(params);
}

TEST(IKFTest, SetAndGetState) {
    IKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    IKF_CV_Cart tracker(params);
    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    EXPECT_NEAR(arma::norm(tracker.getState() - x0), 0.0, 1e-10);
    EXPECT_NEAR(arma::norm(tracker.getCovariance() - P0, "fro"), 0.0, 1e-10);
}

TEST(IKFTest, InformationMatrixInitialized) {
    IKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    IKF_CV_Cart tracker(params);
    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);

    // Y should be inverse of P
    arma::mat Y = tracker.getInformationMatrix();
    arma::mat Y_expected = arma::inv(P0);
    EXPECT_NEAR(arma::norm(Y - Y_expected, "fro"), 0.0, 1e-10);
}

TEST(IKFTest, InformationVectorInitialized) {
    IKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    IKF_CV_Cart tracker(params);
    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);

    // y should be Y*x
    arma::vec y = tracker.getInformationVector();
    arma::mat Y = tracker.getInformationMatrix();
    arma::vec y_expected = Y * x0;
    EXPECT_NEAR(arma::norm(y - y_expected), 0.0, 1e-10);
}

TEST(IKFTest, PredictUpdatesState) {
    IKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    IKF_CV_Cart tracker(params);
    arma::vec x0 = {0, 0, 0, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    tracker.predict(1.0);
    arma::vec xp = tracker.getState();
    EXPECT_NEAR(xp(0), 10.0, 1e-10);
    EXPECT_NEAR(xp(1), 20.0, 1e-10);
    EXPECT_NEAR(xp(2), 30.0, 1e-10);
    EXPECT_NEAR(xp(3), 10.0, 1e-10);
    EXPECT_NEAR(xp(4), 20.0, 1e-10);
    EXPECT_NEAR(xp(5), 30.0, 1e-10);
}

TEST(IKFTest, PredictGrowsCovariance) {
    IKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    IKF_CV_Cart tracker(params);
    arma::vec x0 = {0, 0, 0, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    arma::mat P_before = tracker.getCovariance();
    tracker.predict(1.0);
    arma::mat P_after = tracker.getCovariance();
    EXPECT_GT(arma::trace(P_after), arma::trace(P_before));
}

TEST(IKFTest, CovarianceSymmetryAfterPredict) {
    IKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    IKF_CV_Cart tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6) * 100.0);
    tracker.predict(0.5);
    arma::mat P = tracker.getCovariance();
    EXPECT_NEAR(arma::norm(P - P.t(), "fro"), 0.0, 1e-10);
}

TEST(IKFTest, UpdateReducesCovariance) {
    IKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    IKF_CV_Cart tracker(params);
    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    arma::mat P_before = tracker.getCovariance();

    TruthPlatform platform({0, 0, 0});
    arma::vec z = {100, 200, 300};
    arma::mat R = arma::eye(3, 3) * 10.0;
    tracker.update(z, R, platform);

    arma::mat P_after = tracker.getCovariance();
    EXPECT_LT(arma::trace(P_after), arma::trace(P_before));
}

TEST(IKFTest, UpdateCorrects) {
    IKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    IKF_CV_Cart tracker(params);
    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);

    TruthPlatform platform({0, 0, 0});
    arma::vec z = {150, 250, 350};
    arma::mat R = arma::eye(3, 3) * 10.0;
    tracker.update(z, R, platform);

    arma::vec x_updated = tracker.getState();
    // State should move toward measurement
    EXPECT_GT(x_updated(0), x0(0));
    EXPECT_GT(x_updated(1), x0(1));
    EXPECT_GT(x_updated(2), x0(2));
}

TEST(IKFTest, MatchesKFSingleSensor) {
    // With a single sensor per predict, IKF should match KF to high precision
    KFParams<ConstantVelocity3D<>> kf_params;
    kf_params.q = 1.0;
    IKFParams<ConstantVelocity3D<>> ikf_params;
    ikf_params.q = 1.0;

    KF_CV_Cart kf(kf_params);
    IKF_CV_Cart ikf(ikf_params);

    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    kf.setState(x0, P0);
    ikf.setState(x0, P0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 10.0;

    for (arma::uword i = 0; i < 10; ++i) {
        kf.predict(1.0);
        ikf.predict(1.0);
        double di = static_cast<double>(i);
        arma::vec z = {100 + 10.0 * di, 200 + 20.0 * di, 300 + 30.0 * di};
        kf.update(z, R, platform);
        ikf.update(z, R, platform);
    }

    EXPECT_NEAR(arma::norm(kf.getState() - ikf.getState()), 0.0, 1e-4);
    EXPECT_NEAR(arma::norm(kf.getCovariance() - ikf.getCovariance(), "fro"), 0.0, 1e-3);
}

TEST(IKFTest, MultiSensorFusionAdditive) {
    // Multiple update() calls between predicts should accumulate information (spec:L282)
    IKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    IKF_CV_Cart tracker(params);
    tracker.setState({100, 200, 300, 10, 20, 30}, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 10.0;

    arma::mat P_before = tracker.getCovariance();
    tracker.update({110, 220, 330}, R, platform);
    arma::mat P_after1 = tracker.getCovariance();
    tracker.update({111, 221, 331}, R, platform);  // second sensor
    arma::mat P_after2 = tracker.getCovariance();

    // Each update should further reduce uncertainty
    EXPECT_LT(arma::trace(P_after1), arma::trace(P_before));
    EXPECT_LT(arma::trace(P_after2), arma::trace(P_after1));
}

TEST(IKFTest, InnovationStored) {
    IKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    IKF_CV_Cart tracker(params);
    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);

    TruthPlatform platform({0, 0, 0});
    arma::vec z = {150, 250, 350};
    arma::mat R = arma::eye(3, 3) * 10.0;
    tracker.update(z, R, platform);

    arma::vec innovation = tracker.getInnovation();
    EXPECT_EQ(innovation.n_rows, 3u);
    // Innovation should be approximately z - h(x)
    // h(x) for CartesianPosition is just the position part of x
    EXPECT_NEAR(innovation(0), 50.0, 1.0);  // 150 - 100
    EXPECT_NEAR(innovation(1), 50.0, 1.0);  // 250 - 200
    EXPECT_NEAR(innovation(2), 50.0, 1.0);  // 350 - 300
}

TEST(IKFTest, CovarianceSymmetryAfterUpdate) {
    IKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    IKF_CV_Cart tracker(params);
    tracker.setState({100, 200, 300, 10, 20, 30}, arma::eye(6, 6) * 100.0);

    TruthPlatform platform({0, 0, 0});
    arma::vec z = {150, 250, 350};
    arma::mat R = arma::eye(3, 3) * 10.0;
    tracker.update(z, R, platform);

    arma::mat P = tracker.getCovariance();
    EXPECT_NEAR(arma::norm(P - P.t(), "fro"), 0.0, 1e-10);
}

TEST(IKFTest, StateFiniteAfterManyUpdates) {
    IKFParams<ConstantVelocity3D<>> params;
    params.q = 0.1;
    IKF_CV_Cart tracker(params);
    tracker.setState({0, 0, 0, 1, 0, 0}, arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 1.0;

    for (int i = 0; i < 50; ++i) {
        tracker.predict(0.1);
        arma::vec z = {(double)i * 0.1, 0, 0};
        tracker.update(z, R, platform);
    }

    EXPECT_TRUE(tracker.getState().is_finite());
    EXPECT_TRUE(tracker.getCovariance().is_finite());
}

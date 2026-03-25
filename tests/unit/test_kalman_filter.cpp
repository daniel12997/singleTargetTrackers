#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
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

using KF_CV_Cart = KalmanFilter<ConstantVelocity3D<>, CartesianPosition<NED>>;

TEST(KalmanFilterTest, Construction) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);
}

TEST(KalmanFilterTest, SetAndGetState) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);
    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    EXPECT_NEAR(arma::norm(tracker.getState() - x0), 0.0, 1e-12);
    EXPECT_NEAR(arma::norm(tracker.getCovariance() - P0, "fro"), 0.0, 1e-12);
}

TEST(KalmanFilterTest, PredictUpdatesState) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);
    arma::vec x0 = {0, 0, 0, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    tracker.predict(1.0);
    arma::vec xp = tracker.getState();
    EXPECT_NEAR(xp(0), 10.0, 1e-12);
    EXPECT_NEAR(xp(1), 20.0, 1e-12);
    EXPECT_NEAR(xp(2), 30.0, 1e-12);
    EXPECT_NEAR(xp(3), 10.0, 1e-12);
    EXPECT_NEAR(xp(4), 20.0, 1e-12);
    EXPECT_NEAR(xp(5), 30.0, 1e-12);
}

TEST(KalmanFilterTest, PredictGrowsCovariance) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);
    arma::vec x0 = {0, 0, 0, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    arma::mat P_before = tracker.getCovariance();
    tracker.predict(1.0);
    arma::mat P_after = tracker.getCovariance();
    EXPECT_GT(arma::trace(P_after), arma::trace(P_before));
}

TEST(KalmanFilterTest, CovarianceSymmetryAfterPredict) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6) * 100.0);
    tracker.predict(0.5);
    arma::mat P = tracker.getCovariance();
    EXPECT_NEAR(arma::norm(P - P.t(), "fro"), 0.0, 1e-12);
}

TEST(KalmanFilterTest, UpdateReducesCovariance) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);
    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    tracker.predict(1.0);
    arma::mat P_before = tracker.getCovariance();
    arma::vec z = {110, 220, 330};
    arma::mat R = arma::eye(3, 3) * 10.0;
    TruthPlatform platform({0, 0, 0});
    tracker.update(z, R, platform);
    arma::mat P_after = tracker.getCovariance();
    EXPECT_LT(arma::trace(P_after), arma::trace(P_before));
}

TEST(KalmanFilterTest, CovarianceSymmetryAfterUpdate) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);
    arma::vec z = {1, 2, 3};
    arma::mat R = arma::eye(3, 3) * 10.0;
    TruthPlatform platform({0, 0, 0});
    tracker.update(z, R, platform);
    arma::mat P = tracker.getCovariance();
    EXPECT_NEAR(arma::norm(P - P.t(), "fro"), 0.0, 1e-12);
}

TEST(KalmanFilterTest, InnovationStatistics) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);
    arma::vec x0 = {100, 200, 300, 0, 0, 0};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    tracker.predict(1.0);
    arma::vec z = {110, 210, 310};
    arma::mat R = arma::eye(3, 3) * 10.0;
    TruthPlatform platform({0, 0, 0});
    tracker.update(z, R, platform);
    arma::vec innov = tracker.getInnovation();
    EXPECT_EQ(innov.n_rows, 3u);
    EXPECT_NEAR(innov(0), 10.0, 1e-10);
    EXPECT_NEAR(innov(1), 10.0, 1e-10);
    EXPECT_NEAR(innov(2), 10.0, 1e-10);
    arma::mat S = tracker.getInnovationCovariance();
    EXPECT_EQ(S.n_rows, 3u);
    EXPECT_NEAR(arma::norm(S - S.t(), "fro"), 0.0, 1e-12);
    double d2 = tracker.getInnovationDistance();
    EXPECT_GT(d2, 0.0);
}

TEST(KalmanFilterTest, InnovationBeforeFirstUpdate) {
    KFParams<ConstantVelocity3D<>> params;
    KF_CV_Cart tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6));
    arma::vec innov = tracker.getInnovation();
    EXPECT_NEAR(arma::norm(innov), 0.0, 1e-12);
}

TEST(KalmanFilterTest, UpdateAtOriginSensor) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);
    arma::vec z = {1, 2, 3};
    arma::mat R = arma::eye(3, 3) * 10.0;
    tracker.update(z, R);
    arma::vec x = tracker.getState();
    EXPECT_GT(x(0), 0.0);
}

TEST(KalmanFilterTest, MultiplePredictUpdateCycles) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    KF_CV_Cart tracker(params);
    arma::vec x0 = {0, 0, 0, 10, 0, 0};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    tracker.setState(x0, P0);
    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 1.0;
    for (arma::uword i = 1; i <= 10; ++i) {
        tracker.predict(1.0);
        arma::vec z(3);
        z(0) = 10.0 * static_cast<double>(i);
        z(1) = 0.0;
        z(2) = 0.0;
        tracker.update(z, R, platform);
    }
    arma::vec x = tracker.getState();
    EXPECT_NEAR(x(0), 100.0, 10.0);
    EXPECT_NEAR(x(3), 10.0, 5.0);
    arma::mat P = tracker.getCovariance();
    EXPECT_LT(arma::trace(P), arma::trace(P0));
}

TEST(KalmanFilterTest, CovariancePositiveDefiniteAfterManyCycles) {
    KFParams<ConstantVelocity3D<>> params;
    params.q = 0.1;
    KF_CV_Cart tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6) * 1000.0);
    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 1.0;
    for (arma::uword i = 0; i < 100; ++i) {
        tracker.predict(0.1);
        arma::vec z(3);
        z(0) = 1.0 * static_cast<double>(i);
        z(1) = 0.0;
        z(2) = 0.0;
        tracker.update(z, R, platform);
    }
    arma::mat P = tracker.getCovariance();
    arma::mat L;
    bool result = false;
    try {
        result = arma::chol(L, P, "lower");
    } catch (...) {
        // LAPACK not available, fall back to checking diagonal
        EXPECT_NEAR(arma::norm(P - P.t(), "fro"), 0.0, 1e-10);
        for (arma::uword i = 0; i < P.n_rows; ++i) {
            EXPECT_GT(P(i, i), 0.0);
        }
        return;
    }
    EXPECT_TRUE(result);
}

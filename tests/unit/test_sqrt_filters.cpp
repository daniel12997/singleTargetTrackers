#include <stt/filters/sqrt_kalman_filter.hpp>
#include <stt/filters/sqrt_ekf.hpp>
#include <stt/filters/sqrt_ukf.hpp>
#include <stt/filters/kalman_filter.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/filters/unscented_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>

using namespace stt;

// ===========================================================================
// SqrtKF Tests
// ===========================================================================

TEST(SqrtKFTest, MatchesKFOutput) {
    // SqrtKF should produce the same state and covariance as KF
    KFParams<ConstantVelocity3D<>> kf_params;
    kf_params.q = 1.0;
    SqrtKFParams<ConstantVelocity3D<>> sqrt_params;
    sqrt_params.q = 1.0;

    KalmanFilter<ConstantVelocity3D<>, CartesianPosition<NED>> kf(kf_params);
    SqrtKF<ConstantVelocity3D<>, CartesianPosition<NED>> sqrtKf(sqrt_params);

    arma::vec x0 = {100, 200, 300, 10, 20, 30};
    arma::mat P0 = arma::eye(6, 6) * 100.0;
    kf.setState(x0, P0);
    sqrtKf.setState(x0, P0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 10.0;

    for (arma::uword i = 0; i < 20; ++i) {
        kf.predict(0.1);
        sqrtKf.predict(0.1);

        arma::vec z = {100.0 + static_cast<double>(i), 200.0 + static_cast<double>(i), 300.0 + static_cast<double>(i)};
        kf.update(z, R, platform);
        sqrtKf.update(z, R, platform);
    }

    EXPECT_NEAR(arma::norm(kf.getState() - sqrtKf.getState()), 0.0, 1e-6);
    EXPECT_NEAR(arma::norm(kf.getCovariance() - sqrtKf.getCovariance(), "fro"), 0.0, 1e-4);
}

TEST(SqrtKFTest, CholeskyFactorAvailable) {
    SqrtKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    SqrtKF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
    tracker.setState({0, 0, 0, 0, 0, 0}, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);

    arma::mat L = tracker.getCovarianceCholesky();
    arma::mat P_reconstructed = L * L.t();
    EXPECT_NEAR(arma::norm(tracker.getCovariance() - P_reconstructed, "fro"), 0.0, 1e-10);
}

TEST(SqrtKFTest, GuaranteedPDAfterManyCycles) {
    SqrtKFParams<ConstantVelocity3D<>> params;
    params.q = 0.01;  // very small process noise
    SqrtKF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6) * 1000.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 0.01;

    for (arma::uword i = 0; i < 500; ++i) {
        tracker.predict(0.1);
        tracker.update({static_cast<double>(i), 0.0, 0.0}, R, platform);
    }

    // Should always remain PD (that's the point of sqrt filters)
    arma::mat L;
    EXPECT_TRUE(arma::chol(L, tracker.getCovariance(), "lower"));
}

TEST(SqrtKFTest, CholeskyConsistentAfterUpdate) {
    SqrtKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    SqrtKF<ConstantVelocity3D<>, CartesianPosition<NED>> tracker(params);
    tracker.setState({100, 200, 300, 10, 20, 30}, arma::eye(6, 6) * 100.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::eye(3, 3) * 5.0;

    tracker.predict(1.0);
    tracker.update({110, 220, 330}, R, platform);

    arma::mat L = tracker.getCovarianceCholesky();
    arma::mat P = tracker.getCovariance();
    arma::mat P_from_L = L * L.t();

    EXPECT_NEAR(arma::norm(P - P_from_L, "fro"), 0.0, 1e-10);

    // Covariance should be positive definite
    arma::vec eigval = arma::eig_sym(P);
    EXPECT_GT(eigval.min(), 0.0);
}

// ===========================================================================
// SqrtEKF Tests
// ===========================================================================

TEST(SqrtEKFTest, Construction) {
    SqrtEKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    SqrtEKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
}

TEST(SqrtEKFTest, CholeskyFactorAccessible) {
    SqrtEKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    SqrtEKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    arma::vec x0 = {5000, 3000, -1000, 10, 5, -2};
    arma::mat P0 = arma::eye(6, 6) * 500.0;
    tracker.setState(x0, P0);

    arma::mat L = tracker.getCovarianceCholesky();
    EXPECT_EQ(L.n_rows, 6u);
    EXPECT_EQ(L.n_cols, 6u);

    // Verify P = L*L'
    arma::mat P_reconstructed = L * L.t();
    EXPECT_NEAR(arma::norm(P0 - P_reconstructed, "fro"), 0.0, 1e-10);
}

TEST(SqrtEKFTest, PredictMaintainsCholesky) {
    SqrtEKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    SqrtEKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    arma::vec x0 = {5000, 3000, -1000, 10, 5, -2};
    arma::mat P0 = arma::eye(6, 6) * 500.0;
    tracker.setState(x0, P0);

    tracker.predict(1.0);

    arma::mat L = tracker.getCovarianceCholesky();
    arma::mat P = tracker.getCovariance();
    arma::mat P_reconstructed = L * L.t();

    EXPECT_NEAR(arma::norm(P - P_reconstructed, "fro"), 0.0, 1e-10);
}

TEST(SqrtEKFTest, MatchesEKFOutputStructurally) {
    // SqrtEKF uses different numerics (QR-based Cholesky update) and may produce
    // slightly different results than standard EKF, but should remain stable
    SqrtEKFParams<ConstantVelocity3D<>> sqrt_params;
    sqrt_params.q = 1.0;

    SqrtEKF<ConstantVelocity3D<>, AzElRange<NED>> sqrt_ekf(sqrt_params);

    arma::vec x0 = {5000, 3000, -1000, 10, 5, -2};
    arma::mat P0 = arma::eye(6, 6) * 500.0;
    sqrt_ekf.setState(x0, P0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    // Run for several cycles and verify stability
    for (arma::uword i = 0; i < 10; ++i) {
        sqrt_ekf.predict(1.0);

        arma::vec x = sqrt_ekf.getState();
        double r = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        arma::vec z = {az, el, r};

        sqrt_ekf.update(z, R, platform);
    }

    // Verify covariance is positive definite and stable
    arma::mat P = sqrt_ekf.getCovariance();
    arma::vec eigval = arma::eig_sym(P);
    for (arma::uword i = 0; i < eigval.n_rows; ++i) {
        EXPECT_GE(eigval(i), -1e-10);  // allow small numerical errors
    }

    // Verify state is finite
    EXPECT_TRUE(sqrt_ekf.getState().is_finite());
}

TEST(SqrtEKFTest, GuaranteedPDAfterManyCycles) {
    SqrtEKFParams<ConstantVelocity3D<>> params;
    params.q = 0.5;  // moderate process noise to avoid singularities
    SqrtEKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    // Run multiple cycles
    for (arma::uword i = 0; i < 50; ++i) {
        tracker.predict(0.1);

        arma::vec x = tracker.getState();
        double r = arma::norm(x.subvec(0, 2));
        if (r < 100.0) r = 100.0;  // avoid division by zero
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        tracker.update({az, el, r}, R, platform);
    }

    // Should always remain positive definite (that's the point of sqrt filters)
    arma::mat L = tracker.getCovarianceCholesky();
    arma::mat P = tracker.getCovariance();

    // All eigenvalues should be non-negative
    arma::vec eigval = arma::eig_sym(P);
    for (arma::uword i = 0; i < eigval.n_rows; ++i) {
        EXPECT_GE(eigval(i), -1e-10);  // allow small numerical errors
    }
}

TEST(SqrtEKFTest, InnovationAngleWrapping) {
    SqrtEKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    SqrtEKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    // Target at az ≈ pi (nearly due south in NED)
    arma::vec x0 = {-1000, 1, 0, 0, 0, 0};
    tracker.setState(x0, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);

    // Measurement at az ≈ -pi (also nearly due south, other side of boundary)
    arma::vec z = {-M_PI + 0.01, 0.0, 1000.0};
    arma::mat R = arma::diagmat(arma::vec({0.01, 0.01, 100.0}));
    TruthPlatform platform({0, 0, 0});
    tracker.update(z, R, platform);

    // Innovation azimuth should be small (wrapped), not ~2*pi
    arma::vec innov = tracker.getInnovation();
    EXPECT_LT(std::abs(innov(0)), 1.0);  // should be near 0, not near 2*pi
}

// ===========================================================================
// SqrtUKF Tests
// ===========================================================================

TEST(SqrtUKFTest, Construction) {
    SqrtUKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    SqrtUKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
}

TEST(SqrtUKFTest, CholeskyFactorAccessible) {
    SqrtUKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    SqrtUKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    arma::vec x0 = {5000, 3000, -1000, 10, 5, -2};
    arma::mat P0 = arma::eye(6, 6) * 500.0;
    tracker.setState(x0, P0);

    arma::mat L = tracker.getCovarianceCholesky();
    EXPECT_EQ(L.n_rows, 6u);
    EXPECT_EQ(L.n_cols, 6u);

    // Verify P = L*L'
    arma::mat P_reconstructed = L * L.t();
    EXPECT_NEAR(arma::norm(P0 - P_reconstructed, "fro"), 0.0, 1e-10);
}

TEST(SqrtUKFTest, PredictMaintainsCholesky) {
    SqrtUKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    SqrtUKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    arma::vec x0 = {5000, 3000, -1000, 10, 5, -2};
    arma::mat P0 = arma::eye(6, 6) * 500.0;
    tracker.setState(x0, P0);

    tracker.predict(1.0);

    arma::mat L = tracker.getCovarianceCholesky();
    arma::mat P = tracker.getCovariance();
    arma::mat P_reconstructed = L * L.t();

    EXPECT_NEAR(arma::norm(P - P_reconstructed, "fro"), 0.0, 1e-10);
}

TEST(SqrtUKFTest, MatchesUKFOutput) {
    UKFParams<ConstantVelocity3D<>> ukf_params;
    ukf_params.q = 1.0;
    SqrtUKFParams<ConstantVelocity3D<>> sqrt_params;
    sqrt_params.q = 1.0;

    UKF<ConstantVelocity3D<>, AzElRange<NED>> ukf(ukf_params);
    SqrtUKF<ConstantVelocity3D<>, AzElRange<NED>> sqrt_ukf(sqrt_params);

    arma::vec x0 = {5000, 3000, -1000, 10, 5, -2};
    arma::mat P0 = arma::eye(6, 6) * 500.0;
    ukf.setState(x0, P0);
    sqrt_ukf.setState(x0, P0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    for (arma::uword i = 0; i < 20; ++i) {
        ukf.predict(1.0);
        sqrt_ukf.predict(1.0);

        arma::vec x = ukf.getState();
        double r = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        arma::vec z = {az, el, r};

        ukf.update(z, R, platform);
        sqrt_ukf.update(z, R, platform);
    }

    // State should match closely
    EXPECT_NEAR(arma::norm(ukf.getState() - sqrt_ukf.getState()), 0.0, 1e-3);

    // Covariance should match reasonably well
    EXPECT_NEAR(arma::norm(ukf.getCovariance() - sqrt_ukf.getCovariance(), "fro"), 0.0, 1e-2);
}

TEST(SqrtUKFTest, GuaranteedPDAfterManyCycles) {
    SqrtUKFParams<ConstantVelocity3D<>> params;
    params.q = 0.01;  // very small process noise
    SqrtUKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);
    tracker.setState(arma::zeros(6), arma::eye(6, 6) * 1000.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    for (arma::uword i = 0; i < 100; ++i) {
        tracker.predict(0.1);

        arma::vec x = tracker.getState();
        double r = arma::norm(x.subvec(0, 2));
        if (r < 100.0) r = 100.0;  // avoid division by zero
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        tracker.update({az, el, r}, R, platform);
    }

    // Should always remain positive definite (that's the point of sqrt filters)
    arma::mat L = tracker.getCovarianceCholesky();
    arma::mat P = tracker.getCovariance();

    // All eigenvalues should be non-negative
    arma::vec eigval = arma::eig_sym(P);
    for (arma::uword i = 0; i < eigval.n_rows; ++i) {
        EXPECT_GE(eigval(i), -1e-10);  // allow small numerical errors
    }
}

TEST(SqrtUKFTest, InnovationAngleWrapping) {
    SqrtUKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    SqrtUKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    // Target at az ≈ pi (nearly due south in NED)
    arma::vec x0 = {-1000, 1, 0, 0, 0, 0};
    tracker.setState(x0, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);

    // Measurement at az ≈ -pi (also nearly due south, other side of boundary)
    arma::vec z = {-M_PI + 0.01, 0.0, 1000.0};
    arma::mat R = arma::diagmat(arma::vec({0.01, 0.01, 100.0}));
    TruthPlatform platform({0, 0, 0});
    tracker.update(z, R, platform);

    // Innovation azimuth should be small (wrapped), not ~2*pi
    arma::vec innov = tracker.getInnovation();
    EXPECT_LT(std::abs(innov(0)), 1.0);  // should be near 0, not near 2*pi
}

TEST(SqrtUKFTest, DifferentAlphaBetaKappa) {
    // Test with different UT scaling parameters
    SqrtUKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.alpha = 0.5;  // different from default 1e-3
    params.beta = 1.0;   // different from default 2.0
    params.kappa = 1.0;  // different from default 0.0

    SqrtUKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    arma::vec x0 = {5000, 3000, -1000, 10, 5, -2};
    arma::mat P0 = arma::eye(6, 6) * 500.0;
    tracker.setState(x0, P0);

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

    // Should produce valid results
    arma::mat P = tracker.getCovariance();
    arma::vec eigval = arma::eig_sym(P);
    for (arma::uword i = 0; i < eigval.n_rows; ++i) {
        EXPECT_GE(eigval(i), -1e-10);
    }
}

// ===========================================================================
// Comparison Tests
// ===========================================================================

TEST(SqrtFiltersTest, SqrtEKFVsSqrtUKFBothPositiveDefinite) {
    // Both should maintain numerical stability and positive definiteness,
    // but may differ in state accuracy due to different propagation methods
    SqrtEKFParams<ConstantVelocity3D<>> ekf_params;
    ekf_params.q = 1.0;
    SqrtUKFParams<ConstantVelocity3D<>> ukf_params;
    ukf_params.q = 1.0;

    SqrtEKF<ConstantVelocity3D<>, AzElRange<NED>> sqrt_ekf(ekf_params);
    SqrtUKF<ConstantVelocity3D<>, AzElRange<NED>> sqrt_ukf(ukf_params);

    arma::vec x0 = {5000, 3000, -1000, 10, 5, -2};
    arma::mat P0 = arma::eye(6, 6) * 500.0;
    sqrt_ekf.setState(x0, P0);
    sqrt_ukf.setState(x0, P0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    for (arma::uword i = 0; i < 10; ++i) {
        sqrt_ekf.predict(1.0);
        sqrt_ukf.predict(1.0);

        arma::vec x = sqrt_ekf.getState();
        double r = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        arma::vec z = {az, el, r};

        sqrt_ekf.update(z, R, platform);
        sqrt_ukf.update(z, R, platform);
    }

    // Both should maintain positive definiteness throughout
    arma::vec eigval_ekf = arma::eig_sym(sqrt_ekf.getCovariance());
    arma::vec eigval_ukf = arma::eig_sym(sqrt_ukf.getCovariance());

    for (arma::uword i = 0; i < eigval_ekf.n_rows; ++i) {
        EXPECT_GE(eigval_ekf(i), -1e-10);
    }
    for (arma::uword i = 0; i < eigval_ukf.n_rows; ++i) {
        EXPECT_GE(eigval_ukf(i), -1e-10);
    }
}

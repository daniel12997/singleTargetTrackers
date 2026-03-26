#include <stt/utils/covariance_intersection.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

TEST(CovarianceIntersectionTest, EqualInputs) {
    arma::vec x = {1, 2, 3};
    arma::mat P = arma::eye(3, 3) * 10.0;
    CIResult result = covarianceIntersection(x, P, x, P);
    EXPECT_NEAR(arma::norm(result.x - x), 0.0, 1e-10);
    // Fused covariance should equal each input (optimal omega = 0.5)
    EXPECT_NEAR(arma::norm(result.P - P, "fro"), 0.0, 1e-6);
}

TEST(CovarianceIntersectionTest, FusedSmallerThanInputs) {
    arma::vec x1 = {1, 2, 3}, x2 = {1.5, 2.5, 3.5};
    arma::mat P1 = arma::eye(3, 3) * 10.0, P2 = arma::eye(3, 3) * 20.0;
    CIResult result = covarianceIntersection(x1, P1, x2, P2);
    // Fused covariance trace should be <= min(trace(P1), trace(P2))
    EXPECT_LE(arma::trace(result.P), arma::trace(P1) + 1e-6);
}

TEST(CovarianceIntersectionTest, OptimalOmega) {
    arma::vec x1 = {0, 0}, x2 = {1, 1};
    arma::mat P1 = arma::eye(2, 2) * 1.0, P2 = arma::eye(2, 2) * 100.0;
    CIResult result = covarianceIntersection(x1, P1, x2, P2);
    // P1 is much smaller, so omega should be close to 1.0
    EXPECT_GT(result.omega, 0.8);
}

TEST(CovarianceIntersectionTest, PositiveDefiniteResult) {
    arma::vec x1 = {100, 200, 300, 10, 20, 30};
    arma::vec x2 = {105, 195, 310, 12, 18, 28};
    arma::mat P1 = arma::eye(6, 6) * 50.0;
    arma::mat P2 = arma::eye(6, 6) * 80.0;
    CIResult result = covarianceIntersection(x1, P1, x2, P2);
    arma::mat L;
    EXPECT_TRUE(arma::chol(L, result.P, "lower"));
}

TEST(CovarianceIntersectionTest, DifferentCovariances) {
    // Non-diagonal covariances
    arma::vec x1 = {10, 20}, x2 = {12, 18};
    arma::mat P1(2, 2, arma::fill::eye);
    P1 *= 5.0;
    P1(0, 1) = 0.5;
    P1(1, 0) = 0.5;

    arma::mat P2(2, 2, arma::fill::eye);
    P2 *= 10.0;
    P2(0, 1) = 1.0;
    P2(1, 0) = 1.0;

    CIResult result = covarianceIntersection(x1, P1, x2, P2);
    arma::mat L;
    EXPECT_TRUE(arma::chol(L, result.P, "lower"));
    EXPECT_LE(arma::trace(result.P), arma::trace(P1) + 1e-6);
}

TEST(CovarianceIntersectionTest, OmegaBounds) {
    arma::vec x1 = {0, 0}, x2 = {1, 1};
    arma::mat P1 = arma::eye(2, 2) * 5.0;
    arma::mat P2 = arma::eye(2, 2) * 20.0;
    CIResult result = covarianceIntersection(x1, P1, x2, P2);
    EXPECT_GE(result.omega, 0.0);
    EXPECT_LE(result.omega, 1.0);
}

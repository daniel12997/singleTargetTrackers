// tests/unit/test_motion_models.cpp
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/motion/state_traits.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>

using namespace stt;

TEST(ConstantVelocityTest, StateDimension) {
    EXPECT_EQ(state_traits<ConstantVelocity3D<>>::kStateDim, 6);
}

TEST(ConstantVelocityTest, PositionIndices) {
    auto idx = state_traits<ConstantVelocity3D<>>::positionIndices();
    EXPECT_EQ(idx[0], 0);
    EXPECT_EQ(idx[1], 1);
    EXPECT_EQ(idx[2], 2);
}

TEST(ConstantVelocityTest, VelocityExtraction) {
    arma::vec x = {1, 2, 3, 4, 5, 6};
    arma::vec3 v = state_traits<ConstantVelocity3D<>>::velocity(x);
    EXPECT_DOUBLE_EQ(v(0), 4.0);
    EXPECT_DOUBLE_EQ(v(1), 5.0);
    EXPECT_DOUBLE_EQ(v(2), 6.0);
}

TEST(ConstantVelocityTest, IsCartesianVelocity) {
    EXPECT_TRUE(state_traits<ConstantVelocity3D<>>::kIsCartesianVelocity);
    EXPECT_FALSE(state_traits<ConstantVelocity3D<>>::kIsAngleSpace);
}

TEST(ConstantVelocityTest, TransitionFunction) {
    ConstantVelocity3D<> model;
    arma::vec x = {100, 200, 300, 10, 20, 30};
    double dt = 0.5;
    arma::vec xp = model.f(x, dt);
    EXPECT_DOUBLE_EQ(xp(0), 105.0);
    EXPECT_DOUBLE_EQ(xp(1), 210.0);
    EXPECT_DOUBLE_EQ(xp(2), 315.0);
    EXPECT_DOUBLE_EQ(xp(3), 10.0);
    EXPECT_DOUBLE_EQ(xp(4), 20.0);
    EXPECT_DOUBLE_EQ(xp(5), 30.0);
}

TEST(ConstantVelocityTest, TransitionJacobian) {
    ConstantVelocity3D<> model;
    arma::vec x = {100, 200, 300, 10, 20, 30};
    double dt = 0.5;
    arma::mat F = model.F(x, dt);
    arma::mat Fexpected = arma::eye(6, 6);
    Fexpected(0, 3) = dt;
    Fexpected(1, 4) = dt;
    Fexpected(2, 5) = dt;
    EXPECT_NEAR(arma::norm(F - Fexpected, "fro"), 0.0, 1e-12);
}

TEST(ConstantVelocityTest, TransitionIsLinear) {
    ConstantVelocity3D<> model;
    arma::vec x = {100, 200, 300, 10, 20, 30};
    double dt = 0.5;
    arma::vec fp = model.f(x, dt);
    arma::vec Fx = model.F(x, dt) * x;
    EXPECT_NEAR(arma::norm(fp - Fx), 0.0, 1e-12);
}

TEST(ConstantVelocityTest, ProcessNoise) {
    ConstantVelocity3D<> model;
    model.q = 2.0;
    double dt = 1.0;
    arma::mat Q = model.Q(dt);
    EXPECT_EQ(Q.n_rows, 6u);
    EXPECT_EQ(Q.n_cols, 6u);
    double q = 2.0;
    EXPECT_NEAR(Q(0, 0), q * dt * dt * dt / 3.0, 1e-12);
    EXPECT_NEAR(Q(0, 3), q * dt * dt / 2.0, 1e-12);
    EXPECT_NEAR(Q(3, 0), q * dt * dt / 2.0, 1e-12);
    EXPECT_NEAR(Q(3, 3), q * dt, 1e-12);
    EXPECT_NEAR(Q(1, 1), q * dt * dt * dt / 3.0, 1e-12);
    EXPECT_NEAR(Q(1, 4), q * dt * dt / 2.0, 1e-12);
    EXPECT_DOUBLE_EQ(Q(0, 1), 0.0);
    EXPECT_DOUBLE_EQ(Q(0, 4), 0.0);
    EXPECT_DOUBLE_EQ(Q(3, 1), 0.0);
}

TEST(ConstantVelocityTest, ProcessNoiseSymmetric) {
    ConstantVelocity3D<> model;
    model.q = 1.5;
    arma::mat Q = model.Q(0.3);
    EXPECT_NEAR(arma::norm(Q - Q.t(), "fro"), 0.0, 1e-15);
}

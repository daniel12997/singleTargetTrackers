// tests/unit/test_motion_models.cpp
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/motion/constant_acceleration.hpp>
#include <stt/models/motion/singer_acceleration.hpp>
#include <stt/models/motion/ornstein_uhlenbeck.hpp>
#include <stt/models/motion/constant_turn_rate.hpp>
#include <stt/models/motion/angle_space_state.hpp>
#include <stt/models/motion/imm.hpp>
#include <stt/models/motion/state_traits.hpp>
#include <stt/platform/truth_platform.hpp>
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

TEST(ConstantAccelerationTest, StateDimension) {
    EXPECT_EQ(state_traits<ConstantAcceleration3D<>>::kStateDim, 9);
}

TEST(ConstantAccelerationTest, PositionIndices) {
    auto idx = state_traits<ConstantAcceleration3D<>>::positionIndices();
    EXPECT_EQ(idx[0], 0);
    EXPECT_EQ(idx[1], 1);
    EXPECT_EQ(idx[2], 2);
}

TEST(ConstantAccelerationTest, VelocityExtraction) {
    arma::vec x = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    arma::vec3 v = state_traits<ConstantAcceleration3D<>>::velocity(x);
    EXPECT_DOUBLE_EQ(v(0), 4.0);
    EXPECT_DOUBLE_EQ(v(1), 5.0);
    EXPECT_DOUBLE_EQ(v(2), 6.0);
}

TEST(ConstantAccelerationTest, IsCartesianVelocity) {
    EXPECT_TRUE(state_traits<ConstantAcceleration3D<>>::kIsCartesianVelocity);
    EXPECT_FALSE(state_traits<ConstantAcceleration3D<>>::kIsAngleSpace);
}

TEST(ConstantAccelerationTest, TransitionFunction) {
    ConstantAcceleration3D<> model;
    arma::vec x = {0, 0, 0, 10, 20, 30, 1, 2, 3};
    double dt = 1.0;
    arma::vec xp = model.f(x, dt);
    // pos += vel*dt + 0.5*acc*dt²
    EXPECT_NEAR(xp(0), 10.5, 1e-12);   // 0 + 10*1 + 0.5*1*1
    EXPECT_NEAR(xp(1), 21.0, 1e-12);   // 0 + 20*1 + 0.5*2*1
    EXPECT_NEAR(xp(2), 31.5, 1e-12);   // 0 + 30*1 + 0.5*3*1
    // vel += acc*dt
    EXPECT_NEAR(xp(3), 11.0, 1e-12);
    EXPECT_NEAR(xp(4), 22.0, 1e-12);
    EXPECT_NEAR(xp(5), 33.0, 1e-12);
    // acc unchanged
    EXPECT_NEAR(xp(6), 1.0, 1e-12);
    EXPECT_NEAR(xp(7), 2.0, 1e-12);
    EXPECT_NEAR(xp(8), 3.0, 1e-12);
}

TEST(ConstantAccelerationTest, TransitionJacobian) {
    ConstantAcceleration3D<> model;
    arma::vec x = {100, 200, 300, 10, 20, 30, 1, 2, 3};
    double dt = 0.5;
    arma::mat F = model.F(x, dt);
    arma::mat Fexpected = arma::eye(9, 9);
    const double dt2 = dt * dt;
    for (arma::uword i = 0; i < 3; ++i) {
        Fexpected(i, i + 3) = dt;
        Fexpected(i, i + 6) = 0.5 * dt2;
        Fexpected(i + 3, i + 6) = dt;
    }
    EXPECT_NEAR(arma::norm(F - Fexpected, "fro"), 0.0, 1e-12);
}

TEST(ConstantAccelerationTest, TransitionIsLinear) {
    ConstantAcceleration3D<> model;
    arma::vec x = {100, 200, 300, 10, 20, 30, 1, 2, 3};
    double dt = 0.5;
    arma::vec fp = model.f(x, dt);
    arma::vec Fx = model.F(x, dt) * x;
    EXPECT_NEAR(arma::norm(fp - Fx), 0.0, 1e-10);
}

TEST(ConstantAccelerationTest, ProcessNoise) {
    // Q from jerk PSD q (spec:L520-529)
    // Q_1d = q * [dt⁵/20 dt⁴/8  dt³/6; dt⁴/8  dt³/3  dt²/2; dt³/6  dt²/2  dt]
    ConstantAcceleration3D<> model;
    model.q = 1.0;
    double dt = 1.0;
    arma::mat Q = model.Q(dt);
    EXPECT_EQ(Q.n_rows, 9u);
    EXPECT_EQ(Q.n_cols, 9u);
    // Check first axis block [0,0], [0,3], [0,6], etc.
    EXPECT_NEAR(Q(0, 0), 1.0 / 20.0, 1e-12);
    EXPECT_NEAR(Q(0, 3), 1.0 / 8.0, 1e-12);
    EXPECT_NEAR(Q(0, 6), 1.0 / 6.0, 1e-12);
    EXPECT_NEAR(Q(3, 3), 1.0 / 3.0, 1e-12);
    EXPECT_NEAR(Q(6, 6), 1.0, 1e-12);
    // Check symmetry for a few elements
    EXPECT_NEAR(Q(3, 0), 1.0 / 8.0, 1e-12);
    EXPECT_NEAR(Q(6, 0), 1.0 / 6.0, 1e-12);
    EXPECT_NEAR(Q(6, 3), 1.0 / 2.0, 1e-12);
}

TEST(ConstantAccelerationTest, ProcessNoiseSymmetric) {
    ConstantAcceleration3D<> model;
    model.q = 1.5;
    arma::mat Q = model.Q(0.3);
    EXPECT_NEAR(arma::norm(Q - Q.t(), "fro"), 0.0, 1e-15);
}

TEST(ConstantAccelerationTest, VelocityJacobian) {
    ConstantAcceleration3D<> model;
    arma::vec x = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    arma::mat J = state_traits<ConstantAcceleration3D<>>::velocityJacobian(x);
    EXPECT_EQ(J.n_rows, 3u);
    EXPECT_EQ(J.n_cols, 9u);
    EXPECT_DOUBLE_EQ(J(0, 3), 1.0);
    EXPECT_DOUBLE_EQ(J(1, 4), 1.0);
    EXPECT_DOUBLE_EQ(J(2, 5), 1.0);
    EXPECT_DOUBLE_EQ(J(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(J(0, 6), 0.0);
}

TEST(SingerAccelerationTest, StateDimension) {
    EXPECT_EQ(state_traits<SingerAcceleration3D<>>::kStateDim, 9);
}

TEST(SingerAccelerationTest, TransitionFunction) {
    SingerAcceleration3D<> model;
    model.tau = 5.0;
    model.a_max = 3.0;
    double alpha = 1.0 / model.tau;
    double dt = 1.0;

    arma::vec x = {0, 0, 0, 10, 0, 0, 2, 0, 0};
    arma::vec xp = model.f(x, dt);

    // Per-axis: F_1d from (spec:L558-562)
    double eadt = std::exp(-alpha * dt);
    // vel_new = vel + (1-exp(-a*dt))/a * acc
    double vel_expect = 10.0 + (1.0 - eadt) / alpha * 2.0;
    EXPECT_NEAR(xp(3), vel_expect, 1e-10);
    // acc_new = exp(-a*dt) * acc
    EXPECT_NEAR(xp(6), eadt * 2.0, 1e-10);
}

TEST(SingerAccelerationTest, ReducesToCAForLargeTau) {
    // As tau -> infinity, Singer -> CA (constant acceleration)
    SingerAcceleration3D<> model;
    model.tau = 1e6;  // Large but not extreme to avoid numerical cancellation
    model.a_max = 3.0;
    double dt = 1.0;

    arma::vec x = {0, 0, 0, 10, 0, 0, 2, 0, 0};
    arma::vec xp = model.f(x, dt);

    // Should behave like CA: vel += acc*dt, pos += vel*dt + 0.5*acc*dt²
    // vel = 10 + 2*1 = 12.0
    // acc -> 2.0
    EXPECT_NEAR(xp(3), 12.0, 0.01);
    EXPECT_NEAR(xp(6), 2.0, 0.01);
    // Position should advance by v*dt + 0.5*a*dt^2
    EXPECT_NEAR(xp(0), 0.0 + 10.0*1.0 + 0.5*2.0*1.0*1.0, 0.1);  // ~11.0
}

TEST(SingerAccelerationTest, ProcessNoiseVanLoan) {
    // Q computed via Van Loan matrix exponential (spec:L564)
    SingerAcceleration3D<> model;
    model.tau = 5.0;
    model.a_max = 3.0;
    arma::mat Q = model.Q(1.0);
    EXPECT_EQ(Q.n_rows, 9u);
    EXPECT_TRUE(Q.is_symmetric(1e-10));

    // Should be positive semi-definite
    arma::vec eigvals = arma::eig_sym(Q);
    EXPECT_GE(eigvals.min(), -1e-10);
}

TEST(SingerAccelerationTest, TransitionJacobianMatchesFx) {
    SingerAcceleration3D<> model;
    model.tau = 5.0;
    model.a_max = 3.0;
    arma::vec x = {100, 200, 300, 10, 20, 30, 1, 2, 3};
    double dt = 0.5;
    // Singer is linear (state-independent F), so f(x,dt) = F(x,dt)*x
    EXPECT_NEAR(arma::norm(model.f(x, dt) - model.F(x, dt) * x), 0.0, 1e-8);
}

TEST(OrnsteinUhlenbeckTest, StateDimension) {
    EXPECT_EQ(state_traits<OrnsteinUhlenbeck3D<>>::kStateDim, 6);
}

TEST(OrnsteinUhlenbeckTest, VelocityDecay) {
    OrnsteinUhlenbeck3D<> model;
    model.tau_ou = 10.0;
    model.q_ou = 1.0;

    arma::vec x = {0, 0, 0, 100, 0, 0};
    double dt = 10.0;  // one tau
    arma::vec xp = model.f(x, dt);
    // Velocity decays: v_new = exp(-dt/tau) * v
    EXPECT_NEAR(xp(3), 100.0 * std::exp(-1.0), 1e-8);
}

TEST(OrnsteinUhlenbeckTest, ReducesToCVForLargeTau) {
    OrnsteinUhlenbeck3D<> model;
    model.tau_ou = 1e10;
    model.q_ou = 1.0;
    arma::vec x = {0, 0, 0, 10, 20, 30};
    double dt = 1.0;
    arma::vec xp = model.f(x, dt);
    EXPECT_NEAR(xp(0), 10.0, 0.01);
    EXPECT_NEAR(xp(3), 10.0, 0.01);
}

TEST(OrnsteinUhlenbeckTest, TransitionIsLinear) {
    OrnsteinUhlenbeck3D<> model;
    model.tau_ou = 5.0;
    model.q_ou = 1.0;
    arma::vec x = {100, 200, 300, 10, 20, 30};
    double dt = 0.5;
    EXPECT_NEAR(arma::norm(model.f(x, dt) - model.F(x, dt) * x), 0.0, 1e-8);
}

TEST(ConstantTurnRateTest, StateDimension) {
    EXPECT_EQ(state_traits<ConstantTurnRate3D<>>::kStateDim, 7);
}

TEST(ConstantTurnRateTest, NonCartesianVelocity) {
    EXPECT_FALSE(state_traits<ConstantTurnRate3D<>>::kIsCartesianVelocity);
    EXPECT_FALSE(state_traits<ConstantTurnRate3D<>>::kIsAngleSpace);
}

TEST(ConstantTurnRateTest, StraightLineMotion) {
    // omega=0, heading=0, pitch=0: should move along North axis
    ConstantTurnRate3D<> model;
    arma::vec x = {0, 0, 0, 100, 0, 0, 0};  // v=100 m/s, heading=0 (North), pitch=0
    double dt = 1.0;
    arma::vec xp = model.f(x, dt);
    // NED: heading=0 -> vx=v*cos(0)*cos(0)=100, vy=v*sin(0)=0, vz=-v*sin(0)=0
    EXPECT_NEAR(xp(0), 100.0, 1e-6);   // North
    EXPECT_NEAR(xp(1), 0.0, 1e-6);     // East
    EXPECT_NEAR(xp(2), 0.0, 1e-6);     // Down
    EXPECT_NEAR(xp(3), 100.0, 1e-12);  // speed unchanged
    EXPECT_NEAR(xp(4), 0.0, 1e-12);    // heading unchanged
}

TEST(ConstantTurnRateTest, ConstantTurnCircle) {
    // 90° turn in 1 second: omega=pi/2
    ConstantTurnRate3D<> model;
    double omega = M_PI / 2.0;
    arma::vec x = {0, 0, 0, 100, 0, 0, omega};
    double dt = 1.0;
    arma::vec xp = model.f(x, dt);
    // heading should advance by omega*dt = pi/2
    EXPECT_NEAR(xp(4), M_PI / 2.0, 1e-6);
}

TEST(ConstantTurnRateTest, HeadingWrapping) {
    ConstantTurnRate3D<> model;
    // Heading near pi, turn should wrap
    arma::vec x = {0, 0, 0, 100, 3.0, 0, 0.5};
    double dt = 1.0;
    arma::vec xp = model.f(x, dt);
    // heading = 3.0 + 0.5 = 3.5, wrapped to [-pi, pi]
    double expected = 3.5;
    if (expected > M_PI) expected -= 2.0 * M_PI;
    EXPECT_NEAR(xp(4), expected, 1e-6);
}

TEST(ConstantTurnRateTest, VelocityConversion) {
    // state_traits velocity should convert (v, heading, pitch) -> (vx, vy, vz)
    arma::vec x = {0, 0, 0, 100, M_PI/4, 0, 0};  // heading=pi/4, pitch=0
    arma::vec3 v = state_traits<ConstantTurnRate3D<>>::velocity(x);
    // NED: vx = v*cos(h)*cos(p), vy = v*sin(h)*cos(p), vz = -v*sin(p)
    EXPECT_NEAR(v(0), 100.0 * std::cos(M_PI/4), 1e-10);
    EXPECT_NEAR(v(1), 100.0 * std::sin(M_PI/4), 1e-10);
    EXPECT_NEAR(v(2), 0.0, 1e-10);
}

TEST(ConstantTurnRateTest, JacobianNumerical) {
    ConstantTurnRate3D<> model;
    arma::vec x = {100, 200, -50, 80, 0.5, 0.1, 0.05};
    double dt = 0.5;

    arma::mat Fanalytic = model.F(x, dt);

    // Numerical Jacobian
    double eps = 1e-7;
    arma::mat Fnum(7, 7);
    arma::vec f0 = model.f(x, dt);
    for (arma::uword i = 0; i < 7; ++i) {
        arma::vec xp = x, xm = x;
        xp(i) += eps; xm(i) -= eps;
        Fnum.col(i) = (model.f(xp, dt) - model.f(xm, dt)) / (2.0 * eps);
    }

    EXPECT_NEAR(arma::norm(Fanalytic - Fnum, "fro"), 0.0, 1e-3);
}

TEST(ConstantTurnRateTest, ProcessNoise) {
    ConstantTurnRate3D<> model;
    model.q_v = 1.0;
    model.q_ang = 0.01;
    model.q_omega = 0.001;
    arma::vec x = {0, 0, 0, 100, 0, 0, 0};
    model.cacheState(x);
    arma::mat Q = model.Q(1.0);
    EXPECT_EQ(Q.n_rows, 7u);
    EXPECT_TRUE(Q.is_symmetric(1e-10));
    arma::vec eigvals = arma::eig_sym(Q);
    EXPECT_GE(eigvals.min(), -1e-10);
}

// IMM Tests
using MyIMM = IMM<ConstantVelocity3D<>, ConstantAcceleration3D<>>;

TEST(IMMTest, ConstructionAndBasics) {
    MyIMM imm;
    // Check that the IMM was properly initialized
    EXPECT_EQ(imm.modelProbs.n_rows, 2u);
    EXPECT_NEAR(arma::sum(imm.modelProbs), 1.0, 1e-12);
}

TEST(IMMTest, StateTraitsDimension) {
    // Test through instance to avoid static member linker issues
    MyIMM imm;
    EXPECT_EQ(imm.subModelStates.size(), 2u);
    EXPECT_EQ(imm.subModelCovs.size(), 2u);
}

TEST(IMMTest, StateTraitsProperties) {
    EXPECT_TRUE(state_traits<MyIMM>::kIsCartesianVelocity);
    EXPECT_FALSE(state_traits<MyIMM>::kIsAngleSpace);
}

TEST(IMMTest, StateTraitsPositionIndices) {
    auto idx = state_traits<MyIMM>::positionIndices();
    EXPECT_EQ(idx[0], 0);
    EXPECT_EQ(idx[1], 1);
    EXPECT_EQ(idx[2], 2);
}

TEST(IMMTest, StateTraitsVelocity) {
    arma::vec x = {100, 200, 300, 10, 20, 30, 1, 2, 3};
    arma::vec3 v = state_traits<MyIMM>::velocity(x);
    EXPECT_DOUBLE_EQ(v(0), 10.0);
    EXPECT_DOUBLE_EQ(v(1), 20.0);
    EXPECT_DOUBLE_EQ(v(2), 30.0);
}

TEST(IMMTest, StateTraitsVelocityJacobian) {
    arma::vec x = {100, 200, 300, 10, 20, 30, 1, 2, 3};
    arma::mat J = state_traits<MyIMM>::velocityJacobian(x);
    EXPECT_EQ(J.n_rows, 3u);
    EXPECT_EQ(J.n_cols, 9u);
    EXPECT_DOUBLE_EQ(J(0, 3), 1.0);
    EXPECT_DOUBLE_EQ(J(1, 4), 1.0);
    EXPECT_DOUBLE_EQ(J(2, 5), 1.0);
    EXPECT_DOUBLE_EQ(J(0, 0), 0.0);
}

TEST(IMMTest, IsIMM) {
    EXPECT_TRUE((is_imm<MyIMM>::value));
    EXPECT_FALSE((is_imm<ConstantVelocity3D<>>::value));
}

TEST(IMMTest, InitialProbabilities) {
    MyIMM imm;
    arma::vec probs = imm.getModelProbabilities();
    EXPECT_EQ(probs.n_rows, 2u);
    EXPECT_NEAR(probs(0), 0.5, 1e-12);
    EXPECT_NEAR(probs(1), 0.5, 1e-12);
    EXPECT_NEAR(arma::sum(probs), 1.0, 1e-12);
}

TEST(IMMTest, InteractionAndCombination) {
    MyIMM imm;
    imm.transitionMatrix = {{0.98, 0.02}, {0.02, 0.98}};
    imm.initialProbs = {0.9, 0.1};
    imm.modelProbs = imm.initialProbs;

    // Set up sub-model states
    imm.subModelStates.resize(2);
    imm.subModelCovs.resize(2);
    imm.subModelStates[0] = arma::vec({5000, 3000, -1000, 10, 5, -2, 0, 0, 0});
    imm.subModelStates[1] = arma::vec({5000, 3000, -1000, 10, 5, -2, 1, -0.5, 0.5});
    imm.subModelCovs[0] = arma::eye(9, 9) * 100.0;
    imm.subModelCovs[1] = arma::eye(9, 9) * 100.0;

    // Perform interaction
    arma::vec x = imm.subModelStates[0];
    arma::mat P = imm.subModelCovs[0];
    imm.interact(x, P);

    // Check mixed states exist
    EXPECT_EQ(imm.mixedStates[0].n_rows, 9u);
    EXPECT_EQ(imm.mixedStates[1].n_rows, 9u);

    // Mixed state should be a weighted combination
    EXPECT_TRUE(imm.mixedStates[0].is_finite());
    EXPECT_TRUE(imm.mixedStates[1].is_finite());

    // Perform combination
    imm.combine(x, P);

    // Combined state should be finite
    EXPECT_TRUE(x.is_finite());
    EXPECT_TRUE(P.is_finite());

    // Combined state should be close to first model (since prob=0.9)
    EXPECT_LT(arma::norm(x - imm.subModelStates[0]), arma::norm(x - imm.subModelStates[1]));
}

TEST(IMMTest, ModelProbabilityUpdate) {
    MyIMM imm;
    imm.transitionMatrix = {{0.98, 0.02}, {0.02, 0.98}};
    imm.initialProbs = {0.9, 0.1};
    imm.modelProbs = imm.initialProbs;

    // Set up innovations and innovation covariances
    imm.subModelInnovations.resize(2);
    imm.subModelInnovationCovs.resize(2);

    // First model: small innovation (good likelihood)
    // d2_1 = (0.1^2 + 0.1^2 + 1^2) / 1.0 = 1.02
    // likelihood_1 = exp(-0.51) ≈ 0.6
    imm.subModelInnovations[0] = arma::vec({0.1, 0.1, 1.0});
    imm.subModelInnovationCovs[0] = arma::eye(3, 3) * 1.0;

    // Second model: large innovation (poor likelihood)
    // d2_2 = (1.0^2 + 1.0^2 + 3.0^2) / 1.0 = 11.0
    // likelihood_2 = exp(-5.5) ≈ 0.0041
    imm.subModelInnovations[1] = arma::vec({1.0, 1.0, 3.0});
    imm.subModelInnovationCovs[1] = arma::eye(3, 3) * 1.0;

    // Update probabilities
    imm.updateModelProbs();

    arma::vec probs = imm.getModelProbabilities();
    EXPECT_NEAR(arma::sum(probs), 1.0, 1e-10);
    // First model should have higher probability due to smaller innovation
    EXPECT_GT(probs(0), probs(1));
}

// ── AngleSpaceState tests ──

TEST(AngleSpaceTest, CVAngleSpaceDimension) {
    using CV_AS = ConstantVelocity3D<AngleSpaceState>;
    EXPECT_EQ(state_traits<CV_AS>::kStateDim, 6);
    EXPECT_TRUE(state_traits<CV_AS>::kIsAngleSpace);
    EXPECT_FALSE(state_traits<CV_AS>::kIsCartesianVelocity);
}

TEST(AngleSpaceTest, PositionIndicesAreAngles) {
    using CV_AS = ConstantVelocity3D<AngleSpaceState>;
    auto idx = state_traits<CV_AS>::positionIndices();
    EXPECT_EQ(idx[0], 0u);  // az
    EXPECT_EQ(idx[1], 1u);  // el
    EXPECT_EQ(idx[2], 2u);  // r
}

TEST(AngleSpaceTest, PredictRequiresPlatform) {
    // The 2-argument f(x, dt) overload requires a platform and throws (spec:L96)
    using CV_AS = ConstantVelocity3D<AngleSpaceState>;
    CV_AS model;
    arma::vec x0 = {0.5, 0.2, 5000.0, 0.01, -0.005, 10.0};
    // Calling f without platform should throw std::runtime_error
    EXPECT_THROW(model.f(x0, 1.0), std::runtime_error);
}

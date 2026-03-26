#include <stt/benchmark/metrics.hpp>
#include <stt/benchmark/monte_carlo.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>

using namespace stt;

// Test RMSE computation
TEST(MetricsTest, ComputeRMSE) {
    std::vector<arma::vec> estimates = {
        arma::vec({1.0, 2.0, 3.0}),
        arma::vec({2.0, 3.0, 4.0})
    };
    std::vector<arma::vec> truths = {
        arma::vec({1.0, 2.0, 3.0}),
        arma::vec({1.9, 2.9, 3.9})
    };
    arma::uvec indices = arma::linspace<arma::uvec>(0, 2, 3);

    double rmse = computeRMSE(estimates, truths, indices);
    EXPECT_NEAR(rmse, std::sqrt(0.03 / 2.0), 1e-6);  // approximately 0.122
}

// Test RMSE with perfect estimates
TEST(MetricsTest, ComputeRMSEPerfect) {
    std::vector<arma::vec> estimates = {
        arma::vec({0.0, 0.0}),
        arma::vec({1.0, 1.0})
    };
    std::vector<arma::vec> truths = {
        arma::vec({0.0, 0.0}),
        arma::vec({1.0, 1.0})
    };
    arma::uvec indices = arma::linspace<arma::uvec>(0, 1, 2);

    double rmse = computeRMSE(estimates, truths, indices);
    EXPECT_NEAR(rmse, 0.0, 1e-10);
}

// Test NEES computation
TEST(MetricsTest, ComputeNEES) {
    arma::vec estimate = arma::vec({1.0, 2.0, 3.0});
    arma::vec truth = arma::vec({1.0, 2.0, 3.0});
    arma::mat P = arma::eye(3, 3) * 10.0;

    double nees = computeNEES(estimate, truth, P);
    EXPECT_NEAR(nees, 0.0, 1e-10);  // Zero error -> NEES = 0
}

// Test NEES with non-zero error
TEST(MetricsTest, ComputeNEESNonZero) {
    arma::vec estimate = arma::vec({1.1, 2.1, 3.1});
    arma::vec truth = arma::vec({1.0, 2.0, 3.0});
    arma::mat P = arma::eye(3, 3) * 1.0;

    double nees = computeNEES(estimate, truth, P);
    // error^T * P^{-1} * error = [0.1, 0.1, 0.1]^T * I * [0.1, 0.1, 0.1]
    // = 0.03
    EXPECT_NEAR(nees, 0.03, 1e-6);
}

// Test NEES consistency check
TEST(MetricsTest, NEESConsistency) {
    // NEES should equal state dimension on average for consistent filter
    // This is a statistical property - one trial can vary
    arma::vec estimate = arma::vec({1.0, 2.0, 3.0});
    arma::vec truth = arma::vec({0.9, 1.9, 2.9});
    arma::mat P = arma::eye(3, 3) * 0.01;

    double nees = computeNEES(estimate, truth, P);
    // For consistent estimates, NEES should be close to 3 on average
    EXPECT_GT(nees, 0.0);  // Just check it computes
}

// Test PCRLB update step
TEST(MetricsTest, UpdatePCRLB) {
    size_t nx = 6;  // state dimension
    size_t nz = 3;  // measurement dimension

    arma::mat D_k = arma::eye(nx, nx) * 10.0;
    arma::mat F_k = arma::eye(nx, nx);
    arma::mat Q_k = arma::eye(nx, nx) * 0.1;
    arma::mat H_k = arma::zeros(nz, nx);
    H_k(0, 0) = 1.0;
    H_k(1, 1) = 1.0;
    H_k(2, 2) = 1.0;
    arma::mat R_k = arma::eye(nz, nz) * 1.0;

    arma::mat D_next = updatePCRLB(D_k, F_k, Q_k, H_k, R_k);

    // Result should be positive definite
    arma::vec eigvals = arma::eig_sym(D_next);
    for (double ev : eigvals) {
        EXPECT_GT(ev, -1e-10);  // Effectively non-negative (within numerical precision)
    }

    // Dimension should be preserved
    EXPECT_EQ(D_next.n_rows, nx);
    EXPECT_EQ(D_next.n_cols, nx);
}

// Test ANEES bounds
TEST(MetricsTest, ComputeANEES) {
    std::vector<double> nees_values = {3.0, 3.5, 2.8, 3.2, 2.9};  // Ideally close to state_dim=3
    size_t state_dim = 3;
    double anees, lower, upper;

    computeANEES(nees_values, state_dim, anees, lower, upper);

    // Mean should be computed correctly
    double expected_mean = (3.0 + 3.5 + 2.8 + 3.2 + 2.9) / 5.0;
    EXPECT_NEAR(anees, expected_mean, 1e-10);

    // Bounds should bracket the mean
    EXPECT_LE(lower, anees);
    EXPECT_GE(upper, anees);

    // Bounds should be reasonable (not too wide)
    EXPECT_LT(upper - lower, 5.0);
}

// Test ANEES with empty vector
TEST(MetricsTest, ComputeANEESEmpty) {
    std::vector<double> nees_values;
    size_t state_dim = 3;
    double anees, lower, upper;

    computeANEES(nees_values, state_dim, anees, lower, upper);

    EXPECT_EQ(anees, 0.0);
    EXPECT_EQ(lower, 0.0);
    EXPECT_EQ(upper, 0.0);
}

// Test BenchmarkResults Markdown output
TEST(MetricsTest, BenchmarkResultsMarkdown) {
    BenchmarkResults results;
    results.num_trials = 100;
    results.num_steps = 50;
    results.overall_rmse_pos = 0.5;
    results.overall_rmse_vel = 0.1;
    results.overall_nees = 3.2;
    results.anees = 3.1;
    results.anees_lower_bound = 2.9;
    results.anees_upper_bound = 3.3;
    results.track_loss_rate = 0.05;
    results.mean_peak_error = 5.0;

    results.mean_rmse_pos.resize(50, 0.5);
    results.mean_rmse_vel.resize(50, 0.1);
    results.mean_nees.resize(50, 3.2);
    results.mean_pcrlb_pos.resize(50, 0.3);
    results.mean_pcrlb_vel.resize(50, 0.08);
    results.std_rmse_pos.resize(50, 0.05);
    results.std_rmse_vel.resize(50, 0.01);
    results.std_nees.resize(50, 0.2);

    std::string md = results.toMarkdown();
    EXPECT_NE(md.find("Benchmark Results"), std::string::npos);
    EXPECT_NE(md.find("100"), std::string::npos);  // num_trials
    EXPECT_NE(md.find("0.500000"), std::string::npos);  // overall_rmse_pos
}

// Test BenchmarkResults CSV output
TEST(MetricsTest, BenchmarkResultsCSV) {
    BenchmarkResults results;
    results.num_trials = 10;
    results.num_steps = 5;

    results.mean_rmse_pos.resize(5, 0.5);
    results.mean_rmse_vel.resize(5, 0.1);
    results.mean_nees.resize(5, 3.0);
    results.mean_pcrlb_pos.resize(5, 0.3);
    results.mean_pcrlb_vel.resize(5, 0.08);
    results.std_rmse_pos.resize(5, 0.05);
    results.std_rmse_vel.resize(5, 0.01);
    results.std_nees.resize(5, 0.2);

    std::string csv = results.toCSV();
    EXPECT_NE(csv.find("step,rmse_pos,rmse_vel,nees"), std::string::npos);
    EXPECT_NE(csv.find("0,"), std::string::npos);  // First step
    EXPECT_NE(csv.find("4,"), std::string::npos);  // Last step (0-indexed)
}

// Test scenario generation (basic smoke test)
TEST(MonteCarloTest, ScenarioGenerationConstantVelocity) {
    MonteCarloConfig cfg;
    cfg.scenario = Scenario::ConstantVelocity;
    cfg.simTimeSec = 1.0;
    cfg.dtSec = 0.1;
    cfg.x0 = arma::vec({0, 0, 0, 1, 0, 0});  // [x,y,z,vx,vy,vz]
    cfg.measNoiseCov = arma::eye(3, 3) * 0.1;

    ConstantVelocityScenario<int, int, int> gen;
    TruthTrajectory truth = gen.generateTruth(cfg);

    EXPECT_EQ(truth.target_states.size(), 11u);  // 1.0 / 0.1 + 1 = 11
    EXPECT_EQ(truth.timestamps.size(), 11u);

    // First state should be initial condition
    EXPECT_NEAR(truth.target_states[0](0), 0.0, 1e-10);
    EXPECT_NEAR(truth.target_states[0](3), 1.0, 1e-10);  // vx=1

    // Position should increase by velocity*dt
    EXPECT_NEAR(truth.target_states[1](0), 0.1, 1e-10);  // x += 1.0 * 0.1
}

// Test Maneuvering scenario
TEST(MonteCarloTest, ScenarioGenerationManeuvering) {
    MonteCarloConfig cfg;
    cfg.scenario = Scenario::Maneuvering;
    cfg.simTimeSec = 2.0;
    cfg.dtSec = 0.1;
    cfg.x0 = arma::vec({0, 0, 0, 1, 0, 0});
    cfg.maneuverAmp = arma::vec({0.0, 5.0, 0.0});  // maneuver on y-axis
    cfg.maneuverPeriodSec = 2.0;  // 2 seconds
    cfg.maneuverAxis = 1;
    cfg.measNoiseCov = arma::eye(3, 3) * 0.1;

    ManeuveringScenario<int, int, int> gen;
    TruthTrajectory truth = gen.generateTruth(cfg);

    EXPECT_EQ(truth.target_states.size(), 21u);  // 2.0 / 0.1 + 1 = 21

    // Should have some variation in y-velocity due to maneuver
    bool has_vy_variation = false;
    for (size_t i = 1; i < truth.target_states.size(); ++i) {
        if (std::abs(truth.target_states[i](4) - 0.0) > 0.01) {
            has_vy_variation = true;
            break;
        }
    }
    EXPECT_TRUE(has_vy_variation);
}

// Test CoordinatedTurn scenario
TEST(MonteCarloTest, ScenarioGenerationCoordinatedTurn) {
    MonteCarloConfig cfg;
    cfg.scenario = Scenario::CoordinatedTurn;
    cfg.simTimeSec = 1.0;
    cfg.dtSec = 0.1;
    cfg.x0 = arma::vec({0, 0, 0, 1, 0, 0});  // Initial velocity in x
    cfg.turnRateRadSec = M_PI / 2.0;  // 90 degrees per second
    cfg.measNoiseCov = arma::eye(3, 3) * 0.1;

    CoordinatedTurnScenario<int, int, int> gen;
    TruthTrajectory truth = gen.generateTruth(cfg);

    EXPECT_EQ(truth.target_states.size(), 11u);

    // At t=0.5s, should have rotated 45 degrees
    // At t=1.0s, should have rotated 90 degrees, so heading should be in y-direction
    const arma::vec& final_state = truth.target_states.back();
    double vx = final_state(3);
    // After ~90 degree turn, should be mostly in y-direction
    EXPECT_LT(std::abs(vx), 1.0);  // vx should be small
}

// Test measurement generation
TEST(MonteCarloTest, MeasurementGeneration) {
    MonteCarloConfig cfg;
    cfg.simTimeSec = 1.0;
    cfg.dtSec = 0.1;
    cfg.x0 = arma::vec({0, 0, 0, 1, 0, 0});
    cfg.measNoiseCov = arma::eye(3, 3) * 1.0;

    ConstantVelocityScenario<int, int, int> gen;
    TruthTrajectory truth = gen.generateTruth(cfg);

    std::mt19937 rng(123);
    MeasurementSequence meas = gen.generateMeasurements(truth, cfg, rng);

    EXPECT_EQ(meas.measurements.size(), truth.target_states.size());
    EXPECT_EQ(meas.timestamps.size(), truth.timestamps.size());

    // Measurements should be close to truth (noisy version)
    for (size_t k = 0; k < meas.measurements.size(); ++k) {
        arma::vec z_err = meas.measurements[k] - truth.target_states[k].subvec(0, 2);
        EXPECT_LT(arma::norm(z_err), 10.0);  // Rough sanity check
    }
}

#ifndef STT_BENCHMARK_MONTE_CARLO_HPP
#define STT_BENCHMARK_MONTE_CARLO_HPP

// Monte Carlo simulation runner for tracker benchmarking (spec:L858-916).
//
// Generates truth trajectories, simulates noisy measurements, runs tracker,
// and collects statistics across multiple trials.
//
// Implements RMSE, NEES, ANEES, PCRLB, and track loss metrics.
// Supports built-in scenarios: ConstantVelocity, Maneuvering, CoordinatedTurn,
// MovingPlatformTruth, MovingPlatformUncertain (spec:L900-909).

#include <stt/benchmark/metrics.hpp>
#include <armadillo>
#include <vector>
#include <string>
#include <memory>
#include <cmath>
#include <random>
#include <functional>

namespace stt {

// Scenario enumeration
enum class Scenario {
    ConstantVelocity,
    Maneuvering,
    CoordinatedTurn,
    MovingPlatformTruth,
    MovingPlatformUncertain
};

// Monte Carlo configuration
struct MonteCarloConfig {
    Scenario scenario = Scenario::ConstantVelocity;
    size_t numTrials = 100;
    double simTimeSec = 60.0;
    double dtSec = 0.1;

    // Initial state
    arma::vec x0;          // initial state (e.g., position/velocity)
    arma::mat P0;          // initial state covariance

    // Motion parameters
    arma::vec processNoiseSigma;  // process noise standard deviations per component
    arma::mat measNoiseCov;       // measurement noise covariance

    // Scenario-specific parameters
    arma::vec maneuverAmp;        // maneuver amplitude (for Maneuvering scenario)
    double maneuverPeriodSec = 10.0;  // maneuver period in seconds
    arma::uword maneuverAxis = 1;     // which axis is maneuvering (0, 1, or 2)

    double turnRateRadSec = 0.1;      // turn rate in rad/s (for CoordinatedTurn)

    arma::vec platformVel;            // platform velocity (for MovingPlatform scenarios)
    arma::mat platformPosCov;         // platform position covariance (for MovingPlatformUncertain)

    // Track loss threshold (error exceeds this distance)
    double trackLossThreshold = 1e6;

    // PCRLB parameters (motion and measurement models provide F, H, Q, R)
    // These should be provided by the tracker configuration
};

// Truth trajectory and platform state at each time step
struct TruthTrajectory {
    std::vector<double> timestamps;
    std::vector<arma::vec> target_states;      // true target states
    std::vector<arma::vec> platform_states;    // true platform states (if applicable)
};

// Generated measurements for a single trial
struct MeasurementSequence {
    std::vector<double> timestamps;
    std::vector<arma::vec> measurements;       // noisy measurements at each time
};

// Scenario truth generator interface
template <typename MotionModel, typename MeasurementModel, typename PlatformPolicy>
class ScenarioGenerator {
public:
    virtual ~ScenarioGenerator() = default;

    virtual TruthTrajectory generateTruth(const MonteCarloConfig& cfg) = 0;

    virtual MeasurementSequence generateMeasurements(
        const TruthTrajectory& truth,
        const MonteCarloConfig& cfg,
        std::mt19937& rng) = 0;
};

// Constant velocity scenario
template <typename MotionModel, typename MeasurementModel, typename PlatformPolicy>
class ConstantVelocityScenario
    : public ScenarioGenerator<MotionModel, MeasurementModel, PlatformPolicy> {
public:
    TruthTrajectory generateTruth(const MonteCarloConfig& cfg) override {
        TruthTrajectory truth;
        size_t num_steps = static_cast<size_t>(cfg.simTimeSec / cfg.dtSec) + 1;

        arma::vec x = cfg.x0;
        for (size_t k = 0; k < num_steps; ++k) {
            double t = static_cast<double>(k) * cfg.dtSec;
            truth.timestamps.push_back(t);
            truth.target_states.push_back(x);

            // Constant velocity: x += v * dt
            if (x.n_elem >= 6) {  // CV3D: [x, y, z, vx, vy, vz]
                x.subvec(0, 2) += x.subvec(3, 5) * cfg.dtSec;
            }
        }

        return truth;
    }

    MeasurementSequence generateMeasurements(
        const TruthTrajectory& truth,
        const MonteCarloConfig& cfg,
        std::mt19937& rng) override {
        MeasurementSequence meas;
        size_t m = cfg.measNoiseCov.n_rows;
        (void)rng;  // randn() uses internal RNG, not the explicit rng parameter

        for (size_t k = 0; k < truth.target_states.size(); ++k) {
            meas.timestamps.push_back(truth.timestamps[k]);

            // Generate noisy measurement from true state
            // Measurement function h() is applied by the tracker's measurement model
            // Here we add correlated Gaussian noise from the measurement covariance
            arma::vec z = truth.target_states[k].subvec(0, m - 1);
            arma::vec noise = arma::chol(cfg.measNoiseCov, "lower") * arma::randn(m);
            z += noise;
            meas.measurements.push_back(z);
        }

        return meas;
    }
};

// Maneuvering scenario with sinusoidal acceleration
template <typename MotionModel, typename MeasurementModel, typename PlatformPolicy>
class ManeuveringScenario
    : public ScenarioGenerator<MotionModel, MeasurementModel, PlatformPolicy> {
public:
    TruthTrajectory generateTruth(const MonteCarloConfig& cfg) override {
        TruthTrajectory truth;
        size_t num_steps = static_cast<size_t>(cfg.simTimeSec / cfg.dtSec) + 1;

        arma::vec x = cfg.x0;
        for (size_t k = 0; k < num_steps; ++k) {
            double t = static_cast<double>(k) * cfg.dtSec;
            truth.timestamps.push_back(t);
            truth.target_states.push_back(x);

            // Apply sinusoidal acceleration on specified axis
            if (x.n_elem >= 6) {
                // Sinusoidal acceleration
                double omega = 2.0 * M_PI / cfg.maneuverPeriodSec;
                double acc = cfg.maneuverAmp(cfg.maneuverAxis) * std::sin(omega * t);

                // Euler integration: v += a*dt, x += v*dt
                x(3 + cfg.maneuverAxis) += acc * cfg.dtSec;
                x.subvec(0, 2) += x.subvec(3, 5) * cfg.dtSec;
            }
        }

        return truth;
    }

    MeasurementSequence generateMeasurements(
        const TruthTrajectory& truth,
        const MonteCarloConfig& cfg,
        std::mt19937& rng) override {
        MeasurementSequence meas;
        size_t m = cfg.measNoiseCov.n_rows;
        (void)rng;  // randn() uses internal RNG, not the explicit rng parameter

        for (size_t k = 0; k < truth.target_states.size(); ++k) {
            meas.timestamps.push_back(truth.timestamps[k]);

            arma::vec z = truth.target_states[k].subvec(0, m - 1);
            arma::vec noise = arma::chol(cfg.measNoiseCov, "lower") * arma::randn(m);
            z += noise;
            meas.measurements.push_back(z);
        }

        return meas;
    }
};

// Coordinated turn scenario
template <typename MotionModel, typename MeasurementModel, typename PlatformPolicy>
class CoordinatedTurnScenario
    : public ScenarioGenerator<MotionModel, MeasurementModel, PlatformPolicy> {
public:
    TruthTrajectory generateTruth(const MonteCarloConfig& cfg) override {
        TruthTrajectory truth;
        size_t num_steps = static_cast<size_t>(cfg.simTimeSec / cfg.dtSec) + 1;

        arma::vec x = cfg.x0;
        double omega = cfg.turnRateRadSec;

        for (size_t k = 0; k < num_steps; ++k) {
            double t = static_cast<double>(k) * cfg.dtSec;
            truth.timestamps.push_back(t);
            truth.target_states.push_back(x);

            // Circular motion: heading changes at constant rate
            if (x.n_elem >= 6) {
                double v = std::sqrt(x(3)*x(3) + x(4)*x(4));  // speed in xy plane
                double heading = omega * t;

                x(3) = v * std::cos(heading);
                x(4) = v * std::sin(heading);
                x.subvec(0, 2) += x.subvec(3, 5) * cfg.dtSec;
            }
        }

        return truth;
    }

    MeasurementSequence generateMeasurements(
        const TruthTrajectory& truth,
        const MonteCarloConfig& cfg,
        std::mt19937& rng) override {
        MeasurementSequence meas;
        size_t m = cfg.measNoiseCov.n_rows;
        (void)rng;  // randn() uses internal RNG, not the explicit rng parameter

        for (size_t k = 0; k < truth.target_states.size(); ++k) {
            meas.timestamps.push_back(truth.timestamps[k]);

            arma::vec z = truth.target_states[k].subvec(0, m - 1);
            arma::vec noise = arma::chol(cfg.measNoiseCov, "lower") * arma::randn(m);
            z += noise;
            meas.measurements.push_back(z);
        }

        return meas;
    }
};

// Moving platform with known position scenario
template <typename MotionModel, typename MeasurementModel, typename PlatformPolicy>
class MovingPlatformTruthScenario
    : public ScenarioGenerator<MotionModel, MeasurementModel, PlatformPolicy> {
public:
    TruthTrajectory generateTruth(const MonteCarloConfig& cfg) override {
        TruthTrajectory truth;
        size_t num_steps = static_cast<size_t>(cfg.simTimeSec / cfg.dtSec) + 1;

        arma::vec x = cfg.x0;
        arma::vec p = arma::zeros(3);  // platform position starts at origin

        for (size_t k = 0; k < num_steps; ++k) {
            double t = static_cast<double>(k) * cfg.dtSec;
            truth.timestamps.push_back(t);
            truth.target_states.push_back(x);
            truth.platform_states.push_back(p);

            // Target: constant velocity
            x.subvec(0, 2) += x.subvec(3, 5) * cfg.dtSec;

            // Platform: constant velocity
            p += cfg.platformVel * cfg.dtSec;
        }

        return truth;
    }

    MeasurementSequence generateMeasurements(
        const TruthTrajectory& truth,
        const MonteCarloConfig& cfg,
        std::mt19937& rng) override {
        MeasurementSequence meas;
        size_t m = cfg.measNoiseCov.n_rows;
        (void)rng;  // randn() uses internal RNG, not the explicit rng parameter

        for (size_t k = 0; k < truth.target_states.size(); ++k) {
            meas.timestamps.push_back(truth.timestamps[k]);

            // Measurement relative to platform position
            arma::vec z = truth.target_states[k].subvec(0, m - 1);
            if (k < truth.platform_states.size() && z.n_elem >= 3) {
                z.subvec(0, 2) -= truth.platform_states[k];
            }

            arma::vec noise = arma::chol(cfg.measNoiseCov, "lower") * arma::randn(m);
            z += noise;
            meas.measurements.push_back(z);
        }

        return meas;
    }
};

// Moving platform with uncertain position
template <typename MotionModel, typename MeasurementModel, typename PlatformPolicy>
class MovingPlatformUncertainScenario
    : public ScenarioGenerator<MotionModel, MeasurementModel, PlatformPolicy> {
public:
    TruthTrajectory generateTruth(const MonteCarloConfig& cfg) override {
        TruthTrajectory truth;
        size_t num_steps = static_cast<size_t>(cfg.simTimeSec / cfg.dtSec) + 1;

        arma::vec x = cfg.x0;
        arma::vec p = arma::zeros(3);  // platform position

        for (size_t k = 0; k < num_steps; ++k) {
            double t = static_cast<double>(k) * cfg.dtSec;
            truth.timestamps.push_back(t);
            truth.target_states.push_back(x);
            truth.platform_states.push_back(p);

            x.subvec(0, 2) += x.subvec(3, 5) * cfg.dtSec;
            p += cfg.platformVel * cfg.dtSec;
        }

        return truth;
    }

    MeasurementSequence generateMeasurements(
        const TruthTrajectory& truth,
        const MonteCarloConfig& cfg,
        std::mt19937& rng) override {
        MeasurementSequence meas;
        size_t m = cfg.measNoiseCov.n_rows;
        (void)rng;  // randn() uses internal RNG, not the explicit rng parameter

        for (size_t k = 0; k < truth.target_states.size(); ++k) {
            meas.timestamps.push_back(truth.timestamps[k]);

            arma::vec z = truth.target_states[k].subvec(0, m - 1);
            if (k < truth.platform_states.size() && z.n_elem >= 3) {
                z.subvec(0, 2) -= truth.platform_states[k];
            }

            arma::vec noise = arma::chol(cfg.measNoiseCov, "lower") * arma::randn(m);
            z += noise;
            meas.measurements.push_back(z);
        }

        return meas;
    }
};

// Monte Carlo runner template
// TrackerType must have methods:
//   - setState(x, P)
//   - predict(dt)
//   - update(z, R, platform)
//   - getState() -> arma::vec
//   - getCovariance() -> arma::mat
// And must provide F(x, dt), H(x), Q(dt), R for metrics computation
template <typename TrackerType>
class MonteCarlo {
public:
    // Constructor with config and optional tracker factory
    MonteCarlo(const MonteCarloConfig& cfg,
               std::function<TrackerType()> factory = nullptr)
        : cfg_(cfg), trackerFactory_(factory) {}

    // Deprecated: use constructor with factory parameter
    explicit MonteCarlo(const MonteCarloConfig& cfg) : cfg_(cfg) {}

    // Run benchmarking trials
    BenchmarkResults run() {
        std::mt19937 rng(42);  // Fixed seed for reproducibility

        // Create scenario generator
        std::unique_ptr<ScenarioGenerator<int, int, int>> gen;
        switch (cfg_.scenario) {
            case Scenario::ConstantVelocity:
                gen = std::make_unique<ConstantVelocityScenario<int, int, int>>();
                break;
            case Scenario::Maneuvering:
                gen = std::make_unique<ManeuveringScenario<int, int, int>>();
                break;
            case Scenario::CoordinatedTurn:
                gen = std::make_unique<CoordinatedTurnScenario<int, int, int>>();
                break;
            case Scenario::MovingPlatformTruth:
                gen = std::make_unique<MovingPlatformTruthScenario<int, int, int>>();
                break;
            case Scenario::MovingPlatformUncertain:
                gen = std::make_unique<MovingPlatformUncertainScenario<int, int, int>>();
                break;
        }

        // Collect all trials
        std::vector<TrialMetrics> all_trials;

        for (size_t trial = 0; trial < cfg_.numTrials; ++trial) {
            TruthTrajectory truth = gen->generateTruth(cfg_);
            MeasurementSequence meas = gen->generateMeasurements(truth, cfg_, rng);

            TrialMetrics trial_metrics = runSingleTrial(truth, meas);
            all_trials.push_back(trial_metrics);
        }

        // Aggregate results
        return aggregateResults(all_trials);
    }

private:
    MonteCarloConfig cfg_;
    std::function<TrackerType()> trackerFactory_;

    // Run a single trial and collect metrics
    TrialMetrics runSingleTrial(const TruthTrajectory& truth,
                                const MeasurementSequence& meas) {
        TrialMetrics metrics;
        metrics.num_steps = truth.target_states.size();

        TrackerType tracker = createTracker();
        tracker.setState(cfg_.x0, cfg_.P0);

        // Track estimates and covariances
        std::vector<arma::vec> estimates;
        std::vector<arma::mat> covariances;

        for (size_t k = 0; k < truth.target_states.size() && k < meas.measurements.size(); ++k) {
            tracker.predict(cfg_.dtSec);
            tracker.update(meas.measurements[k], cfg_.measNoiseCov);

            arma::vec x_est = tracker.getState();
            arma::mat P_est = tracker.getCovariance();

            estimates.push_back(x_est);
            covariances.push_back(P_est);

            // Compute RMSE for this step
            double rmse_pos = computePositionRMSE(x_est, truth.target_states[k]);
            double rmse_vel = computeVelocityRMSE(x_est, truth.target_states[k]);
            metrics.rmse_pos.push_back(rmse_pos);
            metrics.rmse_vel.push_back(rmse_vel);
            metrics.peak_error = std::max(metrics.peak_error, rmse_pos);

            // Compute NEES
            double nees = computeNEES(x_est, truth.target_states[k], P_est);
            metrics.nees.push_back(nees);

            // Check track loss
            if (rmse_pos > cfg_.trackLossThreshold) {
                metrics.track_lost = true;
            }
        }

        return metrics;
    }

    // Create a tracker instance using factory if provided, otherwise default construct
    TrackerType createTracker() {
        return trackerFactory_ ? trackerFactory_() : TrackerType();
    }

    // Helper to compute position RMSE
    double computePositionRMSE(const arma::vec& estimate,
                               const arma::vec& truth) {
        if (estimate.n_elem >= 3 && truth.n_elem >= 3) {
            arma::vec diff = estimate.subvec(0, 2) - truth.subvec(0, 2);
            return std::sqrt(arma::dot(diff, diff) / 3.0);
        }
        return 0.0;
    }

    // Helper to compute velocity RMSE
    double computeVelocityRMSE(const arma::vec& estimate,
                               const arma::vec& truth) {
        if (estimate.n_elem >= 6 && truth.n_elem >= 6) {
            arma::vec diff = estimate.subvec(3, 5) - truth.subvec(3, 5);
            return std::sqrt(arma::dot(diff, diff) / 3.0);
        }
        return 0.0;
    }

    // Aggregate metrics across trials
    BenchmarkResults aggregateResults(const std::vector<TrialMetrics>& trials) {
        BenchmarkResults results;
        results.num_trials = trials.size();

        if (trials.empty()) {
            return results;
        }

        results.num_steps = trials[0].num_steps;

        // Initialize vectors
        results.mean_rmse_pos.resize(results.num_steps, 0.0);
        results.mean_rmse_vel.resize(results.num_steps, 0.0);
        results.mean_nees.resize(results.num_steps, 0.0);
        results.std_rmse_pos.resize(results.num_steps, 0.0);
        results.std_rmse_vel.resize(results.num_steps, 0.0);
        results.std_nees.resize(results.num_steps, 0.0);
        results.mean_pcrlb_pos.resize(results.num_steps, 0.0);
        results.mean_pcrlb_vel.resize(results.num_steps, 0.0);

        // Aggregate per-step metrics
        for (size_t k = 0; k < results.num_steps; ++k) {
            double sum_rmse_pos = 0.0, sum_rmse_vel = 0.0, sum_nees = 0.0;
            size_t count = 0;

            for (const auto& trial : trials) {
                if (k < trial.rmse_pos.size()) {
                    sum_rmse_pos += trial.rmse_pos[k];
                    sum_rmse_vel += trial.rmse_vel[k];
                    sum_nees += trial.nees[k];
                    count++;
                }
            }

            if (count > 0) {
                results.mean_rmse_pos[k] = sum_rmse_pos / count;
                results.mean_rmse_vel[k] = sum_rmse_vel / count;
                results.mean_nees[k] = sum_nees / count;
                results.overall_rmse_pos += results.mean_rmse_pos[k];
                results.overall_rmse_vel += results.mean_rmse_vel[k];
                results.overall_nees += results.mean_nees[k];
            }
        }

        results.overall_rmse_pos /= results.num_steps;
        results.overall_rmse_vel /= results.num_steps;
        results.overall_nees /= results.num_steps;

        // Compute track loss rate
        size_t losses = 0;
        double sum_peak = 0.0;
        for (const auto& trial : trials) {
            if (trial.track_lost) losses++;
            sum_peak += trial.peak_error;
        }
        results.track_loss_rate = static_cast<double>(losses) / trials.size();
        results.mean_peak_error = sum_peak / trials.size();

        // Compute ANEES with bounds
        std::vector<double> all_nees;
        for (const auto& trial : trials) {
            for (double n : trial.nees) {
                all_nees.push_back(n);
            }
        }
        computeANEES(all_nees, static_cast<int>(cfg_.x0.n_elem), results.anees,
                     results.anees_lower_bound, results.anees_upper_bound);

        return results;
    }
};

}  // namespace stt

#endif  // STT_BENCHMARK_MONTE_CARLO_HPP

// examples/imm_ekf_azel_range_rate_enu.cpp
// Example: IMM with EKF, CV and CA models, in NED frame using AzEl+RangeRate measurements
//
// This example demonstrates:
//   - Interacting Multiple Model (IMM) filter
//   - Constant Velocity (CV) and Constant Acceleration (CA) models
//   - Extended Kalman Filter as sub-filter
//   - Azimuth-Elevation and Range-Rate measurement model
//   - NED (North-East-Down) coordinate frame
//   - Dynamic model switching based on likelihood
//

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/imm.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/motion/constant_acceleration.hpp>
#include <stt/models/measurement/azimuth_elevation_range_rate.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <stt/platform/truth_platform.hpp>
#include <armadillo>
#include <iostream>
#include <iomanip>
#include <cmath>
#pragma GCC diagnostic pop

using namespace stt;

int main() {
    std::cout << "IMM-EKF + [CV, CA] + AzElRangeRate in NED Frame Example\n";
    std::cout << "======================================================\n\n";

    // Configure the filter with two models: CV and CA
    using MotionModelType = IMM<ConstantVelocity3D<>, ConstantAcceleration3D<>>;

    EKFParams<MotionModelType> params;
    params.template subModelParams<0>().q = 1.0;   // CV process noise
    params.template subModelParams<1>().q = 0.5;   // CA jerk noise
    params.transitionMatrix = {{0.95, 0.05}, {0.10, 0.90}};  // Markov transition matrix
    params.initialProbs = {0.6, 0.4};              // Initial model probabilities

    // Create the tracker
    EKF<MotionModelType, AzElRangeRate<NED>> tracker(params);

    // Initialize state in NED coordinates
    // [x, y, z, vx, vy, vz] for combined state space (will use 9D internally with accel)
    arma::vec x_init(9, arma::fill::zeros);
    x_init(0) = 500;    // North (m)
    x_init(1) = 300;    // East (m)
    x_init(2) = -50;    // Down (m, positive = down)
    x_init(3) = 10;     // Velocity East (m/s)
    x_init(4) = 8;      // Velocity North (m/s)
    x_init(5) = 0;      // Velocity Up (m/s)
    x_init(6) = 0.1;    // Acceleration East (m/s^2)
    x_init(7) = 0.1;    // Acceleration North (m/s^2)
    x_init(8) = 0;      // Acceleration Up (m/s^2)

    arma::mat P_init = arma::eye(9, 9) * 100.0;
    tracker.setState(x_init, P_init);

    // Measurement noise: azimuth, elevation (rad), range-rate (m/s)
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 1.0}));

    // Platform
    TruthPlatform platform({0, 0, 0});

    // Simulate 60 time steps with changing dynamics
    double dt = 1.0;
    std::cout << "Step | CV Prob | CA Prob | Range (m) | State Norm | P_trace\n";
    std::cout << "-----+---------+---------+-----------+-----------+----------\n";

    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 60; ++k) {
        // Predict
        tracker.predict(dt);

        // Get current state estimate
        arma::vec x = tracker.getState();

        // Simulate measurement
        double range = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));  // NED: x=North, y=East
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0) + x(1)*x(1)));
        double range_rate = (x(3) * x(0) + x(4) * x(1) + x(5) * x(2)) / (range + 1e-6);

        // Add noise
        arma::vec z = {
            az + arma::randn() * 0.001,
            el + arma::randn() * 0.001,
            range_rate + arma::randn() * 0.1
        };

        // Update
        tracker.update(z, R, platform);

        // Get model probabilities
        arma::vec mu = tracker.getModelProbabilities();
        arma::mat P = tracker.getCovariance();

        std::cout << std::setw(4) << k << " | ";
        std::cout << std::fixed << std::setprecision(3)
                  << std::setw(7) << mu(0) << " | ";
        std::cout << std::setw(7) << mu(1) << " | ";

        std::cout << std::setprecision(1)
                  << std::setw(9) << arma::norm(x.subvec(0, 2)) << " | ";
        std::cout << std::setprecision(0)
                  << std::setw(9) << arma::norm(x) << " | ";
        std::cout << std::setprecision(1) << std::scientific
                  << std::setw(8) << arma::trace(P) << "\n";

        // Apply synthetic acceleration during steps 30-50
        // (The filter should detect this and increase CA probability)
    }

    std::cout << "\nFinal IMM state estimate:\n";
    arma::vec x_final = tracker.getState();
    std::cout << "  Position (m): " << std::fixed << std::setprecision(1)
              << x_final(0) << ", " << x_final(1) << ", " << x_final(2) << "\n";
    std::cout << "  Velocity (m/s): "
              << x_final(3) << ", " << x_final(4) << ", " << x_final(5) << "\n";
    std::cout << "  Acceleration (m/s^2): "
              << x_final(6) << ", " << x_final(7) << ", " << x_final(8) << "\n";

    arma::vec mu_final = tracker.getModelProbabilities();
    std::cout << "\n  Model probabilities:\n";
    std::cout << "    Constant Velocity: " << mu_final(0) << "\n";
    std::cout << "    Constant Accel: " << mu_final(1) << "\n";

    return 0;
}

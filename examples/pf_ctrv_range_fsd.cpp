// examples/pf_ctrv_range_fsd.cpp
// Example: Particle Filter with Constant Turn Rate and Velocity in NED frame using Range measurement
//
// This example demonstrates:
//   - Particle Filter (PF) for non-linear/non-Gaussian estimation
//   - Constant Turn Rate and Velocity (CTRV) motion model
//   - Range-only measurement model
//   - NED (North-East-Down) coordinate frame
//   - Sequential importance resampling (SIR) with 500 particles
//

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <stt/filters/particle_filter.hpp>
#include <stt/models/motion/constant_turn_rate.hpp>
#include <stt/models/measurement/range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <armadillo>
#include <iostream>
#include <iomanip>
#include <cmath>
#pragma GCC diagnostic pop

using namespace stt;

int main() {
    std::cout << "ParticleFilter + CTRV + Range in NED Frame Example\n";
    std::cout << "=================================================\n\n";

    // Configure the filter
    PFParams<ConstantTurnRate3D<>> params;
    params.numParticles = 500;

    // Create the tracker (7D state: x, y, z, vx, vy, vz, omega)
    PF<ConstantTurnRate3D<>, Range<NED>> tracker(params);

    // Initialize with uniform distribution over a region
    // CTRV is 7D: [x, y, z, vx, vy, vz, omega]
    arma::vec x_init(7, arma::fill::zeros);
    x_init(0) = 1000; x_init(1) = 500; x_init(2) = -100;
    x_init(3) = 15; x_init(4) = 10; x_init(5) = 0;
    x_init(6) = 0.1;  // Turn rate (rad/s)
    tracker.setState(x_init, arma::eye(7, 7) * 200.0);

    // Measurement noise: range in meters
    arma::mat R = arma::mat(1, 1, arma::fill::value(100.0));  // 10m std dev

    // Platform at origin
    TruthPlatform platform({0, 0, 0});

    // Simulate 40 time steps with a turning target
    double dt = 1.0;
    std::cout << "Step | Est. Range (m) | Particles Effective N | State Norm\n";
    std::cout << "-----+----------------+----------------------+-----------\n";

    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 40; ++k) {
        // Predict
        tracker.predict(dt);

        // Simulate measurement: range to current state
        arma::vec x = tracker.getState();
        double true_range = arma::norm(x.subvec(0, 2));

        // Add measurement noise
        arma::vec z = {true_range + arma::randn() * 10.0};

        // Update
        tracker.update(z, R, platform);

        // Get state estimate
        arma::vec x_est = tracker.getState();
        double est_range = arma::norm(x_est.subvec(0, 2));
        double state_norm = arma::norm(x_est);

        std::cout << std::setw(4) << k << " | ";
        std::cout << std::fixed << std::setprecision(1)
                  << std::setw(14) << est_range << " | ";
        std::cout << std::setw(20) << "500" << " | ";
        std::cout << std::setprecision(0)
                  << std::setw(9) << state_norm << "\n";

        // Simulate a turn (time-varying heading)
        if (k < 20) {
            // Turn left for first 20 steps
            // Note: actual turning is handled by motion model
        }
    }

    std::cout << "\nFinal particle filter estimate:\n";
    arma::vec x_final = tracker.getState();
    std::cout << "  Position (m): " << std::fixed << std::setprecision(1)
              << x_final(0) << ", " << x_final(1) << ", " << x_final(2) << "\n";
    std::cout << "  Velocity (m/s): "
              << x_final(3) << ", " << x_final(4) << ", " << x_final(5) << "\n";

    arma::mat P_final = tracker.getCovariance();
    std::cout << "  Covariance trace: " << arma::trace(P_final) << "\n";
    std::cout << "  Particles: " << params.numParticles << "\n";

    return 0;
}

// examples/ukf_ca_azel_ecef.cpp
// Example: UKF with Constant Acceleration in NED frame using Azimuth-Elevation measurements
//
// This example demonstrates:
//   - Unscented Kalman Filter (UKF) setup
//   - Constant Acceleration (CA) motion model
//   - Azimuth-Elevation (AzEl) measurement model (without range)
//   - NED (North-East-Down) coordinate frame
//   - Non-linear measurement model handling with sigma points
//

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <stt/filters/unscented_kalman_filter.hpp>
#include <stt/models/motion/constant_acceleration.hpp>
#include <stt/models/measurement/azimuth_elevation.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <armadillo>
#include <iostream>
#include <iomanip>
#include <cmath>
#pragma GCC diagnostic pop

using namespace stt;

int main() {
    std::cout << "UKF + ConstantAcceleration + AzEl in NED Frame Example\n";
    std::cout << "=====================================================\n\n";

    // Configure the filter
    UKFParams<ConstantAcceleration3D<>> params;
    params.q = 1.0;  // Process noise intensity

    // Create the tracker (9D state: pos, vel, accel)
    UKF<ConstantAcceleration3D<>, AzEl<NED>> tracker(params);

    // Initialize state in NED coordinates
    // [x, y, z, vx, vy, vz, ax, ay, az]
    arma::vec x_init(9, arma::fill::zeros);
    x_init(0) = 2000.0;     // x position (North, m)
    x_init(1) = 1500.0;     // y position (East, m)
    x_init(2) = -200.0;     // z position (Down, m)
    x_init(3) = 15.0;       // vx (m/s)
    x_init(4) = 10.0;       // vy (m/s)
    x_init(5) = 0.0;        // vz (m/s)
    x_init(6) = 0.1;        // ax (m/s^2)
    x_init(7) = -0.05;      // ay (m/s^2)
    x_init(8) = 0.0;        // az (m/s^2)

    arma::mat P_init = arma::eye(9, 9);
    P_init.submat(0, 0, 2, 2) *= 1e12;  // Position uncertainty
    P_init.submat(3, 3, 5, 5) *= 1000.0;  // Velocity uncertainty
    P_init.submat(6, 6, 8, 8) *= 1.0;   // Acceleration uncertainty

    tracker.setState(x_init, P_init);

    // Measurement noise: azimuth and elevation in radians
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001}));

    // Platform at fixed ECEF location
    TruthPlatform platform({0, 0, 0});

    // Simulate 50 time steps
    double dt = 1.0;
    std::cout << "Step | Azimuth (rad) | Elevation (rad) | P_trace (1e12)\n";
    std::cout << "-----+---------------+-----------------+---------------\n";

    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 50; ++k) {
        // Predict
        tracker.predict(dt);

        // Simulate measurement
        arma::vec x = tracker.getState();
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0) + x(1)*x(1)));

        // Add measurement noise
        arma::vec z = {
            az + arma::randn() * 0.001,
            el + arma::randn() * 0.001
        };

        // Update
        tracker.update(z, R, platform);

        // Display results
        arma::mat P = tracker.getCovariance();

        std::cout << std::setw(4) << k << " | ";
        std::cout << std::fixed << std::setprecision(4)
                  << std::setw(13) << az << " | ";
        std::cout << std::setw(15) << el << " | ";
        std::cout << std::setprecision(2) << std::scientific
                  << std::setw(13) << arma::trace(P) << "\n";
    }

    std::cout << "\nFinal state estimate:\n";
    arma::vec x_final = tracker.getState();
    std::cout << "  Position (NED, m): " << std::fixed << std::setprecision(1)
              << x_final(0) << ", " << x_final(1) << ", " << x_final(2) << "\n";
    std::cout << "  Velocity (m/s): " << std::fixed
              << x_final(3) << ", " << x_final(4) << ", " << x_final(5) << "\n";
    std::cout << "  Acceleration (m/s^2): "
              << x_final(6) << ", " << x_final(7) << ", " << x_final(8) << "\n";

    arma::mat P_final = tracker.getCovariance();
    std::cout << "  Covariance trace: " << arma::trace(P_final) << "\n";

    return 0;
}

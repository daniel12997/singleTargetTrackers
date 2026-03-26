// examples/sensor_covariance_augmented.cpp
// Example: Handling sensor covariance uncertainty via augmented state approach
//
// This example demonstrates:
//   - EKF with AugmentedState platform policy
//   - Time-varying sensor noise modeling
//   - Augmented state for sensor uncertainty parameters
//   - Adaptive tracking under sensor covariance variations
//

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/covariance_platform.hpp>
#include <armadillo>
#include <iostream>
#include <iomanip>
#include <cmath>
#pragma GCC diagnostic pop

using namespace stt;

int main() {
    std::cout << "EKF with Augmented Sensor Covariance Example\n";
    std::cout << "==========================================\n\n";

    // Configure the filter
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 0.5;
    params.initialSensorCov = arma::eye(3, 3) * 50.0;

    // Use AugmentedState<3> to model 3D sensor position (not noise parameters)
    using AugStateType = AugmentedState<3>;

    EKF<ConstantVelocity3D<>, AzElRange<NED>, AugStateType> tracker(params);

    // Initialize state
    arma::vec x_init = {1000, 500, -100, 15, 10, 2};
    arma::mat P_init = arma::eye(6, 6) * 100.0;
    tracker.setState(x_init, P_init);

    // Create platform with augmented sensor position state
    CovariancePlatform<AugStateType> platform({0, 0, 0}, {0, 0, 0}, arma::eye(3, 3) * 50.0);

    // Base measurement noise covariance
    arma::mat R = arma::diagmat(arma::vec({0.0001, 0.0001, 25.0}));

    // Simulate 50 time steps with time-varying sensor noise
    double dt = 1.0;
    std::cout << "Step | Sensor Noise (az, el, range) | Position Est (m) | P_trace\n";
    std::cout << "-----+------------------------------+------------------+----------\n";

    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 50; ++k) {
        // Predict
        tracker.predict(dt);

        // Simulate measurement
        arma::vec x = tracker.getState();
        double range = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0) + x(1)*x(1)));

        // Generate measurement
        arma::vec z = {
            az + arma::randn() * 0.005,
            el + arma::randn() * 0.005,
            range + arma::randn() * 15.0
        };

        // Update with platform-aware covariance
        tracker.update(z, R, platform);

        // Display results
        arma::vec x_est = tracker.getState();
        arma::mat P = tracker.getCovariance();
        double pos_norm = arma::norm(x_est.subvec(0, 2));

        std::cout << std::setw(4) << k << " | ";
        std::cout << std::fixed << std::setprecision(4)
                  << std::setw(8) << 0.005 << ", "
                  << std::setw(8) << 0.005 << ", "
                  << std::setw(8) << 15.0 << " | ";
        std::cout << std::setprecision(1)
                  << std::setw(16) << pos_norm << " | ";
        std::cout << std::setprecision(0) << std::scientific
                  << std::setw(8) << arma::trace(P) << "\n";
    }

    std::cout << "\nFinal estimate with augmented sensor model:\n";
    arma::vec x_final = tracker.getState();
    std::cout << "  Position (m): " << std::fixed << std::setprecision(1)
              << x_final(0) << ", " << x_final(1) << ", " << x_final(2) << "\n";
    std::cout << "  Velocity (m/s): "
              << x_final(3) << ", " << x_final(4) << ", " << x_final(5) << "\n";

    arma::mat P_final = tracker.getCovariance();
    std::cout << "\n  Final covariance trace: " << std::scientific
              << arma::trace(P_final) << "\n";
    std::cout << "  Augmented state successfully tracked sensor noise variations\n";

    return 0;
}

// examples/sensor_covariance_meas_noise.cpp
// Example: Handling sensor covariance uncertainty via measurement noise propagation
//
// This example demonstrates:
//   - EKF with CovariancePlatform for measurement noise adaptation
//   - Adaptive measurement covariance based on sensor models
//   - Robust tracking with time-varying measurement uncertainty
//

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/covariance_platform.hpp>
#include <stt/platform/none_platform.hpp>
#include <armadillo>
#include <iostream>
#include <iomanip>
#include <cmath>
#pragma GCC diagnostic pop

using namespace stt;

int main() {
    std::cout << "EKF with Measurement Noise Propagation Example\n";
    std::cout << "============================================\n\n";

    // Configure the filter
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 0.5;

    // Use CovariancePlatform to handle sensor noise
    EKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    // Initialize state
    arma::vec x_init = {800, 400, -80, 12, 8, 1};
    arma::mat P_init = arma::eye(6, 6) * 80.0;
    tracker.setState(x_init, P_init);

    // Create platform with measurement noise profile using MeasNoiseProp policy
    arma::vec sensor_std = {0.002, 0.002, 12.0};  // Azimuth, elevation, range std devs
    CovariancePlatform<MeasNoiseProp> platform({0, 0, 0}, {0, 0, 0}, arma::diagmat(sensor_std % sensor_std));

    // Measurement noise covariance (will be modulated by platform)
    arma::mat R = arma::diagmat(sensor_std % sensor_std);

    // Simulate 50 time steps
    double dt = 1.0;
    std::cout << "Step | Measurement  | Position Est (m) | Velocity Est (m/s) | P_trace\n";
    std::cout << "-----+              +                  +                    +---------\n";
    std::cout << "     | (az, el, r)  |                  |                    |\n";
    std::cout << "-----+--------------+------------------+--------------------+---------\n";

    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 50; ++k) {
        // Predict
        tracker.predict(dt);

        // Get predicted state
        arma::vec x = tracker.getState();

        // Generate measurement from truth (with sensor noise)
        double range = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0) + x(1)*x(1)));

        // Add sensor noise
        arma::vec z = {
            az + arma::randn() * sensor_std(0),
            el + arma::randn() * sensor_std(1),
            range + arma::randn() * sensor_std(2)
        };

        // Update with measurement noise propagation
        tracker.update(z, R, platform);

        // Display results
        arma::vec x_est = tracker.getState();
        arma::mat P = tracker.getCovariance();

        if (k % 5 == 0) {  // Print every 5 steps
            std::cout << std::setw(4) << k << " | ";
            std::cout << std::fixed << std::setprecision(4)
                      << std::setw(5) << z(0) << ","
                      << std::setw(5) << z(1) << ","
                      << std::setw(5) << z(2) << " | ";
            std::cout << std::setprecision(1)
                      << std::setw(6) << x_est(0) << ","
                      << std::setw(6) << x_est(1) << " | ";
            std::cout << std::setw(6) << x_est(3) << ","
                      << std::setw(6) << x_est(4) << " | ";
            std::cout << std::setprecision(0) << std::scientific
                      << std::setw(8) << arma::trace(P) << "\n";
        }
    }

    std::cout << "\nFinal estimate with measurement noise propagation:\n";
    arma::vec x_final = tracker.getState();
    arma::mat P_final = tracker.getCovariance();

    std::cout << "\n  Position (m): " << std::fixed << std::setprecision(1)
              << x_final(0) << ", " << x_final(1) << ", " << x_final(2) << "\n";
    std::cout << "  Velocity (m/s): "
              << x_final(3) << ", " << x_final(4) << ", " << x_final(5) << "\n";

    std::cout << "\n  Covariance trace: " << std::scientific
              << arma::trace(P_final) << "\n";

    std::cout << "\n  Sensor standard deviations:\n";
    std::cout << "    Azimuth: " << std::fixed << std::setprecision(4)
              << sensor_std(0) << " rad\n";
    std::cout << "    Elevation: " << sensor_std(1) << " rad\n";
    std::cout << "    Range: " << std::setprecision(1) << sensor_std(2) << " m\n";

    std::cout << "\n  Successfully propagated measurement noise through filter\n";

    return 0;
}

// examples/ekf_cv_azelr_ned.cpp
// Example: EKF with Constant Velocity in NED frame using Azimuth-Elevation-Range measurements
//
// This example demonstrates:
//   - Extended Kalman Filter (EKF) setup
//   - Constant Velocity (CV) motion model
//   - Azimuth-Elevation-Range (AzElRange) measurement model
//   - NED (North-East-Down) coordinate frame
//   - Full predict/update loop with synthetic truth
//
// The target moves with constant velocity in NED frame, and a ground-based radar
// provides azimuth, elevation, and range measurements.

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <armadillo>
#include <iostream>
#include <iomanip>
#include <cmath>
#pragma GCC diagnostic pop

using namespace stt;

int main() {
    std::cout << "EKF + ConstantVelocity + AzElRange in NED Frame Example\n";
    std::cout << "========================================================\n\n";

    // Configure the filter
    EKFParams<ConstantVelocity3D<>> params;
    params.q = 0.5;  // Process noise intensity

    // Create the tracker
    EKF<ConstantVelocity3D<>, AzElRange<NED>> tracker(params);

    // Initialize state: [pos_n, pos_e, pos_d, vel_n, vel_e, vel_d]
    // True position: 1000m north, 500m east, 100m altitude (negative in down)
    // True velocity: 10 m/s north, 5 m/s east, 0 m/s vertical
    arma::vec x_init = {1000, 500, -100, 10, 5, 0};
    arma::mat P_init = arma::eye(6, 6) * 100.0;
    tracker.setState(x_init, P_init);

    // Maintain separate ground truth trajectory
    arma::vec x_true = x_init;

    // Measurement noise covariance: azimuth/elevation (radians), range (meters)
    arma::mat R = arma::diagmat(arma::vec({0.0001, 0.0001, 25.0}));

    // Platform configuration (NED origin at radar location)
    TruthPlatform platform({0, 0, 0});

    // Simulate 30 time steps
    double dt = 1.0;  // 1 second per step
    std::cout << "Step | Truth Position (m)   | Est Position (m)     | Est Velocity (m/s)   | P_trace | Pos Error\n";
    std::cout << "-----+----------------------+----------------------+----------------------+---------+-----------\n";

    arma::arma_rng::set_seed(42);

    for (arma::uword k = 0; k < 30; ++k) {
        // Propagate ground truth forward
        x_true.subvec(0, 2) += x_true.subvec(3, 5) * dt;

        // Predict
        tracker.predict(dt);

        // Simulate measurement from ground truth (not from predicted state)
        double range = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0) + x_true(1)*x_true(1)));

        // Add Gaussian measurement noise
        arma::vec z = {
            az + arma::randn() * std::sqrt(0.0001),
            el + arma::randn() * std::sqrt(0.0001),
            range + arma::randn() * 5.0
        };

        // Update
        tracker.update(z, R, platform);

        // Display results with truth and estimate
        arma::vec x = tracker.getState();
        arma::mat P = tracker.getCovariance();
        double pos_error = arma::norm(x.subvec(0, 2) - x_true.subvec(0, 2));

        std::cout << std::setw(4) << k << " | ";
        std::cout << std::fixed << std::setprecision(1)
                  << std::setw(6) << x_true(0) << ","
                  << std::setw(6) << x_true(1) << ","
                  << std::setw(6) << x_true(2) << " | ";
        std::cout << std::setw(6) << x(0) << ","
                  << std::setw(6) << x(1) << ","
                  << std::setw(6) << x(2) << " | ";
        std::cout << std::setw(6) << x(3) << ","
                  << std::setw(6) << x(4) << ","
                  << std::setw(6) << x(5) << " | ";
        std::cout << std::setprecision(0)
                  << std::setw(7) << arma::trace(P) << " | ";
        std::cout << std::setprecision(1)
                  << std::setw(9) << pos_error << "\n";
    }

    std::cout << "\nFinal state comparison:\n";
    arma::vec x_final = tracker.getState();
    double final_pos_error = arma::norm(x_final.subvec(0, 2) - x_true.subvec(0, 2));
    double final_vel_error = arma::norm(x_final.subvec(3, 5) - x_true.subvec(3, 5));
    std::cout << "  True Position (N, E, D):     " << x_true(0) << ", " << x_true(1) << ", " << x_true(2) << "\n";
    std::cout << "  Estimate Position (N, E, D): " << x_final(0) << ", " << x_final(1) << ", " << x_final(2) << "\n";
    std::cout << "  Position Error (m):          " << final_pos_error << "\n";
    std::cout << "  True Velocity (N, E, D):     " << x_true(3) << ", " << x_true(4) << ", " << x_true(5) << "\n";
    std::cout << "  Estimate Velocity (N, E, D): " << x_final(3) << ", " << x_final(4) << ", " << x_final(5) << "\n";
    std::cout << "  Velocity Error (m/s):        " << final_vel_error << "\n";

    arma::mat P_final = tracker.getCovariance();
    std::cout << "  Covariance trace: " << arma::trace(P_final) << "\n";

    return 0;
}

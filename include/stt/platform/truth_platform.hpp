#ifndef STT_PLATFORM_TRUTH_PLATFORM_HPP
#define STT_PLATFORM_TRUTH_PLATFORM_HPP

// TruthPlatform — sensor position known exactly (spec:L203-204).
// Carries position and velocity. Velocity defaults to zero (stationary sensor).

// Suppress Armadillo's internal conversion warnings
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

struct TruthPlatform {
    arma::vec3 position;
    arma::vec3 velocity;

    // Platform heading/pitch/roll for FSD/Sensor frame measurement models
    double heading = 0.0;
    double pitch = 0.0;
    double roll = 0.0;

    // Sensor mounting angles for Sensor frame
    double azBias = 0.0;
    double elBias = 0.0;
    double rollBias = 0.0;

    TruthPlatform()
        : position(arma::zeros<arma::vec>(3))
        , velocity(arma::zeros<arma::vec>(3)) {}

    explicit TruthPlatform(const arma::vec3& pos)
        : position(pos)
        , velocity(arma::zeros<arma::vec>(3)) {}

    TruthPlatform(const arma::vec3& pos, const arma::vec3& vel)
        : position(pos)
        , velocity(vel) {}
};

}  // namespace stt

#endif  // STT_PLATFORM_TRUTH_PLATFORM_HPP

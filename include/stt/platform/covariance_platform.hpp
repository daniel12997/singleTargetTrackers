#ifndef STT_PLATFORM_COVARIANCE_PLATFORM_HPP
#define STT_PLATFORM_COVARIANCE_PLATFORM_HPP

// CovariancePlatform<Policy> — sensor position with uncertainty (spec:L207-211).
//
// Policy determines how uncertainty is handled:
//   MeasNoiseProp — propagated into R_effective (spec:L59)
//   AugmentedState<N> — enlarges state vector (spec:L45-53)
//
// Accepts 3x3 (position-only) or 6x6 (position+velocity) covariance (spec:L768).

// Suppress Armadillo's internal conversion warnings
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop
#include <stdexcept>

namespace stt {

// MeasNoiseProp tag — sensor uncertainty propagated into measurement noise (spec:L59)
struct MeasNoiseProp {};

template <typename Policy = MeasNoiseProp>
struct CovariancePlatform {
    arma::vec3 position;
    arma::vec3 velocity;
    arma::mat covariance;  // 3x3 or 6x6

    // Platform attitude for FSD/Sensor frames
    double heading = 0.0;
    double pitch = 0.0;
    double roll = 0.0;

    // Sensor mounting angles
    double azBias = 0.0;
    double elBias = 0.0;
    double rollBias = 0.0;

    // Single constructor accepting 3x3 or 6x6 covariance (spec:L768)
    // arma::mat33 and arma::mat overloads collapsed to avoid C++11 ambiguity
    CovariancePlatform(const arma::vec3& pos, const arma::vec3& vel, const arma::mat& cov)
        : position(pos)
        , velocity(vel)
        , covariance(cov) {
        if (cov.n_rows != 3 && cov.n_rows != 6) {
            throw std::invalid_argument(
                "CovariancePlatform covariance must be 3x3 or 6x6");
        }
        if (cov.n_rows != cov.n_cols) {
            throw std::invalid_argument(
                "CovariancePlatform covariance must be square");
        }
    }
};

}  // namespace stt

#endif  // STT_PLATFORM_COVARIANCE_PLATFORM_HPP

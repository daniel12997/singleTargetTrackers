#ifndef STT_FILTERS_PDAF_HPP
#define STT_FILTERS_PDAF_HPP

// Probabilistic Data Association Filter (spec:L392-429).
//
// A filter wrapper for single-target tracking in clutter. Provides:
// - `update(z, R, platform)` — standard single-measurement update
// - `updatePDA(candidates, R, platform)` — multi-hypothesis PDA update
//
// Association probabilities computed from Gaussian likelihoods and
// missed-detection hypothesis (spec:L422-429). Combined covariance update
// includes spread-of-means term (spec:L410-416).
//
// References:
//   Bar-Shalom, Li & Kirubarajan (2001) "Estimation with Applications" (spec:L1054)

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <armadillo>
#pragma GCC diagnostic pop

#include <stt/utils/angle_wrap.hpp>
#include <stt/platform/truth_platform.hpp>
#include <stt/smoothers/track_history.hpp>
#include <vector>
#include <cmath>
#include <stdexcept>

namespace stt {

// Helper: Regularized lower incomplete gamma function P(a, x) = gamma(a,x)/Gamma(a).
// Uses the series expansion: P(a,x) = exp(-x)*x^a * sum_{n=0}^inf x^n / Gamma(a+n+1)
// Converges well for x < a+1. For larger x, a continued fraction expansion would
// be preferred, but the series with sufficient terms is adequate for gate thresholds.
inline double regularized_gamma_lower(double a, double x) {
    if (x <= 0.0) return 0.0;
    // Series expansion: P(a,x) = e^{-x} * sum_{n=0}^inf x^{a+n} / Gamma(a+n+1)
    //                          = e^{-x} * x^a / Gamma(a) * sum_{n=0}^inf x^n / (a*(a+1)*...*(a+n))
    const int kMaxIter = 200;
    const double kTol = 1e-12;
    double term = 1.0 / a;  // n=0 term: 1/a
    double sum = term;
    double ap = a;
    for (int n = 1; n < kMaxIter; ++n) {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if (term < kTol * sum) break;
    }
    return std::exp(-x + a * std::log(x) - std::lgamma(a)) * sum;
}

// Helper: Compute chi-squared CDF P(X <= x) where X ~ chi-squared(k).
// Uses the regularized lower incomplete gamma function: P(X<=x, k) = P(k/2, x/2).
// This is accurate for small k (e.g., k=2,3) unlike the normal approximation.
inline double chi2_cdf(double x, int k) {
    if (x <= 0.0) return 0.0;
    if (x > 1000.0) return 1.0;
    return regularized_gamma_lower(static_cast<double>(k) * 0.5, x * 0.5);
}

// Specialization for EKF (most common case)
template <typename MotionModel, typename MeasurementModel, typename PlatformPolicy>
class EKF;

template <typename BaseFilter>
class PDAF;

// Specialization for EKF
template <typename MotionModel, typename MeasurementModel, typename PlatformPolicy>
class PDAF<EKF<MotionModel, MeasurementModel, PlatformPolicy>> {
public:
    using BaseFilter = EKF<MotionModel, MeasurementModel, PlatformPolicy>;
    static constexpr int kStateDim = BaseFilter::kStateDim;
    static constexpr int kMeasDim = BaseFilter::kMeasDim;

    // Constructor: takes base filter params struct with PDAF fields
    template <typename ParamsType>
    explicit PDAF(const ParamsType& params)
        : baseFilter_(params),
          detectionProbability_(params.detectionProbability),
          clutterDensity_(params.clutterDensity),
          pdaGateThreshold_(params.pdaGateThreshold),
          gateVolume_(0.0) {

        // Validate parameters
        if (detectionProbability_ < 0.0 || detectionProbability_ > 1.0) {
            throw std::invalid_argument("detectionProbability must be in [0, 1]");
        }
        if (clutterDensity_ < 0.0) {
            throw std::invalid_argument("clutterDensity must be non-negative");
        }
        if (pdaGateThreshold_ < 0.0) {
            throw std::invalid_argument("pdaGateThreshold must be non-negative");
        }
    }

    // Set state and covariance
    void setState(const arma::vec& x, const arma::mat& P) {
        baseFilter_.setState(x, P);
    }

    // Get state
    arma::vec getState() const {
        return baseFilter_.getState();
    }

    // Get covariance
    arma::mat getCovariance() const {
        return baseFilter_.getCovariance();
    }

    // Get innovation from last update
    const arma::vec& getInnovation() const {
        return baseFilter_.getInnovation();
    }

    // Get innovation covariance
    const arma::mat& getInnovationCovariance() const {
        return baseFilter_.getInnovationCovariance();
    }

    // Predict with default platform
    void predict(double dt) {
        baseFilter_.predict(dt);
    }

    // Predict with specified platform
    template <typename Platform>
    void predict(double dt, const Platform& platform) {
        baseFilter_.predict(dt, platform);
    }

    // Standard update: single measurement treated as certain association (spec:L400)
    template <typename Platform>
    void update(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        baseFilter_.update(z, R, platform);
    }

    // Standard update with default platform
    void update(const arma::vec& z, const arma::mat& R) {
        baseFilter_.update(z, R);
    }

    // PDA update: multiple candidates with association probabilities (spec:L399-401)
    // If candidates is empty, this is a missed detection: state unchanged, P unchanged
    template <typename Platform>
    void updatePDA(const std::vector<arma::vec>& candidates, const arma::mat& R,
                   const Platform& platform) {
        // Handle empty candidates (missed detection)
        if (candidates.empty()) {
            return;
        }

        // Get predicted state and covariance
        arma::vec x_pred = baseFilter_.getState();
        arma::mat P_pred = baseFilter_.getCovariance();

        // Compute predicted measurement and innovation covariance
        // Access the measurement and motion models via the base filter
        arma::vec z_hat = baseFilter_.measModel_.template h<MotionModel>(x_pred, platform);
        arma::mat H = baseFilter_.measModel_.template H<MotionModel>(x_pred, platform);
        arma::mat S = H * P_pred * H.t() + R;

        // Compute gate volume and gate probability P_G
        gateVolume_ = compute_gate_volume(S);
        double P_G = chi2_cdf(pdaGateThreshold_, static_cast<int>(kMeasDim));

        // Compute association probabilities for each candidate
        double sum_e = 0.0;
        std::vector<double> e_vals;
        std::vector<arma::vec> innovations;

        for (const auto& z_i : candidates) {
            // Compute innovation with angle wrapping
            arma::vec nu_i = z_i - z_hat;
            auto isAngle = baseFilter_.measModel_.isAngularComponent();
            for (size_t j = 0; j < isAngle.size(); ++j) {
                if (isAngle[j]) {
                    nu_i(static_cast<arma::uword>(j)) =
                        AngleWrap<double>(z_i(static_cast<arma::uword>(j))) -
                        AngleWrap<double>(z_hat(static_cast<arma::uword>(j)));
                }
            }
            innovations.push_back(nu_i);

            // Compute Gaussian likelihood
            double e_i = gaussian_likelihood(nu_i, S);
            e_vals.push_back(e_i);
            sum_e += e_i;
        }

        // Compute missed-detection term b_0 (spec:L425)
        double b_0 = 0.0;
        if (detectionProbability_ > 0.0) {
            b_0 = clutterDensity_ * (1.0 - detectionProbability_ * P_G) / detectionProbability_;
        }

        // Compute normalized association probabilities (spec:L426-427)
        double sum_denom = sum_e + b_0;

        // Guard against division by zero: occurs when detectionProbability==0 and
        // all likelihoods are negligible (e.g., all candidates far from prediction).
        if (sum_denom < 1e-300) {
            // All candidates have negligible likelihood and detection is disabled;
            // treat as missed detection — state and covariance unchanged.
            return;
        }

        std::vector<double> beta_vals;
        for (double e_i : e_vals) {
            beta_vals.push_back(e_i / sum_denom);
        }
        double beta_0 = b_0 / sum_denom;

        // Compute combined innovation (spec:L412)
        arma::vec innovation_combined = arma::zeros(static_cast<arma::uword>(kMeasDim));
        for (arma::uword i = 0; i < candidates.size(); ++i) {
            innovation_combined += beta_vals[i] * innovations[i];
        }

        // Compute Kalman gain
        arma::mat K = arma::solve(S, H * P_pred).t();

        // Update state (spec:L413)
        arma::vec x_updated = x_pred + K * innovation_combined;

        // Compute spread-of-means term (spec:L416)
        arma::mat nu_nu_sum = arma::zeros(static_cast<arma::uword>(kMeasDim),
                                          static_cast<arma::uword>(kMeasDim));
        for (arma::uword i = 0; i < candidates.size(); ++i) {
            nu_nu_sum += beta_vals[i] * innovations[i] * innovations[i].t();
        }
        arma::mat P_spread_arg = nu_nu_sum - innovation_combined * innovation_combined.t();
        arma::mat P_spread = K * P_spread_arg * K.t();

        // Compute Joseph-form covariance update (spec:L416)
        arma::mat I = arma::eye(static_cast<arma::uword>(kStateDim),
                                 static_cast<arma::uword>(kStateDim));
        arma::mat I_KH = I - K * H;
        arma::mat P_kf = I_KH * P_pred * I_KH.t() + K * R * K.t();

        // Combined covariance update (spec:L414)
        arma::mat P_updated = beta_0 * P_pred + (1.0 - beta_0) * P_kf + P_spread;

        // Enforce symmetry
        P_updated = (P_updated + P_updated.t()) / 2.0;

        // Update base filter state and covariance directly without calling setState
        // to preserve track history (setState would clear history_)
        baseFilter_.x_ = x_updated;
        baseFilter_.P_ = P_updated;
        baseFilter_.initialized_ = true;

        // Set innovation for diagnostics (spec:L418)
        baseFilter_.innovation_ = innovation_combined;

        // Set combined innovation covariance including spread-of-means (spec:L418).
        // S_combined = S + sum_i(beta_i * nu_i * nu_i^T) - innovation_combined * innovation_combined^T
        // The second term (P_spread_arg) was already computed above.
        arma::mat S_combined = S + P_spread_arg;
        S_combined = (S_combined + S_combined.t()) / 2.0;  // enforce symmetry
        baseFilter_.S_ = S_combined;
    }

    // PDA update with default platform
    void updatePDA(const std::vector<arma::vec>& candidates, const arma::mat& R) {
        TruthPlatform platform({0.0, 0.0, 0.0});
        updatePDA(candidates, R, platform);
    }

    // Gate measurement: delegates to base filter
    template <typename Platform>
    double gate(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        return baseFilter_.gate(z, R, platform);
    }

    // Gate volume from last PDA update
    double getGateVolume() const {
        return gateVolume_;
    }

    // Proxy: get track history from base filter
    TrackHistory getTrackHistory() const {
        return baseFilter_.getTrackHistory();
    }

    // Proxy: describe configuration including PDAF parameters
    std::string describeConfig() const {
        std::string desc = "PDAF<" + baseFilter_.describeConfig() + ">";
        desc += " pD=" + std::to_string(detectionProbability_);
        desc += " pFA=" + std::to_string(clutterDensity_);
        desc += " gateThreshold=" + std::to_string(pdaGateThreshold_);
        return desc;
    }

private:
    BaseFilter baseFilter_;
    double detectionProbability_;
    double clutterDensity_;
    double pdaGateThreshold_;
    double gateVolume_;

    // Helper: compute gate volume V_gate = c_d * gamma^{d/2} * sqrt(det(S))
    double compute_gate_volume(const arma::mat& S) {
        // c_d = pi^{d/2} / Gamma(d/2 + 1)
        double d = static_cast<double>(kMeasDim);
        double c_d = std::pow(M_PI, d / 2.0) / std::tgamma(d / 2.0 + 1.0);
        double det_S = arma::det(S);
        if (det_S < 0.0) det_S = 0.0;
        double gate_vol = c_d * std::pow(pdaGateThreshold_, d / 2.0) * std::sqrt(det_S);
        return gate_vol;
    }

    // Helper: compute Gaussian likelihood from innovation and covariance
    double gaussian_likelihood(const arma::vec& innov, const arma::mat& S) const {
        arma::vec d = arma::solve(S, innov);
        double d2 = arma::dot(innov, d);
        double det_S = arma::det(S);
        double norm = std::sqrt(std::pow(2.0 * M_PI, static_cast<double>(kMeasDim)) *
                                std::max(det_S, 1e-300));
        return std::exp(-0.5 * d2) / norm;
    }

    // Friend for accessing protected members
    friend class EKF<MotionModel, MeasurementModel, PlatformPolicy>;
};

}  // namespace stt

#endif  // STT_FILTERS_PDAF_HPP

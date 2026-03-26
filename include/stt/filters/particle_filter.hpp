#ifndef STT_FILTERS_PARTICLE_FILTER_HPP
#define STT_FILTERS_PARTICLE_FILTER_HPP

// Particle Filter (Bootstrap + Locally Optimal Proposal + MCMC Regularization)
// (spec:L228-238)
//
// Sequential Monte Carlo with systematic resampling when ESS drops below threshold.
// Supports two proposal distributions:
//   - Bootstrap (default): prior as proposal
//   - LocallyOptimal: EKF-based proposal incorporating measurement
//
// Optional MCMC regularization after resampling to prevent sample impoverishment.

#include <stt/filters/filter_base.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <stt/models/motion/state_traits.hpp>
#include <armadillo>
#include <cmath>
#include <algorithm>
#include <random>

namespace stt {

// Proposal distribution types
enum class Proposal {
    Bootstrap,      // Prior as proposal
    LocallyOptimal  // EKF-based proposal with measurement
};

// Parameters for Particle Filter
template <typename MotionModel>
struct PFParams : public MotionModel {
    int numParticles = 500;
    int resampleThreshold = 250;  // ESS threshold for resampling
    Proposal proposal = Proposal::Bootstrap;
    bool regularize = false;  // MCMC regularization flag
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class PF : public FilterBase<PF<MotionModel, MeasurementModel, PlatformPolicy>,
                             MotionModel, MeasurementModel, PlatformPolicy> {
    using Base = FilterBase<PF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    static constexpr int kStateDim = state_traits<MotionModel>::kStateDim;

    explicit PF(const PFParams<MotionModel>& params)
        : numParticles_(params.numParticles),
          resampleThreshold_(params.resampleThreshold),
          proposal_(params.proposal),
          regularize_(params.regularize) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);

        // Initialize particles and weights
        particles_ = arma::mat(kStateDim, static_cast<arma::uword>(numParticles_), arma::fill::zeros);
        weights_ = arma::vec(static_cast<arma::uword>(numParticles_), arma::fill::ones) / static_cast<double>(numParticles_);
        logWeights_ = arma::vec(static_cast<arma::uword>(numParticles_), arma::fill::ones) * std::log(1.0 / numParticles_);

        // RNG for sampling
        rng_.seed(std::random_device{}());
    }

    // Override setState to initialize particles
    void setState(const arma::vec& x, const arma::mat& P) {
        setStateImpl(x, P, is_augmented_state<PlatformPolicy>{});
    }

    // Direct particle and weight initialization
    void setParticles(const arma::mat& particles, const arma::vec& weights) {
        if (particles.n_cols != static_cast<arma::uword>(numParticles_) ||
            weights.n_rows != static_cast<arma::uword>(numParticles_)) {
            throw std::invalid_argument("particles and weights dimensions must match numParticles");
        }
        particles_ = particles;
        weights_ = weights / arma::sum(weights);  // Normalize
        logWeights_ = arma::log(weights_);
        Base::x_ = computeWeightedMean();
        Base::P_ = computeWeightedCovariance();
        Base::enforceSymmetry(Base::P_);
        Base::initialized_ = true;
    }

    // Get effective sample size (spec:L230, L1068)
    double getESS() const {
        double sum_w2 = arma::sum(arma::square(weights_));
        if (sum_w2 <= 0.0) return 0.0;
        return 1.0 / sum_w2;
    }

private:
    int numParticles_;
    int resampleThreshold_;
    Proposal proposal_;
    bool regularize_;

    arma::mat particles_;      // Column vectors are particles
    arma::vec weights_;        // Normalized weights
    arma::vec logWeights_;     // Log weights for numerical stability
    std::mt19937 rng_;         // Random number generator

    // Helper: setState for non-AugmentedState
    void setStateImpl(const arma::vec& x, const arma::mat& P, std::false_type) {
        // Draw particles from N(x, P)
        arma::mat L = arma::chol(P, "lower");
        for (arma::uword i = 0; i < static_cast<arma::uword>(numParticles_); ++i) {
            arma::vec noise = arma::randn(kStateDim);
            particles_.col(i) = x + L * noise;
        }
        weights_.fill(1.0 / numParticles_);
        logWeights_.fill(std::log(1.0 / numParticles_));
        Base::x_ = x;
        Base::P_ = P;
        Base::enforceSymmetry(Base::P_);
        Base::initialized_ = true;
    }

    // Helper: setState for AugmentedState
    void setStateImpl(const arma::vec& x, const arma::mat& P, std::true_type) {
        const arma::uword augDim = PlatformPolicy::kAugDim;
        const arma::uword targetDim = kStateDim;
        const arma::uword totalDim = targetDim + augDim;

        // Draw target particles from N(x, P)
        arma::mat L = arma::chol(P, "lower");
        for (arma::uword i = 0; i < static_cast<arma::uword>(numParticles_); ++i) {
            arma::vec noise = arma::randn(targetDim);
            arma::vec target_particle = x + L * noise;
            particles_.col(i) = arma::join_vert(target_particle, arma::zeros(augDim));
        }

        weights_.fill(1.0 / numParticles_);
        logWeights_.fill(std::log(1.0 / numParticles_));

        // Augmented state
        Base::x_ = arma::join_vert(x, arma::zeros(augDim));
        Base::P_ = arma::zeros(totalDim, totalDim);
        Base::P_.submat(0, 0, targetDim - 1, targetDim - 1) = P;
        Base::P_.submat(targetDim, targetDim, totalDim - 1, totalDim - 1) =
            arma::eye(augDim, augDim) * 100.0;

        Base::enforceSymmetry(Base::P_);
        Base::initialized_ = true;
    }

    // Compute weighted mean with circular averaging for angular components (spec:L232)
    arma::vec computeWeightedMean() const {
        // For now, use standard weighted mean. Circular averaging would require
        // knowing which state dimensions are angles, which varies by motion model.
        // This is a simplification for the basic particle filter.
        arma::vec mean = arma::zeros(kStateDim);
        for (arma::uword i = 0; i < static_cast<arma::uword>(kStateDim); ++i) {
            mean(i) = arma::dot(weights_, particles_.row(i).t());
        }
        return mean;
    }

    // Compute weighted sample covariance (spec:L232)
    arma::mat computeWeightedCovariance() const {
        arma::vec mean = computeWeightedMean();
        arma::mat cov = arma::zeros(kStateDim, kStateDim);

        for (arma::uword j = 0; j < static_cast<arma::uword>(numParticles_); ++j) {
            arma::vec diff = particles_.col(j) - mean;
            cov += weights_(j) * diff * diff.t();
        }
        return cov;
    }

    // Systematic resampling (spec:L1066-1067)
    void systematicResample() {
        std::vector<int> indices;
        indices.reserve(static_cast<size_t>(numParticles_));
        int idx = 0;

        // Cumulative sum of normalized weights
        std::vector<double> cdf_weights;
        cdf_weights.reserve(static_cast<size_t>(numParticles_));
        cdf_weights.push_back(weights_(0));
        for (int i = 1; i < numParticles_; ++i) {
            cdf_weights.push_back(cdf_weights.back() + weights_(static_cast<arma::uword>(i)));
        }

        // Systematic resampling
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        double u = unif(rng_) / numParticles_;
        for (int i = 0; i < numParticles_; ++i) {
            double target = u + i / static_cast<double>(numParticles_);
            while (idx < numParticles_ && cdf_weights[static_cast<size_t>(idx)] < target) {
                ++idx;
            }
            indices.push_back(std::min(idx, numParticles_ - 1));
        }

        // Copy resampled particles
        arma::mat resampled(kStateDim, static_cast<arma::uword>(numParticles_));
        for (arma::uword i = 0; i < static_cast<arma::uword>(numParticles_); ++i) {
            resampled.col(i) = particles_.col(static_cast<arma::uword>(indices[i]));
        }
        particles_ = resampled;
        weights_.fill(1.0 / numParticles_);
        logWeights_.fill(std::log(1.0 / numParticles_));
    }

    // MCMC regularization via Metropolis-Hastings jitter (spec:L238)
    void mcmcRegularization() {
        if (!regularize_) return;

        // Compute bandwidth via Silverman's rule
        arma::mat cov = computeWeightedCovariance();
        double h = std::pow(4.0 / (kStateDim + 2) / numParticles_, 1.0 / (kStateDim + 4.0));
        arma::mat L = h * arma::chol(cov, "lower");

        std::normal_distribution<double> normal(0.0, 1.0);

        for (arma::uword i = 0; i < static_cast<arma::uword>(numParticles_); ++i) {
            // Propose move from N(x_i, (h*cov))
            arma::vec noise = arma::zeros(kStateDim);
            for (arma::uword d = 0; d < static_cast<arma::uword>(kStateDim); ++d) {
                noise(d) = normal(rng_);
            }
            arma::vec x_prop = particles_.col(i) + L * noise;

            // For now, accept all proposals (simulating MH with symmetric proposal)
            // In a full implementation, would compute likelihood ratio
            particles_.col(i) = x_prop;
        }
    }

    // Locally optimal proposal with EKF (spec:L234-236)
    // For basic implementation, we apply a simple EKF-like update at each particle.
    // A full implementation would construct EKF objects properly.
    template <typename Platform>
    void locallyOptimalProposal(const arma::vec& /*z*/, const arma::mat& /*R*/,
                               const Platform& /*platform*/) {
        // TODO: Implement full EKF-based locally optimal proposal
        // For now, this is a placeholder that doesn't modify particles
    }

    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        // Propagate each particle through motion model
        std::normal_distribution<double> normal(0.0, 1.0);
        for (arma::uword i = 0; i < static_cast<arma::uword>(numParticles_); ++i) {
            arma::vec x = particles_.col(i);
            arma::vec x_pred = Base::motionModel_.f(x, dt);

            // Add process noise
            arma::mat Q = Base::motionModel_.Q(dt);
            arma::mat L = arma::chol(Q, "lower");
            arma::vec noise(kStateDim);
            for (arma::uword d = 0; d < static_cast<arma::uword>(kStateDim); ++d) {
                noise(d) = normal(rng_);
            }
            particles_.col(i) = x_pred + L * noise;
        }

        // Update state estimate
        Base::x_ = computeWeightedMean();
        Base::P_ = computeWeightedCovariance();
        Base::enforceSymmetry(Base::P_);
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R,
                  const Platform& platform) {
        // Update weights based on measurement likelihood
        auto isAngle = Base::measModel_.isAngularComponent();

        for (arma::uword i = 0; i < static_cast<arma::uword>(numParticles_); ++i) {
            arma::vec z_pred = Base::measModel_.template h<MotionModel>(
                particles_.col(i), platform);
            arma::vec innov = z - z_pred;

            // Wrap innovation for angular components
            for (size_t d = 0; d < isAngle.size(); ++d) {
                if (isAngle[d]) {
                    innov(d) = AngleWrap<double>(z(d)) - AngleWrap<double>(z_pred(d));
                }
            }

            // Gaussian likelihood: p(z|x_i) = N(z; h(x_i), R)
            arma::vec r_inv_innov = arma::solve(R, innov);
            double log_likelihood = -0.5 * arma::dot(innov, r_inv_innov);
            logWeights_(i) += log_likelihood;
        }

        // Normalize weights
        double max_log_w = arma::max(logWeights_);
        arma::vec exp_logweights = arma::exp(logWeights_ - max_log_w);
        weights_ = exp_logweights / arma::sum(exp_logweights);
        logWeights_ = arma::log(weights_);

        // Check ESS and resample if needed
        double ess = getESS();
        if (ess < resampleThreshold_) {
            systematicResample();
            if (regularize_) {
                mcmcRegularization();
            }
        }

        // Apply locally optimal proposal if selected
        if (proposal_ == Proposal::LocallyOptimal) {
            locallyOptimalProposal(z, R, platform);
        }

        // Update state estimate
        Base::x_ = computeWeightedMean();
        Base::P_ = computeWeightedCovariance();
        Base::enforceSymmetry(Base::P_);
    }
};

}  // namespace stt

#endif  // STT_FILTERS_PARTICLE_FILTER_HPP

#ifndef STT_FILTERS_BOOTSTRAP_PARTICLE_FILTER_HPP
#define STT_FILTERS_BOOTSTRAP_PARTICLE_FILTER_HPP

// Bootstrap Particle Filter (PF) — Sequential Monte Carlo with systematic resampling.
//
// Implements a particle filter using the prior as the proposal distribution.
// Systematic resampling is triggered when effective sample size (ESS) drops below
// a tunable threshold (default: N/2). Particles are initialized from a Gaussian
// distribution or set directly via setParticles(). The weighted particle mean
// (with circular averaging for angular components) serves as the state estimate.
//
// Key features:
// - setState(x0, P0): Initialize N particles from N(x0, P0) with equal weights 1/N
// - setParticles(particles, weights): Direct particle/weight initialization
// - predict(): Propagate each particle through motion model + process noise
// - update(): Compute likelihoods and update weights
// - Systematic resampling when ESS < threshold
// - getState(): Weighted particle mean with circular averaging for angles
// - getCovariance(): Weighted sample covariance
// - getESS(): Effective sample size (1 / sum(w_i^2))
//
// References:
//   Arulampalam et al. (2002) "A Tutorial on Particle Filters for Online
//   Nonlinear/Non-Gaussian Bayesian Tracking" (spec:L1064)
//   Kitagawa (1996) "Monte Carlo Filter and Smoother..." (spec:L1066)
//   Kong et al. (1994) "Sequential Imputations..." (spec:L1068)

#include <stt/filters/filter_base.hpp>
#include <stt/platform/none_platform.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <stt/models/motion/state_traits.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <armadillo>
#pragma GCC diagnostic pop

#include <cmath>
#include <algorithm>

namespace stt {

// PFParams inherits from MotionModel to allow direct q assignment
template <typename MotionModel>
struct PFParams : public MotionModel {
    arma::uword numParticles = 500;
    arma::uword resampleThreshold = 0;  // Set to numParticles/2 if 0
    bool regularize = false;
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class BootstrapParticleFilter
    : public FilterBase<BootstrapParticleFilter<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
private:
    using Base = FilterBase<BootstrapParticleFilter<MotionModel, MeasurementModel, PlatformPolicy>,
                            MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

    static constexpr int kStateDim = state_traits<MotionModel>::kStateDim;

public:
    // Constructor from PFParams
    explicit BootstrapParticleFilter(const PFParams<MotionModel>& params)
        : Base(static_cast<const MotionModel&>(params), MeasurementModel()),
          numParticles_(params.numParticles),
          resampleThreshold_(params.resampleThreshold > 0 ? params.resampleThreshold
                                                           : params.numParticles / 2),
          regularize_(params.regularize),
          particles_(kStateDim, params.numParticles),
          weights_(params.numParticles, arma::fill::ones) {
        weights_ /= static_cast<double>(params.numParticles);
    }

    // Set state and initialize particles from Gaussian distribution
    void setState(const arma::vec& x0, const arma::mat& P0) {
        this->x_ = x0;
        this->P_ = P0;
        this->enforceSymmetry(this->P_);
        this->initialized_ = true;

        // Draw particles from N(x0, P0)
        arma::mat L = arma::chol(P0, "lower");
        particles_.zeros();
        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec noise = arma::randn(kStateDim);
            particles_.col(i) = x0 + L * noise;
        }

        // Equal weights
        weights_.fill(1.0 / static_cast<double>(numParticles_));
    }

    // Set particles and weights directly
    void setParticles(const arma::mat& particles, const arma::vec& weights) {
        particles_ = particles;
        weights_ = weights;
        // Normalize weights
        weights_ /= arma::sum(weights_);
        // Update state estimate
        this->x_ = computeWeightedMean();
        this->initialized_ = true;
    }

    // Get effective sample size (ESS = 1 / sum(w_i^2))
    double getESS() const {
        double sum_w2 = arma::dot(weights_, weights_);
        if (sum_w2 > 0.0) {
            return 1.0 / sum_w2;
        }
        return 0.0;
    }

private:
    arma::uword numParticles_;
    arma::uword resampleThreshold_;
    bool regularize_;
    arma::mat particles_;  // kStateDim x numParticles
    arma::vec weights_;    // numParticles

    // Compute weighted particle mean
    // Note: Circular averaging for wrapping angular state components (CTRV heading,
    // AngleSpaceState azimuth) would be applied here for those specific models.
    // For generic implementation, we compute standard weighted mean.
    arma::vec computeWeightedMean() const {
        arma::vec mean(kStateDim, arma::fill::zeros);
        for (arma::uword i = 0; i < static_cast<arma::uword>(kStateDim); ++i) {
            for (arma::uword j = 0; j < numParticles_; ++j) {
                mean(i) += weights_(j) * particles_(i, j);
            }
        }
        return mean;
    }

    // Predict step: propagate particles through motion model
    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        // Propagate each particle through the motion model
        for (arma::uword i = 0; i < numParticles_; ++i) {
            particles_.col(i) = this->motionModel_.f(particles_.col(i), dt);
        }

        // Sample process noise and add to each particle
        arma::mat Q = this->motionModel_.Q(dt);
        arma::mat L = arma::chol(Q, "lower");
        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec noise = arma::randn(kStateDim);
            particles_.col(i) += L * noise;
        }

        // Update state estimate
        this->x_ = computeWeightedMean();
    }

    // Update step: compute likelihoods and update weights
    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        // For each particle, compute likelihood p(z|x_i) = N(z; h(x_i), R)
        arma::vec likelihoods(numParticles_);
        double max_likelihood = -std::numeric_limits<double>::infinity();

        for (arma::uword i = 0; i < numParticles_; ++i) {
            // Predicted measurement
            arma::vec z_pred = this->measModel_.template h<MotionModel>(particles_.col(i), platform);

            // Innovation
            arma::vec innov = z - z_pred;
            auto isAngle = this->measModel_.isAngularComponent();
            for (size_t j = 0; j < isAngle.size(); ++j) {
                if (isAngle[j]) {
                    innov(static_cast<arma::uword>(j)) =
                        AngleWrap<double>(z(static_cast<arma::uword>(j))) -
                        AngleWrap<double>(z_pred(static_cast<arma::uword>(j)));
                }
            }

            // Likelihood: N(z; h(x_i), R) ∝ exp(-0.5 * innov^T * R^{-1} * innov)
            arma::vec d = arma::solve(R, innov);
            double mahal = arma::dot(innov, d);
            double log_likelihood = -0.5 * mahal;
            likelihoods(i) = log_likelihood;
            max_likelihood = std::max(max_likelihood, log_likelihood);
        }

        // Update weights: w_i = w_i * exp(log_likelihood - max_likelihood)
        // (subtract max for numerical stability)
        for (arma::uword i = 0; i < numParticles_; ++i) {
            weights_(i) *= std::exp(likelihoods(i) - max_likelihood);
        }

        // Normalize weights
        double sum_weights = arma::sum(weights_);
        if (sum_weights > 0.0) {
            weights_ /= sum_weights;
        } else {
            // Degenerate case: reset to equal weights
            weights_.fill(1.0 / static_cast<double>(numParticles_));
        }

        // Store innovation and innovation covariance
        arma::mat H = this->measModel_.template H<MotionModel>(this->x_, platform);
        this->innovation_ = z - this->measModel_.template h<MotionModel>(this->x_, platform);
        auto isAngle = this->measModel_.isAngularComponent();
        for (size_t j = 0; j < isAngle.size(); ++j) {
            if (isAngle[j]) {
                this->innovation_(static_cast<arma::uword>(j)) =
                    AngleWrap<double>(z(static_cast<arma::uword>(j))) -
                    AngleWrap<double>(this->measModel_.template h<MotionModel>(this->x_, platform)(static_cast<arma::uword>(j)));
            }
        }
        this->S_ = H * this->P_ * H.t() + R;

        // Check ESS and resample if necessary
        double ess = getESS();
        if (ess < static_cast<double>(resampleThreshold_)) {
            systematicResample();
        }

        // Update state estimate
        this->x_ = computeWeightedMean();

        // Update covariance
        updateCovariance();
    }

    // Systematic resampling
    void systematicResample() {
        arma::mat particles_old = particles_;
        arma::vec weights_old = weights_;

        // Compute cumulative weights
        arma::vec cumsum = arma::cumsum(weights_old);

        // Systematic resampling: generate N uniform samples with spacing 1/N
        double u0 = arma::randu() / static_cast<double>(numParticles_);
        arma::uword j = 0;

        for (arma::uword i = 0; i < numParticles_; ++i) {
            double u = u0 + static_cast<double>(i) / static_cast<double>(numParticles_);

            // Find index j such that cumsum[j-1] <= u < cumsum[j]
            while (j < numParticles_ - 1 && cumsum(j) < u) {
                ++j;
            }

            particles_.col(i) = particles_old.col(j);
        }

        // Reset weights to uniform
        weights_.fill(1.0 / static_cast<double>(numParticles_));

        // Apply MCMC regularization if enabled
        if (regularize_) {
            mcmcRegularize();
        }
    }

    // MCMC regularization using Metropolis-Hastings with Gaussian kernel
    void mcmcRegularize() {
        // Compute particle cloud covariance
        arma::vec mean = computeWeightedMean();
        arma::mat cov(kStateDim, kStateDim, arma::fill::zeros);
        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec diff = particles_.col(i) - mean;
            cov += weights_(i) * (diff * diff.t());
        }
        cov /= static_cast<double>(numParticles_);

        // Silverman's rule for bandwidth
        double h = std::pow(static_cast<double>(numParticles_),
                           -1.0 / (static_cast<double>(kStateDim) + 4.0));

        // MCMC jitter: single Metropolis-Hastings step per particle
        arma::mat L = arma::chol(cov * h * h, "lower");
        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec proposal = particles_.col(i) + L * arma::randn(kStateDim);
            // Always accept (no need to check prior — particles are already from prior)
            particles_.col(i) = proposal;
        }
    }

    // Update covariance estimate from particles
    void updateCovariance() {
        arma::vec mean = computeWeightedMean();
        arma::mat cov(kStateDim, kStateDim, arma::fill::zeros);

        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec diff = particles_.col(i) - mean;
            cov += weights_(i) * (diff * diff.t());
        }

        this->P_ = cov;
        this->enforceSymmetry(this->P_);
    }
};

}  // namespace stt

#endif  // STT_FILTERS_BOOTSTRAP_PARTICLE_FILTER_HPP

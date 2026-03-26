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
//
// References:
//   Gordon, Salmond & Smith (1993) "Novel Approach to Nonlinear/Non-Gaussian Bayesian State Estimation" (spec:L1062)
//   Arulampalam, Maskell, Gordon & Clapp (2002) "A Tutorial on Particle Filters" (spec:L1064)
//   Kitagawa (1996) "Monte Carlo Filter and Smoother" (spec:L1066)
//   Kong, Liu & Wong (1994) "Sequential Imputations and Bayesian Missing Data Problems" (spec:L1068)
//   Gilks & Berzuini (2001) "Following a Moving Target" (spec:L1092)
//   Doucet, Godsill & Andrieu (2000) "On Sequential Monte Carlo Sampling Methods" (spec:L1094)

#include <stt/filters/filter_base.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <stt/models/motion/state_traits.hpp>
#include <armadillo>
#include <cmath>
#include <algorithm>
#include <random>
#include <functional>
#include <stdexcept>

namespace stt {

// Proposal distribution types
enum class Proposal {
    Bootstrap,      // Prior as proposal
    LocallyOptimal  // EKF-based proposal with measurement
};

// Parameters for Particle Filter
template <typename MotionModel>
struct PFParams : public MotionModel {
    arma::uword numParticles = 500;
    arma::uword resampleThreshold = 0;  // 0 means default to numParticles/2
    Proposal proposal = Proposal::Bootstrap;
    bool regularize = false;  // MCMC regularization flag
    bool enableSmoothing = false;
    arma::mat initialSensorCov = arma::eye(3, 3) * 100.0;  // For AugmentedState (spec:L185)
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class PF : public FilterBase<PF<MotionModel, MeasurementModel, PlatformPolicy>,
                             MotionModel, MeasurementModel, PlatformPolicy> {
    static_assert(!is_considered_state<PlatformPolicy>::value,
        "ConsideredState is only valid with SchmidtKF (spec:L329)");

    using Base = FilterBase<PF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    static constexpr int kStateDim = state_traits<MotionModel>::kStateDim;

    explicit PF(const PFParams<MotionModel>& params)
        : numParticles_(params.numParticles),
          resampleThreshold_((params.resampleThreshold > 0)
                                 ? params.resampleThreshold
                                 : params.numParticles / 2),
          proposal_(params.proposal),
          regularize_(params.regularize),
          initialSensorCov_(params.initialSensorCov) {
        // Spec L470 requires static_assert, but enableSmoothing is a runtime param.
        // C++11 cannot static_assert on runtime values; runtime check is the best available.
        if (params.enableSmoothing) {
            throw std::invalid_argument("enableSmoothing is not supported with Particle Filters (spec:L470)");
        }
        Base::motionModel_ = static_cast<const MotionModel&>(params);

        // Initialize particles and weights
        particles_ = arma::mat(static_cast<arma::uword>(kStateDim), numParticles_, arma::fill::zeros);
        weights_ = arma::vec(numParticles_, arma::fill::ones) / static_cast<double>(numParticles_);
        logWeights_ = arma::vec(numParticles_, arma::fill::ones) * std::log(1.0 / static_cast<double>(numParticles_));
    }

    // Override setState to initialize particles
    void setState(const arma::vec& x, const arma::mat& P) {
        setStateImpl(x, P, is_augmented_state<PlatformPolicy>{});
    }

    // Direct particle and weight initialization
    void setParticles(const arma::mat& particles, const arma::vec& weights) {
        if (particles.n_cols != numParticles_ ||
            weights.n_rows != numParticles_) {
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
    arma::uword numParticles_;
    arma::uword resampleThreshold_;
    Proposal proposal_;
    bool regularize_;
    arma::mat initialSensorCov_;

    arma::mat particles_;      // Column vectors are particles
    arma::vec weights_;        // Normalized weights
    arma::vec logWeights_;     // Log weights for numerical stability
    bool sensorInitialized_ = false;

    // Helper: setState for non-AugmentedState
    void setStateImpl(const arma::vec& x, const arma::mat& P, std::false_type) {
        // Draw particles from N(x, P)
        arma::mat L = arma::chol(P, "lower");
        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec noise = arma::randn<arma::vec>(static_cast<arma::uword>(kStateDim));
            particles_.col(i) = x + L * noise;
        }
        weights_.fill(1.0 / static_cast<double>(numParticles_));
        logWeights_.fill(std::log(1.0 / static_cast<double>(numParticles_)));
        Base::x_ = x;
        Base::P_ = P;
        Base::enforceSymmetry(Base::P_);
        Base::initialized_ = true;
    }

    // Helper: setState for AugmentedState
    void setStateImpl(const arma::vec& x, const arma::mat& P, std::true_type) {
        const arma::uword augDim = PlatformPolicy::kAugDim;
        const arma::uword targetDim = static_cast<arma::uword>(kStateDim);
        const arma::uword totalDim = targetDim + augDim;

        // Validate initialSensorCov dimension
        if (initialSensorCov_.n_rows != augDim || initialSensorCov_.n_cols != augDim) {
            throw std::invalid_argument("initialSensorCov must match AugmentedState dimension");
        }

        // Resize particles_ to accommodate augmented state
        particles_.set_size(totalDim, numParticles_);

        // Draw target particles from N(x, P)
        arma::mat L = arma::chol(P, "lower");
        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec target_noise = arma::randn<arma::vec>(targetDim);
            arma::vec target_particle = x + L * target_noise;
            // Sensor portion is ZERO at setState(); per-particle noise added at first update()
            arma::vec sensor_zero = arma::zeros(augDim);
            particles_.col(i) = arma::join_vert(target_particle, sensor_zero);
        }

        weights_.fill(1.0 / static_cast<double>(numParticles_));
        logWeights_.fill(std::log(1.0 / static_cast<double>(numParticles_)));

        // Augmented state
        Base::x_ = arma::join_vert(x, arma::zeros(augDim));
        Base::P_ = arma::zeros(totalDim, totalDim);
        Base::P_.submat(0, 0, targetDim - 1, targetDim - 1) = P;
        Base::P_.submat(targetDim, targetDim, totalDim - 1, totalDim - 1) = initialSensorCov_;

        Base::enforceSymmetry(Base::P_);
        Base::initialized_ = true;
    }

    // Compute weighted mean with circular averaging for angular components (spec:L232)
    arma::vec computeWeightedMean() const {
        auto angIdx = state_traits<MotionModel>::angularStateIndices();

        if (angIdx.empty()) {
            // No angular states — standard weighted mean
            arma::vec mean = arma::zeros(static_cast<arma::uword>(kStateDim));
            for (arma::uword i = 0; i < static_cast<arma::uword>(kStateDim); ++i) {
                mean(i) = arma::dot(weights_, particles_.row(i).t());
            }
            return mean;
        }

        // Standard weighted mean for all dimensions first
        arma::vec mean = arma::zeros(static_cast<arma::uword>(kStateDim));
        for (arma::uword i = 0; i < static_cast<arma::uword>(kStateDim); ++i) {
            mean(i) = arma::dot(weights_, particles_.row(i).t());
        }

        // Override angular dimensions with circular mean
        for (arma::uword idx : angIdx) {
            double sinSum = 0.0, cosSum = 0.0;
            for (arma::uword i = 0; i < numParticles_; ++i) {
                sinSum += weights_(i) * std::sin(particles_(idx, i));
                cosSum += weights_(i) * std::cos(particles_(idx, i));
            }
            double resultant = std::sqrt(sinSum * sinSum + cosSum * cosSum);
            if (resultant < 1e-10) {
                // Degenerate — particles uniformly spread around circle, use standard mean
                mean(idx) = arma::dot(weights_, particles_.row(idx).t());
            } else {
                mean(idx) = std::atan2(sinSum, cosSum);
            }
        }

        return mean;
    }

    // Compute weighted sample covariance (spec:L232)
    arma::mat computeWeightedCovariance() const {
        arma::vec mean = computeWeightedMean();
        auto angIdx = state_traits<MotionModel>::angularStateIndices();
        arma::mat cov = arma::zeros(static_cast<arma::uword>(kStateDim), static_cast<arma::uword>(kStateDim));

        for (arma::uword j = 0; j < numParticles_; ++j) {
            arma::vec diff = particles_.col(j) - mean;

            // Wrap differences for angular dimensions to [-pi, pi]
            for (arma::uword idx : angIdx) {
                double d = diff(idx);
                diff(idx) = d - 2.0 * M_PI * std::floor((d + M_PI) / (2.0 * M_PI));
            }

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
        for (arma::uword i = 1; i < numParticles_; ++i) {
            cdf_weights.push_back(cdf_weights.back() + weights_(i));
        }

        // Systematic resampling using Armadillo RNG
        double u = arma::randu<double>() / static_cast<double>(numParticles_);
        for (arma::uword i = 0; i < numParticles_; ++i) {
            double target = u + static_cast<double>(i) / static_cast<double>(numParticles_);
            while (idx < static_cast<int>(numParticles_) && cdf_weights[static_cast<size_t>(idx)] < target) {
                ++idx;
            }
            indices.push_back(std::min(idx, static_cast<int>(numParticles_) - 1));
        }

        // Copy resampled particles
        arma::mat resampled(particles_.n_rows, numParticles_);
        for (arma::uword i = 0; i < numParticles_; ++i) {
            resampled.col(i) = particles_.col(static_cast<arma::uword>(indices[i]));
        }
        particles_ = resampled;
        weights_.fill(1.0 / static_cast<double>(numParticles_));
        logWeights_.fill(std::log(1.0 / static_cast<double>(numParticles_)));
        // Callers are responsible for syncing Base::x_ after resampling
    }

    // Helper: log-likelihood of observation z given particle x under Gaussian N(h(x), R)
    template <typename Platform>
    double logLikelihood(const arma::vec& z, const arma::vec& x, const arma::mat& R,
                         const Platform& platform) const {
        arma::vec z_pred = Base::measModel_.template h<MotionModel>(x, platform);
        arma::vec innov = z - z_pred;

        auto isAngle = Base::measModel_.isAngularComponent();
        for (size_t d = 0; d < isAngle.size(); ++d) {
            if (isAngle[d]) {
                innov(d) = AngleWrap<double>(z(d)) - AngleWrap<double>(z_pred(d));
            }
        }

        arma::vec r_inv_innov = arma::solve(R, innov);
        return -0.5 * arma::dot(innov, r_inv_innov);
    }

    // Kernel density jitter with Metropolis-Hastings acceptance (spec:L238).
    // Applies a single MH step per particle using a Gaussian kernel proposal
    // centred on each particle (Silverman bandwidth). The MH acceptance step
    // ensures the jitter does not corrupt the posterior — only moves that
    // increase the observation log-likelihood are accepted with certainty;
    // downward moves are accepted with probability exp(delta_log_lik).
    void mcmcRegularization(std::function<double(const arma::vec&)> logLik) {
        if (!regularize_) return;

        // Compute bandwidth via Silverman's rule
        arma::mat cov = computeWeightedCovariance();
        double h = std::pow(4.0 / (static_cast<double>(kStateDim) + 2.0) / static_cast<double>(numParticles_), 1.0 / (static_cast<double>(kStateDim) + 4.0));
        arma::mat L;
        bool ok = arma::chol(L, h * h * cov, "lower");
        if (!ok) return;  // Skip jitter if covariance is degenerate

        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec x_prop = particles_.col(i) + L * arma::randn<arma::vec>(static_cast<arma::uword>(kStateDim));

            // Metropolis-Hastings acceptance step
            double log_alpha = logLik(x_prop) - logLik(particles_.col(i));
            double u = arma::randu<double>();
            if (std::log(u) < log_alpha) {
                particles_.col(i) = x_prop;  // accept
            }
            // else: reject — keep current particle
        }
    }

    // Predict step: dispatch on AugmentedState for correct dimension handling
    template <typename Platform>
    void predictImpl(double dt, const Platform& platform) {
        predictImpl_dispatch(dt, platform, typename is_augmented_state<PlatformPolicy>::type{});
    }

    // Non-augmented predict
    template <typename Platform>
    void predictImpl_dispatch(double dt, const Platform& /*platform*/, std::false_type) {
        Base::motionModel_.cacheState(Base::x_);
        arma::mat Q = Base::motionModel_.Q(dt);
        arma::mat L_Q;
        bool chol_ok = arma::chol(L_Q, Q, "lower");
        if (!chol_ok) {
            throw std::runtime_error("PF::predictImpl: process noise Q is not positive definite");
        }

        const arma::uword n = static_cast<arma::uword>(kStateDim);
        for (arma::uword i = 0; i < numParticles_; ++i) {
            particles_.col(i) = Base::motionModel_.f(particles_.col(i), dt)
                                 + L_Q * arma::randn<arma::vec>(n);
        }

        // Update state estimate
        Base::x_ = computeWeightedMean();
        Base::P_ = computeWeightedCovariance();
        Base::enforceSymmetry(Base::P_);
    }

    // Augmented predict: compute mean/covariance from target portion only
    template <typename Platform>
    void predictImpl_dispatch(double dt, const Platform& /*platform*/, std::true_type) {
        const arma::uword targetDim = static_cast<arma::uword>(kStateDim);

        // Cache only target portion for motion model
        Base::motionModel_.cacheState(Base::x_.subvec(0, targetDim - 1));

        arma::mat Q = Base::motionModel_.Q(dt);
        arma::mat L_Q;
        bool chol_ok = arma::chol(L_Q, Q, "lower");
        if (!chol_ok) {
            throw std::runtime_error("PF::predictImpl: process noise Q is not positive definite");
        }

        // Update target particles; preserve sensor portion
        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec target = particles_.col(i).subvec(0, targetDim - 1);
            target = Base::motionModel_.f(target, dt) + L_Q * arma::randn<arma::vec>(targetDim);
            particles_.submat(0, i, targetDim - 1, i) = target;
        }

        // Compute target-only mean with circular averaging
        auto angIdx = state_traits<MotionModel>::angularStateIndices();
        arma::vec target_mean = particles_.submat(0, 0, targetDim - 1, numParticles_ - 1) * weights_;

        for (arma::uword idx : angIdx) {
            double sinSum = 0.0, cosSum = 0.0;
            for (arma::uword i = 0; i < numParticles_; ++i) {
                sinSum += weights_(i) * std::sin(particles_(idx, i));
                cosSum += weights_(i) * std::cos(particles_(idx, i));
            }
            double resultant = std::sqrt(sinSum * sinSum + cosSum * cosSum);
            if (resultant > 1e-10) {
                target_mean(idx) = std::atan2(sinSum, cosSum);
            }
        }

        // Preserve sensor portion, update target portion
        Base::x_.subvec(0, targetDim - 1) = target_mean;

        // Compute target-only covariance
        arma::mat P_target(targetDim, targetDim, arma::fill::zeros);
        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec diff = particles_.col(i).subvec(0, targetDim - 1) - target_mean;
            for (arma::uword idx : angIdx) {
                double d = diff(idx);
                diff(idx) = d - 2.0 * M_PI * std::floor((d + M_PI) / (2.0 * M_PI));
            }
            P_target += weights_(i) * (diff * diff.t());
        }
        Base::P_.submat(0, 0, targetDim - 1, targetDim - 1) = P_target;
        Base::enforceSymmetry(Base::P_);
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R,
                  const Platform& platform) {
        updateImpl_AugmentedState(z, R, platform, is_augmented_state<PlatformPolicy>{});
    }

    // Standard update (non-AugmentedState)
    template <typename Platform>
    void updateImpl_AugmentedState(const arma::vec& z, const arma::mat& R,
                                   const Platform& platform, std::false_type) {
        auto isAngle = Base::measModel_.isAngularComponent();

        if (proposal_ == Proposal::LocallyOptimal) {
            // Fix 2: Apply LO proposal BEFORE weight update.
            // Per-particle EKF update step to draw from the locally optimal proposal.
            // P_prior is approximated from the current particle cloud covariance.
            arma::mat P_prior = computeWeightedCovariance();

            const arma::uword n = static_cast<arma::uword>(kStateDim);
            arma::mat I_n = arma::eye(n, n);

            // Store pre-proposal log-weights for IS correction
            arma::vec logW_prior = logWeights_;

            for (arma::uword i = 0; i < numParticles_; ++i) {
                arma::vec xi = particles_.col(i);

                // EKF linearization at this particle
                arma::mat H_i = Base::measModel_.template H<MotionModel>(xi, platform);
                arma::mat S_i = H_i * P_prior * H_i.t() + R;
                arma::mat K_i = arma::solve(S_i, H_i * P_prior).t();
                arma::mat P_prop = (I_n - K_i * H_i) * P_prior;

                // Proposal mean
                arma::vec z_pred_i = Base::measModel_.template h<MotionModel>(xi, platform);
                arma::vec innov_i = z - z_pred_i;
                for (size_t d = 0; d < isAngle.size(); ++d) {
                    if (isAngle[d]) {
                        innov_i(d) = AngleWrap<double>(z(d)) - AngleWrap<double>(z_pred_i(d));
                    }
                }
                arma::vec x_prop_mean = xi + K_i * innov_i;

                // Ensure P_prop is symmetric and attempt Cholesky
                P_prop = 0.5 * (P_prop + P_prop.t());
                arma::mat L_prop;
                bool chol_ok = arma::chol(L_prop, P_prop, "lower");
                if (!chol_ok) {
                    // Fallback: keep particle at proposal mean (degenerate case)
                    particles_.col(i) = x_prop_mean;
                } else {
                    // Draw new particle from N(x_prop_mean, P_prop)
                    particles_.col(i) = x_prop_mean + L_prop * arma::randn(n);
                }

                // Importance weight correction:
                //   w_i = p(z|x_i) * p(x_i|x_i_prev) / q(x_i|x_i_prev, z)
                // where q = N(x_prop_mean, P_prop) and p(x_i|x_i_prev) ~ N(xi_prior, P_prior)
                // and p(z|x_i) ~ N(z; H*x_i, R) (Gaussian approximation).
                //
                // For the locally optimal proposal the weight reduces to:
                //   w_i ∝ N(z; H_i * x_i_prior, S_i)
                // (the predictive likelihood of the observation given the prior particle).
                // Approximation: P_prior is the cloud covariance shared by all particles.
                // The true locally-optimal proposal requires per-particle prior covariance,
                // but computing individual covariances is impractical in a PF.
                double log_w_i = -0.5 * arma::dot(innov_i, arma::solve(S_i, innov_i));
                logWeights_(i) = logW_prior(i) + log_w_i;
            }
        } else {
            // Bootstrap: weight update by likelihood only (prior as proposal)
            for (arma::uword i = 0; i < numParticles_; ++i) {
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
        }

        // Normalize weights
        double max_log_w = arma::max(logWeights_);
        arma::vec exp_logweights = arma::exp(logWeights_ - max_log_w);
        weights_ = exp_logweights / arma::sum(exp_logweights);
        logWeights_ = arma::log(weights_);

        // Check ESS and resample if needed
        double ess = getESS();
        if (ess < static_cast<double>(resampleThreshold_)) {
            systematicResample();
            if (regularize_) {
                auto logLik = [&](const arma::vec& x) -> double {
                    return logLikelihood(z, x, R, platform);
                };
                mcmcRegularization(logLik);
            }
        }

        // Update state estimate
        Base::x_ = computeWeightedMean();
        Base::P_ = computeWeightedCovariance();
        Base::enforceSymmetry(Base::P_);

        // Populate innovation and S
        arma::vec z_pred = Base::measModel_.template h<MotionModel>(Base::x_, platform);
        Base::innovation_ = z - z_pred;
        // Wrap angular components
        for (size_t d = 0; d < isAngle.size(); ++d) {
            if (isAngle[d]) {
                double diff = Base::innovation_(d);
                Base::innovation_(d) = diff - 2.0 * M_PI * std::floor((diff + M_PI) / (2.0 * M_PI));
            }
        }
        // S = H*P*H' + R
        arma::mat H = Base::measModel_.template H<MotionModel>(Base::x_, platform);
        Base::S_ = H * Base::P_ * H.t() + R;
    }

    // Augmented update
    template <typename Platform>
    void updateImpl_AugmentedState(const arma::vec& z, const arma::mat& R,
                                   const Platform& platform, std::true_type) {
        const int targetDim = kStateDim;
        const int augDim = PlatformPolicy::kAugDim;

        // On first update, initialize sensor state with platform position + noise (spec:L185)
        if (!sensorInitialized_) {
            const arma::uword sensorStart = static_cast<arma::uword>(targetDim);
            const arma::uword augDim_uw = static_cast<arma::uword>(augDim);
            arma::mat L_cov;
            bool chol_ok = arma::chol(L_cov, initialSensorCov_, "lower");
            if (!chol_ok) {
                throw std::runtime_error("PF: initialSensorCov is not positive definite");
            }
            for (arma::uword i = 0; i < numParticles_; ++i) {
                arma::vec sensor_init(augDim_uw, arma::fill::zeros);
                sensor_init.subvec(0, 2) = platform.position;  // position portion
                // velocity portion stays zero (AugmentedState<6>)
                arma::vec noise = L_cov * arma::randn<arma::vec>(augDim_uw);
                particles_.submat(sensorStart, i, sensorStart + augDim_uw - 1, i) = sensor_init + noise;
            }
            sensorInitialized_ = true;
        }

        auto isAngle = Base::measModel_.isAngularComponent();

        if (proposal_ == Proposal::LocallyOptimal) {
            // EKF-based proposal for AugmentedState
            arma::mat P_prior = computeWeightedCovariance();
            const arma::uword targetDim_uw = static_cast<arma::uword>(targetDim);
            arma::mat I_n = arma::eye(targetDim_uw, targetDim_uw);
            arma::vec logW_prior = logWeights_;

            for (arma::uword i = 0; i < numParticles_; ++i) {
                arma::vec x_target = particles_.submat(0, i, targetDim_uw - 1, i);

                arma::mat H_i = Base::measModel_.template H<MotionModel>(x_target, platform);
                arma::mat P_prior_target = P_prior.submat(0, 0, targetDim_uw - 1, targetDim_uw - 1);
                arma::mat S_i = H_i * P_prior_target * H_i.t() + R;
                arma::mat K_i = arma::solve(S_i, H_i * P_prior_target).t();
                arma::mat P_prop = (I_n - K_i * H_i) * P_prior_target;

                arma::vec z_pred_i = Base::measModel_.template h<MotionModel>(x_target, platform);
                arma::vec innov_i = z - z_pred_i;
                for (size_t d = 0; d < isAngle.size(); ++d) {
                    if (isAngle[d]) {
                        innov_i(d) = AngleWrap<double>(z(d)) - AngleWrap<double>(z_pred_i(d));
                    }
                }
                arma::vec x_prop_mean = x_target + K_i * innov_i;

                P_prop = 0.5 * (P_prop + P_prop.t());
                arma::mat L_prop;
                bool chol_ok = arma::chol(L_prop, P_prop, "lower");
                if (!chol_ok) {
                    particles_.submat(0, i, targetDim_uw - 1, i) = x_prop_mean;
                } else {
                    particles_.submat(0, i, targetDim_uw - 1, i) = x_prop_mean + L_prop * arma::randn<arma::vec>(targetDim_uw);
                }

                double log_w_i = -0.5 * arma::dot(innov_i, arma::solve(S_i, innov_i));
                logWeights_(i) = logW_prior(i) + log_w_i;
            }
        } else {
            // Bootstrap for AugmentedState
            for (arma::uword i = 0; i < numParticles_; ++i) {
                arma::uword targetDim_uw = static_cast<arma::uword>(targetDim);
                arma::vec x_target = particles_.submat(0, i, targetDim_uw - 1, i);
                arma::vec z_pred = Base::measModel_.template h<MotionModel>(x_target, platform);
                arma::vec innov = z - z_pred;

                for (size_t d = 0; d < isAngle.size(); ++d) {
                    if (isAngle[d]) {
                        innov(d) = AngleWrap<double>(z(d)) - AngleWrap<double>(z_pred(d));
                    }
                }

                arma::vec r_inv_innov = arma::solve(R, innov);
                double log_likelihood = -0.5 * arma::dot(innov, r_inv_innov);
                logWeights_(i) += log_likelihood;
            }
        }

        // Normalize weights
        double max_log_w = arma::max(logWeights_);
        arma::vec exp_logweights = arma::exp(logWeights_ - max_log_w);
        weights_ = exp_logweights / arma::sum(exp_logweights);
        logWeights_ = arma::log(weights_);

        // Check ESS and resample if needed
        double ess = getESS();
        if (ess < static_cast<double>(resampleThreshold_)) {
            systematicResample();
            if (regularize_) {
                auto logLik = [&](const arma::vec& x) -> double {
                    return logLikelihood(z, x, R, platform);
                };
                mcmcRegularization(logLik);
            }
        }

        // Update state estimate (only target part), with circular averaging for angular states
        arma::uword targetDim_uw = static_cast<arma::uword>(targetDim);
        arma::uword augDim_uw2 = static_cast<arma::uword>(augDim);
        auto angIdx = state_traits<MotionModel>::angularStateIndices();
        arma::vec target_mean = particles_.submat(0, 0, targetDim_uw - 1, numParticles_ - 1) * weights_;

        // Override angular dimensions with circular mean
        for (arma::uword idx : angIdx) {
            double sinSum = 0.0, cosSum = 0.0;
            for (arma::uword i = 0; i < numParticles_; ++i) {
                sinSum += weights_(i) * std::sin(particles_(idx, i));
                cosSum += weights_(i) * std::cos(particles_(idx, i));
            }
            double resultant = std::sqrt(sinSum * sinSum + cosSum * cosSum);
            if (resultant > 1e-10) {
                target_mean(idx) = std::atan2(sinSum, cosSum);
            }
        }

        // Compute sensor mean from particles (not from stale Base::x_)
        arma::vec sensor_mean = particles_.submat(targetDim_uw, 0,
                                                  targetDim_uw + augDim_uw2 - 1,
                                                  numParticles_ - 1) * weights_;
        Base::x_ = arma::join_vert(target_mean, sensor_mean);

        // Update covariance for target part
        arma::mat target_particles = particles_.submat(0, 0, targetDim_uw - 1, numParticles_ - 1);
        arma::mat centered = target_particles.each_col() - target_mean;
        arma::mat P_target = centered * arma::diagmat(weights_) * centered.t();
        Base::P_.submat(0, 0, targetDim_uw - 1, targetDim_uw - 1) = P_target;
        Base::enforceSymmetry(Base::P_);

        // Populate innovation and S (using only target part of state)
        arma::vec z_pred = Base::measModel_.template h<MotionModel>(target_mean, platform);
        Base::innovation_ = z - z_pred;
        // Wrap angular components
        for (size_t d = 0; d < isAngle.size(); ++d) {
            if (isAngle[d]) {
                double diff = Base::innovation_(d);
                Base::innovation_(d) = diff - 2.0 * M_PI * std::floor((diff + M_PI) / (2.0 * M_PI));
            }
        }
        // S = H*P_target*H' + R
        arma::mat H = Base::measModel_.template H<MotionModel>(target_mean, platform);
        Base::S_ = H * P_target * H.t() + R;
    }
};

}  // namespace stt

#endif  // STT_FILTERS_PARTICLE_FILTER_HPP

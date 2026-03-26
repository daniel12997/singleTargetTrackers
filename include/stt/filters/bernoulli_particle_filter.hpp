#ifndef STT_FILTERS_BERNOULLI_PARTICLE_FILTER_HPP
#define STT_FILTERS_BERNOULLI_PARTICLE_FILTER_HPP

// Bernoulli Particle Filter (spec:L337-362).
//
// Extends the bootstrap particle filter to jointly estimate the target's spatial
// state and its existence probability. The predict step applies a configurable
// survival probability p_S. The update step incorporates detection probability p_D
// and clutter density lambda_c to update both the spatial distribution and the
// existence probability.
//
// References:
//   Ristic, Vo & Clark (2012) "A Tutorial on Bernoulli Filters: Theory, Implementation
//     and Applications" IEEE Trans. Signal Processing, 60(7), 3406-3430 (spec:L1082)

#include <stt/filters/filter_base.hpp>
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <stt/models/motion/state_traits.hpp>
#include <armadillo>
#include <cmath>
#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>

namespace stt {

// Parameters for Bernoulli Particle Filter
template <typename MotionModel>
struct BernoulliPFParams : public MotionModel {
    // Inherited from MotionModel: q, etc.

    // Particle filter parameters
    arma::uword numParticles = 500;
    arma::uword resampleThreshold = 0;  // 0 means default to numParticles/2 (spec:L151)

    // Bernoulli-specific parameters
    double survivalProbability = 0.99;
    double detectionProbability = 0.9;
    double clutterDensity = 1e-6;
    double initialExistenceProbability = 0.5;  // Default: 0.5 (spec:L155)

    // Filter parameters
    bool enableSmoothing = false;
    arma::mat initialSensorCov = arma::eye(3, 3) * 100.0;  // For AugmentedState (spec:L185)
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class BernoulliPF
    : public FilterBase<BernoulliPF<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    static_assert(!is_considered_state<PlatformPolicy>::value,
        "ConsideredState is only valid with SchmidtKF (spec:L329)");

    using Base = FilterBase<BernoulliPF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit BernoulliPF(const BernoulliPFParams<MotionModel>& params) {
        // Spec L470 requires static_assert, but enableSmoothing is a runtime param.
        // C++11 cannot static_assert on runtime values; runtime check is the best available.
        if (params.enableSmoothing) {
            throw std::invalid_argument("enableSmoothing is not supported with Particle Filters (spec:L470)");
        }
        Base::motionModel_ = static_cast<const MotionModel&>(params);
        numParticles_ = params.numParticles;
        resampleThreshold_ = (params.resampleThreshold > 0) ? params.resampleThreshold : params.numParticles / 2;
        survivalProbability_ = params.survivalProbability;
        detectionProbability_ = params.detectionProbability;
        clutterDensity_ = params.clutterDensity;
        existenceProbability_ = params.initialExistenceProbability;
        initialSensorCov_ = params.initialSensorCov;

        // Initialize particle storage
        particles_ = arma::mat(Base::kStateDim, numParticles_, arma::fill::zeros);
        weights_ = arma::vec(numParticles_, arma::fill::ones) / static_cast<double>(numParticles_);
    }

    // Override setState to initialize particles
    void setState(const arma::vec& x, const arma::mat& P) {
        setStateImpl(x, P, is_augmented_state<PlatformPolicy>{});
    }

    // Get existence probability
    double getExistenceProbability() const {
        return existenceProbability_;
    }

    // Set particles and weights directly
    void setParticles(const arma::mat& particles, const arma::vec& weights) {
        if (particles.n_cols != numParticles_ || weights.n_rows != numParticles_) {
            throw std::invalid_argument("Particle and weight dimensions must match numParticles");
        }
        particles_ = particles;
        weights_ = weights / arma::sum(weights);  // Normalize weights
        updateStateFromParticles();
    }

    // Update with no detection
    // Note: no initialized_ guard — existenceProbability_ is set in constructor,
    // but semantic meaning requires setState() to have been called first.
    void updateNoDetection() {
        // (spec:L360): p_exist_updated = (1 - p_D) * p_exist_predicted / (1 - p_D * p_exist_predicted)
        double numerator = (1.0 - detectionProbability_) * existenceProbability_;
        double denominator = 1.0 - detectionProbability_ * existenceProbability_;
        if (denominator > 0.0) {
            existenceProbability_ = numerator / denominator;
        }
        // Clamp to ensure p_exist > 0 (spec:L358)
        existenceProbability_ = std::max(existenceProbability_, 1e-10);
    }

    // Get effective sample size
    double getESS() const {
        double sum_sq = arma::sum(weights_ % weights_);
        if (sum_sq > 0.0) {
            return 1.0 / sum_sq;
        }
        return 0.0;
    }

private:
    arma::uword numParticles_;
    arma::uword resampleThreshold_;
    double survivalProbability_;
    double detectionProbability_;
    double clutterDensity_;
    double existenceProbability_;

    arma::mat particles_;  // Column vectors are particles (spec:L232)
    arma::vec weights_;    // Particle weights
    arma::mat initialSensorCov_;
    bool sensorInitialized_ = false;

    // Helper: setState for non-AugmentedState
    void setStateImpl(const arma::vec& x, const arma::mat& P, std::false_type) {
        // Draw particles from N(x, P) (spec:L232)
        arma::vec mu = x;
        arma::mat L;
        bool chol_ok = arma::chol(L, P, "lower");
        if (!chol_ok) {
            throw std::runtime_error("BernoulliPF: Cholesky decomposition failed in setStateImpl — matrix not positive definite");
        }
        particles_ = arma::repmat(mu, 1, numParticles_) + L * arma::randn(Base::kStateDim, numParticles_);
        weights_.fill(1.0 / static_cast<double>(numParticles_));

        // Update state and covariance
        updateStateFromParticles();
        Base::initialized_ = true;
    }

    // Helper: setState for AugmentedState
    void setStateImpl(const arma::vec& x, const arma::mat& P, std::true_type) {
        const int augDim = PlatformPolicy::kAugDim;
        const int targetDim = Base::kStateDim;
        const int totalDim = targetDim + augDim;

        if (initialSensorCov_.n_rows != augDim || initialSensorCov_.n_cols != augDim) {
            throw std::invalid_argument("initialSensorCov must match AugmentedState dimension");
        }

        // Draw particles from N(x, P) for target part (spec:L232)
        arma::vec mu = x;
        arma::mat L;
        bool chol_ok = arma::chol(L, P, "lower");
        if (!chol_ok) {
            throw std::runtime_error("BernoulliPF: Cholesky decomposition failed in setStateImpl — matrix not positive definite");
        }
        arma::mat target_particles = arma::repmat(mu, 1, numParticles_) + L * arma::randn(targetDim, numParticles_);

        // Build augmented particles: [target_particles; sensor_state]
        particles_ = arma::zeros(totalDim, numParticles_);
        particles_.submat(0, 0, targetDim - 1, numParticles_ - 1) = target_particles;

        weights_.fill(1.0 / static_cast<double>(numParticles_));

        // Build augmented state and covariance
        arma::vec target_state = arma::mean(particles_.submat(0, 0, targetDim - 1, numParticles_ - 1), 1);
        Base::x_ = arma::join_vert(target_state, arma::zeros(augDim));

        Base::P_ = arma::zeros(totalDim, totalDim);
        Base::P_.submat(0, 0, targetDim - 1, targetDim - 1) = P;
        Base::P_.submat(targetDim, targetDim, totalDim - 1, totalDim - 1) = initialSensorCov_;

        Base::enforceSymmetry(Base::P_);
        Base::initialized_ = true;
    }

    // Update state and covariance from particles (weighted mean and sample covariance)
    void updateStateFromParticles() {
        updateStateFromParticlesImpl(is_augmented_state<PlatformPolicy>{});
    }

    // Non-AugmentedState: compute weighted mean and covariance
    void updateStateFromParticlesImpl(std::false_type) {
        auto angIdx = state_traits<MotionModel>::angularStateIndices();

        // Compute weighted mean with circular averaging (spec:L232)
        if (angIdx.empty()) {
            Base::x_ = particles_ * weights_;
        } else {
            Base::x_ = particles_ * weights_;
            // Override angular dimensions with circular mean
            for (arma::uword idx : angIdx) {
                double sinSum = 0.0, cosSum = 0.0;
                for (arma::uword i = 0; i < numParticles_; ++i) {
                    sinSum += weights_(i) * std::sin(particles_(idx, i));
                    cosSum += weights_(i) * std::cos(particles_(idx, i));
                }
                double resultant = std::sqrt(sinSum * sinSum + cosSum * cosSum);
                if (resultant < 1e-10) {
                    Base::x_(idx) = arma::dot(particles_.row(idx), weights_);
                } else {
                    Base::x_(idx) = std::atan2(sinSum, cosSum);
                }
            }
        }

        // Compute weighted sample covariance (spec:L232) with wrapped differences
        arma::mat centered = particles_.each_col() - Base::x_;
        for (arma::uword j = 0; j < particles_.n_cols; ++j) {
            for (arma::uword idx : angIdx) {
                double d = centered(idx, j);
                centered(idx, j) = d - 2.0 * M_PI * std::floor((d + M_PI) / (2.0 * M_PI));
            }
        }
        Base::P_ = centered * arma::diagmat(weights_) * centered.t();
        Base::enforceSymmetry(Base::P_);
    }

    // AugmentedState: compute weighted mean for target part only
    void updateStateFromParticlesImpl(std::true_type) {
        const int targetDim = Base::kStateDim;
        const int augDim = PlatformPolicy::kAugDim;
        auto angIdx = state_traits<MotionModel>::angularStateIndices();

        // Compute weighted mean of target particles with circular averaging (spec:L232)
        arma::vec target_weighted_mean = particles_.submat(0, 0, targetDim - 1, particles_.n_cols - 1) * weights_;
        if (!angIdx.empty()) {
            // Override angular dimensions with circular mean
            for (arma::uword idx : angIdx) {
                double sinSum = 0.0, cosSum = 0.0;
                for (arma::uword i = 0; i < particles_.n_cols; ++i) {
                    sinSum += weights_(i) * std::sin(particles_(idx, i));
                    cosSum += weights_(i) * std::cos(particles_(idx, i));
                }
                double resultant = std::sqrt(sinSum * sinSum + cosSum * cosSum);
                if (resultant < 1e-10) {
                    target_weighted_mean(idx) = arma::dot(particles_.row(idx), weights_);
                } else {
                    target_weighted_mean(idx) = std::atan2(sinSum, cosSum);
                }
            }
        }

        // Keep sensor state as-is from last update
        arma::vec sensor_state = Base::x_.subvec(targetDim, targetDim + augDim - 1);
        Base::x_ = arma::join_vert(target_weighted_mean, sensor_state);

        // Compute weighted sample covariance for target part with wrapped differences
        arma::mat target_centered = particles_.submat(0, 0, targetDim - 1, particles_.n_cols - 1).each_col() - target_weighted_mean;
        for (arma::uword j = 0; j < particles_.n_cols; ++j) {
            for (arma::uword idx : angIdx) {
                double d = target_centered(idx, j);
                target_centered(idx, j) = d - 2.0 * M_PI * std::floor((d + M_PI) / (2.0 * M_PI));
            }
        }
        arma::mat P_target = target_centered * arma::diagmat(weights_) * target_centered.t();

        Base::P_.submat(0, 0, targetDim - 1, targetDim - 1) = P_target;
        Base::enforceSymmetry(Base::P_);
    }

    // Perform systematic resampling when ESS drops below threshold (spec:L230, L1066-1067)
    void resampleIfNeeded() {
        double ess = getESS();
        if (ess < static_cast<double>(resampleThreshold_)) {
            systematicResample();
        }
    }

    // Systematic resampling algorithm
    void systematicResample() {
        arma::vec cumsum_weights = arma::cumsum(weights_);
        arma::mat new_particles = arma::zeros(particles_.n_rows, numParticles_);
        arma::vec new_weights(numParticles_, arma::fill::ones);
        new_weights /= static_cast<double>(numParticles_);

        double u = arma::randu() / static_cast<double>(numParticles_);
        arma::uword j = 0;

        for (arma::uword i = 0; i < numParticles_; ++i) {
            double target = u + static_cast<double>(i) / static_cast<double>(numParticles_);
            while (j < numParticles_ - 1 && cumsum_weights(j) < target) {
                j++;
            }
            new_particles.col(i) = particles_.col(j);
        }

        particles_ = new_particles;
        weights_ = new_weights;
    }

    // Template dispatch for predict
    template <typename Platform>
    void predictImpl(double dt, const Platform& platform) {
        predictImpl_AugmentedState(dt, platform, is_augmented_state<PlatformPolicy>{});
    }

    // Standard predict (non-AugmentedState)
    template <typename Platform>
    void predictImpl_AugmentedState(double dt, const Platform& /*platform*/, std::false_type) {
        // Cache state for state-dependent motion models
        Base::motionModel_.cacheState(Base::x_);
        // Propagate each particle through motion model + process noise (spec:L228)
        arma::mat Q = Base::motionModel_.Q(dt);
        arma::mat L_Q;
        bool chol_ok = arma::chol(L_Q, Q, "lower");
        if (!chol_ok) {
            throw std::runtime_error("BernoulliPF: Cholesky decomposition failed in predict — Q matrix not positive definite");
        }

        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec f_x = Base::motionModel_.f(particles_.col(i), dt);
            arma::vec noise = L_Q * arma::randn(Base::kStateDim);
            particles_.col(i) = f_x + noise;
        }

        // Update existence probability: p_exist_predicted = p_S * p_exist (spec:L358)
        existenceProbability_ *= survivalProbability_;
        // Clamp to ensure p_exist > 0 (spec:L358)
        existenceProbability_ = std::max(existenceProbability_, 1e-10);

        updateStateFromParticles();
    }

    // Augmented predict
    template <typename Platform>
    void predictImpl_AugmentedState(double dt, const Platform& /*platform*/, std::true_type) {
        const int targetDim = Base::kStateDim;
        const int augDim = PlatformPolicy::kAugDim;

        // Cache state for state-dependent motion models
        Base::motionModel_.cacheState(Base::x_);
        arma::mat Q = Base::motionModel_.Q(dt);
        arma::mat L_Q;
        bool chol_ok = arma::chol(L_Q, Q, "lower");
        if (!chol_ok) {
            throw std::runtime_error("BernoulliPF: Cholesky decomposition failed in predict — Q matrix not positive definite");
        }

        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec target_part = particles_.submat(0, i, targetDim - 1, i);
            arma::vec f_x = Base::motionModel_.f(target_part, dt);
            arma::vec noise = L_Q * arma::randn(targetDim);
            particles_.submat(0, i, targetDim - 1, i) = f_x + noise;
            // Sensor state propagates as identity (unchanged)
        }

        // Update existence probability
        existenceProbability_ *= survivalProbability_;
        existenceProbability_ = std::max(existenceProbability_, 1e-10);

        updateStateFromParticles();
    }

    // Template dispatch for update
    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        updateImpl_AugmentedState(z, R, platform, is_augmented_state<PlatformPolicy>{});
    }

    // Standard update for non-AugmentedState
    template <typename Platform>
    void updateImpl_AugmentedState(const arma::vec& z, const arma::mat& R,
                                   const Platform& platform, std::false_type) {
        // Compute log-likelihoods for each particle: p(z | x_i) = N(z; h(x_i), R) (spec:L359)
        arma::vec log_likelihoods(numParticles_);
        auto isAngle = Base::measModel_.isAngularComponent();

        // Precompute log normalization constant (det(R) is loop-invariant)
        double log_norm = -0.5 * static_cast<double>(R.n_rows) * std::log(2.0 * M_PI) - 0.5 * std::log(arma::det(R));

        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec z_pred = Base::measModel_.template h<MotionModel>(particles_.col(i), platform);
            arma::vec innovation = z - z_pred;

            // Apply angle wrapping for angular components (spec:L728)
            for (size_t j = 0; j < isAngle.size(); ++j) {
                if (isAngle[j]) {
                    innovation(j) = AngleWrap<double>(z(j)) - AngleWrap<double>(z_pred(j));
                }
            }

            // Log-space Gaussian likelihood
            double mahal_sq = arma::dot(innovation, arma::solve(R, innovation));
            log_likelihoods(i) = log_norm - 0.5 * mahal_sq;
        }

        // Compute L (average likelihood for existence update) using log-sum-exp (spec:L359)
        double max_log_lik = arma::max(log_likelihoods);
        arma::vec shifted_lik = arma::exp(log_likelihoods - max_log_lik);
        double L = std::exp(max_log_lik) * arma::dot(weights_, shifted_lik);

        // Update weights in log-space (spec:L359)
        arma::vec log_weights = arma::log(weights_) + log_likelihoods;
        double max_lw = arma::max(log_weights);
        weights_ = arma::exp(log_weights - max_lw);
        weights_ /= arma::sum(weights_);

        // Update existence probability: p_exist_updated = (p_D * L) * p_exist_predicted / (p_D * L * p_exist_predicted + lambda_c * (1 - p_exist_predicted))
        // (spec:L359)
        double numerator = detectionProbability_ * L * existenceProbability_;
        double denominator = detectionProbability_ * L * existenceProbability_ + clutterDensity_ * (1.0 - existenceProbability_);
        if (denominator > 0.0) {
            existenceProbability_ = numerator / denominator;
        }
        // Clamp to ensure p_exist > 0
        existenceProbability_ = std::max(existenceProbability_, 1e-10);

        // Perform resampling if needed (spec:L230, L1066-1067)
        resampleIfNeeded();

        // Update state and covariance from particles
        updateStateFromParticles();

        // Update innovation/S for filter interface (after state update to use current estimate)
        arma::vec z_pred_final = Base::measModel_.template h<MotionModel>(Base::x_, platform);
        Base::innovation_ = z - z_pred_final;
        // Wrap angles in innovation
        for (size_t j = 0; j < isAngle.size(); ++j) {
            if (isAngle[j]) {
                Base::innovation_(j) = AngleWrap<double>(z(j)) - AngleWrap<double>(z_pred_final(j));
            }
        }
        arma::mat H_final = Base::measModel_.template H<MotionModel>(Base::x_, platform);
        Base::S_ = H_final * Base::P_ * H_final.t() + R;
    }

    // Augmented update
    template <typename Platform>
    void updateImpl_AugmentedState(const arma::vec& z, const arma::mat& R,
                                   const Platform& platform, std::true_type) {
        const int targetDim = Base::kStateDim;
        const int augDim = PlatformPolicy::kAugDim;

        // On first update, initialize sensor state with platform position (spec:L185)
        if (!sensorInitialized_) {
            const arma::uword sensorStart = static_cast<arma::uword>(targetDim);
            arma::mat L_cov;
            bool chol_ok = arma::chol(L_cov, initialSensorCov_, "lower");
            if (!chol_ok) {
                throw std::runtime_error("BernoulliPF: Cholesky decomposition failed in update — initialSensorCov not positive definite");
            }
            for (arma::uword i = 0; i < numParticles_; ++i) {
                arma::vec noise = L_cov * arma::randn(augDim);
                arma::vec sensor_init(static_cast<arma::uword>(augDim), arma::fill::zeros);
                sensor_init.subvec(0, 2) = platform.position;  // position portion
                // velocity portion stays zero for AugmentedState<6>
                particles_.submat(sensorStart, i, sensorStart + augDim - 1, i) = sensor_init + noise;
            }
            sensorInitialized_ = true;
        }

        // Compute log-likelihoods for each particle
        arma::vec log_likelihoods(numParticles_);
        auto isAngle = Base::measModel_.isAngularComponent();

        // Precompute log normalization constant (det(R) is loop-invariant)
        double log_norm = -0.5 * static_cast<double>(R.n_rows) * std::log(2.0 * M_PI) - 0.5 * std::log(arma::det(R));

        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec x_target = particles_.submat(0, i, targetDim - 1, i);
            arma::vec z_pred = Base::measModel_.template h<MotionModel>(x_target, platform);
            arma::vec innovation = z - z_pred;

            // Apply angle wrapping
            for (size_t j = 0; j < isAngle.size(); ++j) {
                if (isAngle[j]) {
                    innovation(j) = AngleWrap<double>(z(j)) - AngleWrap<double>(z_pred(j));
                }
            }

            // Log-space Gaussian likelihood
            double mahal_sq = arma::dot(innovation, arma::solve(R, innovation));
            log_likelihoods(i) = log_norm - 0.5 * mahal_sq;
        }

        // Compute L (average likelihood for existence update) using log-sum-exp
        double max_log_lik = arma::max(log_likelihoods);
        arma::vec shifted_lik = arma::exp(log_likelihoods - max_log_lik);
        double L = std::exp(max_log_lik) * arma::dot(weights_, shifted_lik);

        // Update weights in log-space
        arma::vec log_weights = arma::log(weights_) + log_likelihoods;
        double max_lw = arma::max(log_weights);
        weights_ = arma::exp(log_weights - max_lw);
        weights_ /= arma::sum(weights_);

        // Update existence probability
        double numerator = detectionProbability_ * L * existenceProbability_;
        double denominator = detectionProbability_ * L * existenceProbability_ + clutterDensity_ * (1.0 - existenceProbability_);
        if (denominator > 0.0) {
            existenceProbability_ = numerator / denominator;
        }
        existenceProbability_ = std::max(existenceProbability_, 1e-10);

        // Perform resampling if needed
        resampleIfNeeded();

        // Update state and covariance from particles
        updateStateFromParticles();

        // Update innovation/S for filter interface (after state update to use current estimate)
        arma::vec x_target = Base::x_.subvec(0, targetDim - 1);
        arma::vec z_pred_final = Base::measModel_.template h<MotionModel>(x_target, platform);
        Base::innovation_ = z - z_pred_final;
        // Wrap angles in innovation
        for (size_t j = 0; j < isAngle.size(); ++j) {
            if (isAngle[j]) {
                Base::innovation_(j) = AngleWrap<double>(z(j)) - AngleWrap<double>(z_pred_final(j));
            }
        }
        arma::mat H_final = Base::measModel_.template H<MotionModel>(x_target, platform);
        Base::S_ = H_final * Base::P_.submat(0, 0, targetDim - 1, targetDim - 1) * H_final.t() + R;
    }
};

}  // namespace stt

#endif  // STT_FILTERS_BERNOULLI_PARTICLE_FILTER_HPP

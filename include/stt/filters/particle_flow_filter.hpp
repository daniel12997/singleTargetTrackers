#ifndef STT_FILTERS_PARTICLE_FLOW_FILTER_HPP
#define STT_FILTERS_PARTICLE_FLOW_FILTER_HPP

// Particle Flow Filter (spec:L364-390).
//
// Moves particles from prior to posterior via continuous flow. Unlike bootstrap PF,
// all particles retain equal weight 1/N throughout — no importance weighting or
// resampling. Supports two flow types:
//   - ExactDaumHuang: deterministic exact flow (Daum & Huang, 2007)
//   - GromovStochastic: stochastic flow with Langevin dynamics
//
// The exact Daum-Huang flow moves each particle x along an ODE parameterized by
// lambda ∈ [0, 1]:
//   dx/dlambda = A(lambda) * (x - x_bar) + b(lambda)
//
// where:
//   M(lambda) = (lambda * H * P_bar * H^T + R)^{-1}
//   A(lambda) = -(1/2) * P_bar * H^T * M(lambda) * H
//   b(lambda) = (I + 2*lambda*A(lambda)) * P_bar * H^T * M(lambda) * (z - H*x_bar)
//
// For nonlinear measurement models, H is the Jacobian linearized at the prior mean.
//
// References:
//   Daum & Huang (2007) "Nonlinear Filters with Log-Homotopy" Proc. SPIE 6699 (spec:L1084)
//   Daum & Huang (2015) "Gromov's Method for Bayesian Stochastic Particle Flow"
//     Proc. IEEE Aerospace Conference (spec:L1086)

#include <stt/filters/filter_base.hpp>
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/platform/covariance_platform.hpp>
#include <stt/platform/none_platform.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <stt/models/motion/state_traits.hpp>
#include <armadillo>
#include <type_traits>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace stt {

// Flow type enumeration
enum class FlowType {
    ExactDaumHuang,   // Deterministic exact flow (spec:L370-378)
    GromovStochastic  // Stochastic flow with diffusion (spec:L380-388)
};

// Particle Flow Filter parameters
template <typename MotionModel>
struct ParticleFlowParams : public MotionModel {
    arma::uword numParticles = 100;
    FlowType flowType = FlowType::ExactDaumHuang;
    arma::uword numFlowSteps = 30;
    double flowEpsilon = 0.1;  // Tikhonov regularization for GromovStochastic (spec:L157)
    bool enableSmoothing = false;
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class ParticleFlowFilter
    : public FilterBase<ParticleFlowFilter<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    // ParticleFlowFilter is incompatible with AugmentedState (spec:L390)
    static_assert(!is_augmented_state<PlatformPolicy>::value,
        "ParticleFlowFilter is incompatible with AugmentedState (spec:L390)");
    static_assert(!is_considered_state<PlatformPolicy>::value,
        "ConsideredState is only valid with SchmidtKF (spec:L329)");

    using Base = FilterBase<ParticleFlowFilter, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit ParticleFlowFilter(const ParticleFlowParams<MotionModel>& params)
        : numParticles_(params.numParticles),
          flowType_(params.flowType),
          numFlowSteps_(params.numFlowSteps),
          flowEpsilon_(params.flowEpsilon),
          particles_(Base::kStateDim, params.numParticles),
          weights_(params.numParticles, arma::fill::ones) {
        // Spec L470 requires static_assert, but enableSmoothing is a runtime param.
        // C++11 cannot static_assert on runtime values; runtime check is the best available.
        if (params.enableSmoothing) {
            throw std::invalid_argument("enableSmoothing is not supported with Particle Filters (spec:L470)");
        }
        Base::motionModel_ = static_cast<const MotionModel&>(params);
        weights_ /= static_cast<double>(numParticles_);
    }

    // Set state and covariance: initialize particles from Gaussian
    void setState(const arma::vec& x, const arma::mat& P) {
        if (x.n_rows != static_cast<arma::uword>(Base::kStateDim)) {
            throw std::invalid_argument("State dimension mismatch");
        }
        if (P.n_rows != static_cast<arma::uword>(Base::kStateDim) ||
            P.n_cols != static_cast<arma::uword>(Base::kStateDim)) {
            throw std::invalid_argument("Covariance dimension mismatch");
        }

        Base::x_ = x;
        Base::P_ = P;
        Base::enforceSymmetry(Base::P_);

        // Initialize particles by drawing from N(x, P) (spec:L232)
        arma::mat L = arma::mat(Base::kStateDim, Base::kStateDim);
        bool chol_ok = arma::chol(L, Base::P_, "lower");
        if (!chol_ok) {
            throw std::runtime_error("ParticleFlowFilter: Cholesky failed in setState — matrix not positive definite");
        }
        for (arma::uword i = 0; i < numParticles_; ++i) {
            arma::vec noise = arma::randn(Base::kStateDim);
            particles_.col(i) = x + L * noise;
        }

        // Equal weights 1/N (spec:L366)
        weights_.fill(1.0 / static_cast<double>(numParticles_));
        Base::initialized_ = true;
    }

    // Set particles and weights directly (for testing)
    void setParticles(const arma::mat& particles, const arma::vec& weights) {
        if (particles.n_cols != weights.n_rows) {
            throw std::invalid_argument("Particle/weight count mismatch");
        }
        if (particles.n_rows != static_cast<arma::uword>(Base::kStateDim)) {
            throw std::invalid_argument("Particle state dimension mismatch");
        }

        particles_ = particles;
        weights_ = weights / arma::sum(weights);  // Normalize weights

        // Compute weighted mean with circular averaging (spec:L232)
        auto angIdx = state_traits<MotionModel>::angularStateIndices();
        Base::x_ = particles_ * weights_;
        if (!angIdx.empty()) {
            for (arma::uword idx : angIdx) {
                double sinSum = 0.0, cosSum = 0.0;
                for (arma::uword i = 0; i < particles_.n_cols; ++i) {
                    sinSum += weights_(i) * std::sin(particles_(idx, i));
                    cosSum += weights_(i) * std::cos(particles_(idx, i));
                }
                // Check for degenerate case: resultant length near zero
                double resultant = std::sqrt(sinSum * sinSum + cosSum * cosSum);
                if (resultant < 1e-10) {
                    // Degenerate case — use standard weighted mean
                    Base::x_(idx) = arma::dot(particles_.row(idx), weights_);
                } else {
                    Base::x_(idx) = std::atan2(sinSum, cosSum);
                }
            }
        }

        Base::P_ = computeWeightedCovariance();
        Base::initialized_ = true;
    }

    // Get effective sample size (all particles have weight 1/N, so ESS = N)
    double getESS() const {
        double sum_sq = arma::sum(weights_ % weights_);
        if (sum_sq <= 0.0) return 0.0;
        return 1.0 / sum_sq;
    }

private:
    arma::uword numParticles_;
    FlowType flowType_;
    arma::uword numFlowSteps_;
    double flowEpsilon_;

    arma::mat particles_;  // Nx x numParticles (state vectors as columns)
    arma::vec weights_;    // numParticles (all equal to 1/N)

    // Compute weighted sample covariance with circular averaging for angular components (spec:L232)
    arma::mat computeWeightedCovariance() const {
        auto angIdx = state_traits<MotionModel>::angularStateIndices();

        // Compute mean (standard for non-angular, circular for angular)
        arma::vec mean = particles_ * weights_;
        if (!angIdx.empty()) {
            // Override angular dimensions with circular mean
            for (arma::uword idx : angIdx) {
                double sinSum = 0.0, cosSum = 0.0;
                for (arma::uword i = 0; i < numParticles_; ++i) {
                    sinSum += weights_(i) * std::sin(particles_(idx, i));
                    cosSum += weights_(i) * std::cos(particles_(idx, i));
                }
                // Check for degenerate case: resultant length near zero
                double resultant = std::sqrt(sinSum * sinSum + cosSum * cosSum);
                if (resultant < 1e-10) {
                    // Degenerate case — use standard weighted mean
                    mean(idx) = arma::dot(particles_.row(idx), weights_);
                } else {
                    mean(idx) = std::atan2(sinSum, cosSum);
                }
            }
        }

        // Center particles and wrap angular differences
        arma::mat centered = particles_;
        for (arma::uword i = 0; i < numParticles_; ++i) {
            centered.col(i) -= mean;
            // Wrap differences for angular dimensions to [-pi, pi]
            for (arma::uword idx : angIdx) {
                double d = centered(idx, i);
                centered(idx, i) = d - 2.0 * M_PI * std::floor((d + M_PI) / (2.0 * M_PI));
            }
        }

        arma::mat cov = arma::zeros(Base::kStateDim, Base::kStateDim);
        for (arma::uword i = 0; i < numParticles_; ++i) {
            cov += weights_(i) * centered.col(i) * centered.col(i).t();
        }
        return cov;
    }

    // Predict: propagate each particle through motion model
    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        Base::motionModel_.cacheState(Base::x_);

        // Hoist Q and Cholesky factorization outside the particle loop
        arma::mat Q = Base::motionModel_.Q(dt);
        arma::mat L = arma::mat(Base::kStateDim, Base::kStateDim);
        bool chol_ok = arma::chol(L, Q, "lower");
        if (!chol_ok) {
            throw std::runtime_error("ParticleFlowFilter: Cholesky failed in predictImpl — matrix not positive definite");
        }

        for (arma::uword i = 0; i < numParticles_; ++i) {
            // Add process noise
            arma::vec noise = L * arma::randn(Base::kStateDim);

            // Propagate particle through motion model
            particles_.col(i) = Base::motionModel_.f(particles_.col(i), dt) + noise;
        }

        // Update base class state estimate with circular averaging (spec:L232)
        auto angIdx = state_traits<MotionModel>::angularStateIndices();
        Base::x_ = particles_ * weights_;
        if (!angIdx.empty()) {
            for (arma::uword idx : angIdx) {
                double sinSum = 0.0, cosSum = 0.0;
                for (arma::uword i = 0; i < numParticles_; ++i) {
                    sinSum += weights_(i) * std::sin(particles_(idx, i));
                    cosSum += weights_(i) * std::cos(particles_(idx, i));
                }
                // Check for degenerate case: resultant length near zero
                double resultant = std::sqrt(sinSum * sinSum + cosSum * cosSum);
                if (resultant < 1e-10) {
                    // Degenerate case — use standard weighted mean
                    Base::x_(idx) = arma::dot(particles_.row(idx), weights_);
                } else {
                    Base::x_(idx) = std::atan2(sinSum, cosSum);
                }
            }
        }
        Base::P_ = computeWeightedCovariance();
    }

    // Update: apply particle flow
    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        if (z.n_rows != static_cast<arma::uword>(Base::kMeasDim)) {
            throw std::invalid_argument("Measurement dimension mismatch");
        }
        if (R.n_rows != static_cast<arma::uword>(Base::kMeasDim) ||
            R.n_cols != static_cast<arma::uword>(Base::kMeasDim)) {
            throw std::invalid_argument("Measurement noise covariance dimension mismatch");
        }

        // Get prior mean and covariance
        arma::vec x_bar = particles_ * weights_;
        arma::mat P_bar = computeWeightedCovariance();

        // Linearization point is the prior mean
        arma::mat H = Base::measModel_.template H<MotionModel>(x_bar, platform);
        arma::vec h_x = Base::measModel_.template h<MotionModel>(x_bar, platform);

        // Apply particle flow based on flow type
        if (flowType_ == FlowType::ExactDaumHuang) {
            applyExactDaumHuangFlow(z, h_x, H, x_bar, P_bar, R);
        } else {
            applyGromovStochasticFlow(z, h_x, H, x_bar, P_bar, R);
        }

        // Update base class state estimate with circular averaging (spec:L232)
        auto angIdx = state_traits<MotionModel>::angularStateIndices();
        Base::x_ = particles_ * weights_;
        if (!angIdx.empty()) {
            for (arma::uword idx : angIdx) {
                double sinSum = 0.0, cosSum = 0.0;
                for (arma::uword i = 0; i < numParticles_; ++i) {
                    sinSum += weights_(i) * std::sin(particles_(idx, i));
                    cosSum += weights_(i) * std::cos(particles_(idx, i));
                }
                // Check for degenerate case: resultant length near zero
                double resultant = std::sqrt(sinSum * sinSum + cosSum * cosSum);
                if (resultant < 1e-10) {
                    // Degenerate case — use standard weighted mean
                    Base::x_(idx) = arma::dot(particles_.row(idx), weights_);
                } else {
                    Base::x_(idx) = std::atan2(sinSum, cosSum);
                }
            }
        }
        Base::P_ = computeWeightedCovariance();

        // Recompute innovation from post-flow state estimate (spec:L300)
        arma::vec z_pred_final = Base::measModel_.template h<MotionModel>(Base::x_, platform);
        Base::innovation_ = z - z_pred_final;
        auto isAngle = Base::measModel_.isAngularComponent();
        for (size_t d = 0; d < isAngle.size(); ++d) {
            if (isAngle[d]) {
                double diff = Base::innovation_(static_cast<arma::uword>(d));
                Base::innovation_(static_cast<arma::uword>(d)) = diff - 2.0 * M_PI * std::floor((diff + M_PI) / (2.0 * M_PI));
            }
        }
        arma::mat H_final = Base::measModel_.template H<MotionModel>(Base::x_, platform);
        Base::S_ = H_final * Base::P_ * H_final.t() + R;
    }

    // Apply exact Daum-Huang flow (deterministic)
    void applyExactDaumHuangFlow(const arma::vec& z, const arma::vec& h_x,
                                 const arma::mat& H, const arma::vec& x_bar,
                                 const arma::mat& P_bar, const arma::mat& R) {
        double delta_lambda = 1.0 / static_cast<double>(numFlowSteps_);

        // Precompute innovation
        arma::vec innovation = z - h_x;

        for (arma::uword step = 0; step < numFlowSteps_; ++step) {
            // Midpoint-rule Euler step: evaluate A(lambda) and b(lambda) at the midpoint
            // of each interval. This is more accurate than left-endpoint Euler.
            // The final lambda = 1 - 0.5/numFlowSteps, which converges to 1 as steps increase.
            double lambda = delta_lambda * (0.5 + static_cast<double>(step));

            // Compute M(lambda) = (lambda * H * P_bar * H^T + R)^{-1}
            // Using solve: M * X = I  =>  M = solve(lambda * H * P_bar * H^T + R, I)
            arma::mat S_lambda = lambda * H * P_bar * H.t() + R;
            arma::mat I_measure = arma::eye(Base::kMeasDim, Base::kMeasDim);
            arma::mat M = arma::solve(S_lambda, I_measure);

            // Compute A(lambda) = -(1/2) * P_bar * H^T * M(lambda) * H
            arma::mat A = -0.5 * P_bar * H.t() * M * H;

            // Compute b(lambda) = (I + 2*lambda*A(lambda)) * P_bar * H^T * M(lambda) * innovation
            arma::mat I_plus_2A = arma::eye(Base::kStateDim, Base::kStateDim) + 2.0 * lambda * A;
            arma::vec b = I_plus_2A * P_bar * H.t() * M * innovation;

            // Euler step: x += [A*(x-x_bar) + b]*delta_lambda
            for (arma::uword i = 0; i < numParticles_; ++i) {
                arma::vec dx = A * (particles_.col(i) - x_bar) + b;
                particles_.col(i) += dx * delta_lambda;
            }
        }
    }

    // Apply Gromov stochastic flow (with diffusion)
    void applyGromovStochasticFlow(const arma::vec& z, const arma::vec& h_x,
                                   const arma::mat& H, const arma::vec& x_bar,
                                   const arma::mat& P_bar, const arma::mat& R) {
        double delta_lambda = 1.0 / static_cast<double>(numFlowSteps_);

        // Precompute innovation
        arma::vec innovation = z - h_x;

        // Hoist P_bar_inv computation outside the loop (constant throughout)
        arma::mat I_state = arma::eye(Base::kStateDim, Base::kStateDim);
        arma::mat P_bar_inv = arma::solve(P_bar, I_state);

        // Hoist R_inv_H computation outside the loop (constant throughout)
        arma::mat R_inv_H = arma::solve(R, H);

        for (arma::uword step = 0; step < numFlowSteps_; ++step) {
            // Midpoint-rule Euler step: evaluate A(lambda) and b(lambda) at the midpoint
            // of each interval. This is more accurate than left-endpoint Euler.
            // The final lambda = 1 - 0.5/numFlowSteps, which converges to 1 as steps increase.
            double lambda = delta_lambda * (0.5 + static_cast<double>(step));

            // Compute M(lambda) = (lambda * H * P_bar * H^T + R)^{-1}
            arma::mat S_lambda = lambda * H * P_bar * H.t() + R;
            arma::mat I_measure = arma::eye(Base::kMeasDim, Base::kMeasDim);
            arma::mat M = arma::solve(S_lambda, I_measure);

            // Compute A(lambda) = -(1/2) * P_bar * H^T * M(lambda) * H
            arma::mat A = -0.5 * P_bar * H.t() * M * H;

            // Compute b(lambda) = (I + 2*lambda*A(lambda)) * P_bar * H^T * M(lambda) * innovation
            arma::mat I_plus_2A = I_state + 2.0 * lambda * A;
            arma::vec b = I_plus_2A * P_bar * H.t() * M * innovation;

            // Compute P_lambda = (P_bar^{-1} + lambda * H^T * R^{-1} * H)^{-1}
            arma::mat M_inv_arg = P_bar_inv + lambda * H.t() * R_inv_H;
            arma::mat P_lambda = arma::solve(M_inv_arg, I_state);

            // Compute diffusion covariance Q_flow(lambda) = P_lambda * H^T * R^{-1} * H * P_lambda
            arma::mat Q_flow = P_lambda * H.t() * R_inv_H * P_lambda;

            // Add Tikhonov regularization (spec:L388)
            Q_flow += flowEpsilon_ * I_state;

            // Cholesky factor for diffusion
            arma::mat L_diff = arma::mat(Base::kStateDim, Base::kStateDim);
            bool chol_ok = arma::chol(L_diff, Q_flow, "lower");
            if (!chol_ok) {
                throw std::runtime_error("ParticleFlowFilter: Cholesky failed in applyGromovStochasticFlow — matrix not positive definite");
            }

            // Euler-Maruyama step for each particle
            for (arma::uword i = 0; i < numParticles_; ++i) {
                arma::vec dx = A * (particles_.col(i) - x_bar) + b;
                arma::vec eta = arma::randn(Base::kStateDim);
                particles_.col(i) += (dx * delta_lambda) + L_diff * eta * std::sqrt(delta_lambda);
            }
        }
    }
};

}  // namespace stt

#endif  // STT_FILTERS_PARTICLE_FLOW_FILTER_HPP

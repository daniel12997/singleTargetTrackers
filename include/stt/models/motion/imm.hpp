#ifndef STT_MODELS_MOTION_IMM_HPP
#define STT_MODELS_MOTION_IMM_HPP

// Interacting Multiple Model (IMM) meta-motion-model.
//
// A variadic template that runs multiple sub-models in parallel and mixes their
// outputs. Follows the Blom & Bar-Shalom algorithm:
// 1. Interaction/mixing: compute mixing probabilities and mixed initial states/covariances
// 2. Filtering: each sub-model runs predict and update independently
// 3. Model probability update: compute per-model likelihoods via Bayes' rule
// 4. Combination: produce probability-weighted mixture of sub-model outputs
//
// The IMM internally manages sub-model iteration. The filter detects IMM via
// is_imm<MotionModel> trait and branches in predict() and update().
//
// State dimension mismatch: Sub-models may have different state sizes (e.g., CV is 6-state,
// CA is 9-state). The IMM operates in a common Cartesian state space sized to the maximum
// across all sub-models. Projection matrices M_j extract native state; unmapped states
// are assigned immDefaultVariance (default: 1e6) for safety.
//
// CTRV handling: The mapping between CTRV polar-velocity state and common Cartesian space
// is nonlinear. The IMM uses conversion functions at interaction/injection boundaries.
// CTRV's omega (turn rate) is stored in per-sub-model ExtraState, not in common dimension.
//
// References:
//   Blom, H. A. P., & Bar-Shalom, Y. (1988) "The interacting multiple model algorithm for
//   systems with Markovian switching coefficients" IEEE Transactions on Automatic Control
//   (spec:L1110)

#include <stt/models/motion/state_traits.hpp>
#include <stt/types.hpp>
#include <stt/utils/angle_wrap.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

#include <array>
#include <vector>
#include <tuple>
#include <type_traits>
#include <cmath>
#include <stdexcept>

namespace stt {

// Forward declaration
template <typename... Models>
struct IMM;

// Helper: Extract state dimension at compile time for a motion model
template <typename Model>
struct state_dim_of {
    static constexpr int value = state_traits<Model>::kStateDim;
};

// Helper: Compute maximum state dimension across all sub-models
template <int Max, typename Model, typename... Rest>
struct max_state_dim_helper {
    static constexpr int value =
        max_state_dim_helper<
            (state_dim_of<Model>::value > Max ? state_dim_of<Model>::value : Max),
            Rest...>::value;
};

template <int Max, typename Model>
struct max_state_dim_helper<Max, Model> {
    static constexpr int value = (state_dim_of<Model>::value > Max ? state_dim_of<Model>::value : Max);
};

template <typename Model, typename... Rest>
struct max_state_dim {
    static constexpr int value = max_state_dim_helper<0, Model, Rest...>::value;
};

// Helper: Check if IMM contains CTRV (nonlinear polar-velocity model)
template <typename T>
struct is_ctrv : std::false_type {};

// (CTRV specialization would be added in constant_turn_rate.hpp)

// Helper: check if any model in a parameter pack is an AngleSpace model.
// Uses recursive instantiation since C++11 has no fold expressions.
template <typename... Ms>
struct any_is_angle_space;

template <>
struct any_is_angle_space<> : std::false_type {};

template <typename M, typename... Rest>
struct any_is_angle_space<M, Rest...> {
    static constexpr bool value =
        (state_traits<M>::kIsAngleSpace != 0) || any_is_angle_space<Rest...>::value;
};

// ---------------------------------------------------------------------------
// Compile-time iteration helpers for IMM sub-model operations
// ---------------------------------------------------------------------------

// Helper: fill array of native state dimensions for each sub-model
template <arma::uword J, arma::uword Total>
struct IMMNativeDimHelper {
    template <typename IMMType>
    static void run(IMMType& imm, std::array<arma::uword, IMMType::kNumModels>& dims) {
        dims[J] = static_cast<arma::uword>(
            state_dim_of<typename std::tuple_element<J, typename IMMType::SubModelTuple>::type>::value);
        IMMNativeDimHelper<J + 1, Total>::run(imm, dims);
    }
};

template <arma::uword Total>
struct IMMNativeDimHelper<Total, Total> {
    template <typename IMMType>
    static void run(IMMType& /*imm*/, std::array<arma::uword, IMMType::kNumModels>& /*dims*/) {}
};

// Sub-model init: project common state/cov into each sub-model's storage
template <arma::uword J, arma::uword Total>
struct IMMInitHelper {
    template <typename IMMType>
    static void run(IMMType& imm, const arma::vec& x, const arma::mat& P) {
        const arma::uword nj = static_cast<arma::uword>(
            state_dim_of<typename std::tuple_element<J, typename IMMType::SubModelTuple>::type>::value);
        const arma::uword N = static_cast<arma::uword>(IMMType::kCommonStateDim);

        imm.subModelStates[J].zeros();
        imm.subModelCovs[J].zeros();

        imm.subModelStates[J].subvec(0, nj - 1) = x.subvec(0, nj - 1);

        imm.subModelCovs[J].submat(0, 0, nj - 1, nj - 1) = P.submat(0, 0, nj - 1, nj - 1);
        for (arma::uword i = nj; i < N; ++i) {
            imm.subModelCovs[J](i, i) = imm.immDefaultVariance;
        }

        IMMInitHelper<J + 1, Total>::run(imm, x, P);
    }
};

template <arma::uword Total>
struct IMMInitHelper<Total, Total> {
    template <typename IMMType>
    static void run(IMMType& /*imm*/, const arma::vec& /*x*/, const arma::mat& /*P*/) {}
};

// Sub-model predict: propagate each sub-model using its own f/F/Q
// Internal sub-model calls use dynamic types since sub-models may have different
// native dimensions (heterogeneous dims) — accepted hot-path allocation per design.
// The fixed-type return values from f/F/Q implicitly convert to arma::vec/mat.
template <arma::uword J, arma::uword Total>
struct IMMPredictHelper {
    template <typename IMMType>
    static void run(IMMType& imm, double dt) {
        using SubModel = typename std::tuple_element<J, typename IMMType::SubModelTuple>::type;
        static constexpr arma::uword nj =
            static_cast<arma::uword>(state_dim_of<SubModel>::value);
        const arma::uword N = static_cast<arma::uword>(IMMType::kCommonStateDim);

        // Build native-dim fixed-type state from common-space mixed state
        StateVec<nj> xj_native;
        for (arma::uword k = 0; k < nj; ++k) {
            xj_native(k) = imm.mixedStates[J](k);
        }
        arma::mat Pj_native = imm.mixedCovs[J].submat(0, 0, nj - 1, nj - 1);

        const SubModel& model = std::get<J>(imm.subModels);
        // Fixed-type return values implicitly convert to arma::vec/mat
        StateVec<nj> xj_pred = model.f(xj_native, dt);
        StateMat<nj> Fj_fixed = model.F(xj_native, dt);
        StateMat<nj> Qj_fixed = model.Q(dt);

        // Compute predicted covariance in native dim (dynamic intermediates)
        arma::mat Fj(Fj_fixed.memptr(), nj, nj);
        arma::mat Qj(Qj_fixed.memptr(), nj, nj);
        arma::mat Pj_pred_native = Fj * Pj_native * Fj.t() + Qj;

        imm.subModelStates[J].zeros();
        imm.subModelCovs[J].zeros();

        for (arma::uword k = 0; k < nj; ++k) {
            imm.subModelStates[J](k) = xj_pred(k);
        }
        imm.subModelCovs[J].submat(0, 0, nj - 1, nj - 1) = Pj_pred_native;

        if (nj < N) {
            imm.subModelStates[J].subvec(nj, N - 1) = imm.mixedStates[J].subvec(nj, N - 1);
            for (arma::uword i = nj; i < N; ++i) {
                imm.subModelCovs[J](i, i) = imm.immDefaultVariance;
            }
        }

        IMMPredictHelper<J + 1, Total>::run(imm, dt);
    }
};

template <arma::uword Total>
struct IMMPredictHelper<Total, Total> {
    template <typename IMMType>
    static void run(IMMType& /*imm*/, double /*dt*/) {}
};

// Sub-model update: EKF update for each sub-model
template <arma::uword J, arma::uword Total>
struct IMMUpdateHelper {
    template <typename IMMType, typename MeasModel, typename Platform>
    static void run(IMMType& imm, const arma::vec& z, const arma::mat& R,
                    const MeasModel& measModel, const Platform& platform) {
        using FullIMM = IMMType;

        auto& xj = imm.subModelStates[J];
        auto& Pj = imm.subModelCovs[J];

        arma::mat Hj = measModel.template H<FullIMM>(xj, platform);
        arma::vec z_pred = measModel.template h<FullIMM>(xj, platform);

        arma::vec innov = z - z_pred;
        auto isAngle = measModel.isAngularComponent();
        for (arma::uword k = 0; k < static_cast<arma::uword>(isAngle.size()); ++k) {
            if (isAngle[static_cast<size_t>(k)]) {
                double diff = z(k) - z_pred(k);
                while (diff > detail::kPi)  diff -= 2.0 * detail::kPi;
                while (diff < -detail::kPi) diff += 2.0 * detail::kPi;
                innov(k) = diff;
            }
        }

        arma::mat Sj = Hj * Pj * Hj.t() + R;
        arma::mat Kj = arma::solve(Sj, Hj * Pj).t();

        xj = xj + Kj * innov;

        const arma::uword n = xj.n_rows;
        arma::mat I = arma::eye(n, n);
        arma::mat IKH = I - Kj * Hj;
        Pj = IKH * Pj * IKH.t() + Kj * R * Kj.t();
        Pj = (Pj + Pj.t()) * 0.5;

        imm.subModelInnovations[J] = innov;
        imm.subModelInnovationCovs[J] = Sj;

        IMMUpdateHelper<J + 1, Total>::run(imm, z, R, measModel, platform);
    }
};

template <arma::uword Total>
struct IMMUpdateHelper<Total, Total> {
    template <typename IMMType, typename MeasModel, typename Platform>
    static void run(IMMType& /*imm*/, const arma::vec& /*z*/, const arma::mat& /*R*/,
                    const MeasModel& /*measModel*/, const Platform& /*platform*/) {}
};

// ---------------------------------------------------------------------------
// IMM meta-motion-model
// ---------------------------------------------------------------------------
template <typename... Models>
struct IMM {
    static_assert(sizeof...(Models) > 0, "IMM requires at least one sub-model");
    // AngleSpaceState + IMM is disallowed: IMM mixing in angle space is ill-defined
    // due to the platform-relative coordinate system (spec:L82).
    static_assert(!any_is_angle_space<Models...>::value,
                  "IMM sub-models must not use AngleSpaceState (spec:L82)");

    // Number of sub-models and common state dimension — use enum for compile-time constant
    enum { kNumModels = sizeof...(Models) };
    enum { kCommonStateDim = max_state_dim<Models...>::value };

    // Convenience aliases for fixed common-space types
    using CommonStateVec = StateVec<static_cast<arma::uword>(kCommonStateDim)>;
    using CommonStateMat = StateMat<static_cast<arma::uword>(kCommonStateDim)>;

    // Expose the sub-model tuple type so helpers can access it
    using SubModelTuple = std::tuple<Models...>;

    // Transition probability matrix [from][to] (Markov chain) — fixed size
    arma::mat::fixed<kNumModels, kNumModels> transitionMatrix;

    // Initial model probabilities
    arma::vec::fixed<kNumModels> initialProbs;

    // Default variance for unmapped states (spec:L625)
    double immDefaultVariance = 1e6;

    // Sub-models stored in a tuple
    std::tuple<Models...> subModels;

    // Current model probabilities (weights) — fixed size
    arma::vec::fixed<kNumModels> modelProbs;

    // Predicted model probabilities (c_j = sum_i p_{ij} * mu_i) stored by interact()
    // Used as Bayesian prior in updateModelProbs() (spec:L607)
    arma::vec::fixed<kNumModels> predictedProbs_;

    // Per-model states and covariances in common space — fixed std::array
    std::array<CommonStateVec, kNumModels> subModelStates;
    std::array<CommonStateMat, kNumModels> subModelCovs;

    // Per-model innovations and innovation covariances (measurement dim varies)
    std::array<arma::vec, kNumModels> subModelInnovations;
    std::array<arma::mat, kNumModels> subModelInnovationCovs;

    // Interaction/mixing state (temporary) — fixed common-space arrays
    std::array<CommonStateVec, kNumModels> mixedStates;
    std::array<CommonStateMat, kNumModels> mixedCovs;

    // Native state dimensions for each sub-model (populated by initSubModels)
    std::array<arma::uword, kNumModels> nativeDims_;

    // Constructor
    IMM() {
        // Default transition: uniform (not identity) per spec bundled fix
        transitionMatrix.fill(1.0 / static_cast<double>(kNumModels));
        initialProbs.fill(1.0 / static_cast<double>(kNumModels));
        modelProbs = initialProbs;
        predictedProbs_ = initialProbs;
        // Zero-initialize fixed arrays
        for (arma::uword j = 0; j < kNumModels; ++j) {
            subModelStates[j].zeros();
            subModelCovs[j].zeros();
            mixedStates[j].zeros();
            mixedCovs[j].zeros();
            nativeDims_[j] = 0u;
        }
    }

    // Accessor for sub-model params by index
    template <arma::uword Idx>
    typename std::tuple_element<Idx, std::tuple<Models...>>::type&
    subModelParams() {
        return std::get<Idx>(subModels);
    }

    template <arma::uword Idx>
    const typename std::tuple_element<Idx, std::tuple<Models...>>::type&
    subModelParams() const {
        return std::get<Idx>(subModels);
    }

    // Initialize sub-model states from common state (called on filter setState)
    // Each sub-model gets the projection of the common state onto its native dimensions.
    // Unmapped dimensions get zero state and immDefaultVariance covariance.
    // Also applies initialProbs to modelProbs (spec: initialProbs set by user via params).
    void initSubModels(const arma::vec& x, const arma::mat& P) {
        IMMInitHelper<0, static_cast<arma::uword>(kNumModels)>::run(*this, x, P);
        // Populate native dimension array for use in interact() capping
        IMMNativeDimHelper<0, static_cast<arma::uword>(kNumModels)>::run(*this, nativeDims_);
        // Apply user-configured initial probabilities
        modelProbs = initialProbs;
        predictedProbs_ = initialProbs;
    }

    // Interaction/mixing step (spec:L600-605)
    // Compute mixing probabilities mu_{i|j} = p_{ij} * mu_i / c_j
    // Produce mixed initial state and covariance for each sub-model j
    void interact(const arma::vec& x, const arma::mat& P) {
        // c_j = sum_i p_{ij} * mu_i (predicted model probabilities / normalization)
        arma::vec::fixed<kNumModels> c;
        c.zeros();
        for (arma::uword j = 0; j < kNumModels; ++j) {
            for (arma::uword i = 0; i < kNumModels; ++i) {
                c(j) += transitionMatrix(i, j) * modelProbs(i);
            }
        }

        // Clamp c to avoid division by zero
        for (arma::uword j = 0; j < kNumModels; ++j) {
            if (c(j) < 1e-12) c(j) = 1e-12;
        }

        // Store predicted probabilities for use as Bayesian prior in updateModelProbs()
        predictedProbs_ = c;

        // Compute mixing probabilities: mu_{i|j} = p_{ij} * mu_i / c_j
        std::array<std::array<double, kNumModels>, kNumModels> mixingProbs;
        for (arma::uword j = 0; j < kNumModels; ++j) {
            for (arma::uword i = 0; i < kNumModels; ++i) {
                mixingProbs[j][i] = (transitionMatrix(i, j) * modelProbs(i)) / c(j);
            }
        }

        // Mixed initial state and covariance for each sub-model j
        // x_0j = sum_i mu_{i|j} * x_i
        // P_0j = sum_i mu_{i|j} * [P_i_capped + (x_i - x_0j) * (x_i - x_0j)^T]
        const arma::uword N = static_cast<arma::uword>(kCommonStateDim);
        (void)x; (void)P;  // dimensions encoded in fixed arrays
        for (arma::uword j = 0; j < kNumModels; ++j) {
            mixedStates[j].zeros();
            mixedCovs[j].zeros();

            // Compute mixed state
            for (arma::uword i = 0; i < kNumModels; ++i) {
                mixedStates[j] += mixingProbs[j][i] * subModelStates[i];
            }

            // Compute mixed covariance with spread-of-means (spec:L603-605)
            // Use native-capped covariance for model i to avoid 1e6 placeholder pollution
            const arma::uword nj = nativeDims_[j];
            for (arma::uword i = 0; i < kNumModels; ++i) {
                CommonStateVec diff = subModelStates[i] - mixedStates[j];
                if (i == j) {
                    // Same model: use full covariance
                    mixedCovs[j] += mixingProbs[j][i] * (subModelCovs[i] + diff * diff.t());
                } else {
                    // Different model: use capped covariance to avoid dummy-state pollution.
                    // For model j's "extra" dimensions (beyond model i's native dim), use
                    // model j's own covariance block instead of model i's placeholder.
                    const arma::uword ni = nativeDims_[i];
                    CommonStateMat Pcapped = subModelCovs[i];
                    if (ni < N && ni < nj) {
                        // Replace the extra block (ni..nj-1) with model j's own estimate
                        arma::uword extra_start = ni;
                        arma::uword extra_end = nj - 1;
                        Pcapped.submat(extra_start, extra_start, extra_end, extra_end) =
                            subModelCovs[j].submat(extra_start, extra_start, extra_end, extra_end);
                        // Zero out cross-terms involving extra dims from model i
                        if (extra_start > 0) {
                            Pcapped.submat(0, extra_start, extra_start - 1, extra_end).zeros();
                            Pcapped.submat(extra_start, 0, extra_end, extra_start - 1).zeros();
                        }
                    }
                    mixedCovs[j] += mixingProbs[j][i] * (Pcapped + diff * diff.t());
                }
            }
        }
    }

    // Predict all sub-models using their own f/F/Q (spec:L615)
    // Must be called after interact(), which fills mixedStates/mixedCovs.
    // After this call, subModelStates/subModelCovs hold predicted common-space states.
    void predictSubModels(double dt) {
        IMMPredictHelper<0, static_cast<arma::uword>(kNumModels)>::run(*this, dt);
    }

    // Update all sub-models with measurement z (spec:L618)
    // Uses EKF update equations with common-space H from the measurement model.
    // Must be called after predictSubModels().
    // Fills subModelInnovations/subModelInnovationCovs for weight update.
    template <typename MeasModel, typename Platform>
    void updateSubModels(const arma::vec& z, const arma::mat& R,
                         const MeasModel& measModel, const Platform& platform) {
        IMMUpdateHelper<0, static_cast<arma::uword>(kNumModels)>::run(
            *this, z, R, measModel, platform);
    }

    // Update model probabilities via Bayes' rule (spec:L607)
    // Uses predictedProbs_ (c_j from interact()) as the Bayesian prior.
    // Full Gaussian likelihood including det(S) normalization.
    // mu_j^new = (c_j * N(innov_j; 0, S_j)) / sum_k(c_k * N(innov_k; 0, S_k))
    void updateModelProbs() {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
        arma::vec::fixed<kNumModels> log_weights(arma::fill::zeros);
#pragma GCC diagnostic pop

        for (arma::uword j = 0; j < kNumModels; ++j) {
            double d2 = 0.0;
            if (subModelInnovationCovs[j].n_rows > 0 && subModelInnovations[j].n_rows > 0) {
                try {
                    arma::vec d = arma::solve(subModelInnovationCovs[j], subModelInnovations[j]);
                    d2 = arma::dot(subModelInnovations[j], d);
                } catch (...) {
                    d2 = 1e6;
                }
            }

            // Full log-Gaussian likelihood: -0.5*(d2 + log(det(S)) + m*log(2*pi))
            double log_det_S = std::log(std::max(arma::det(subModelInnovationCovs[j]), 1e-300));
            double m = static_cast<double>(subModelInnovationCovs[j].n_rows);
            double log_lik = -0.5 * (d2 + log_det_S + m * std::log(2.0 * detail::kPi));

            // Use predictedProbs_ (c_j) as Bayesian prior
            double log_prior = std::log(std::max(predictedProbs_(j), 1e-300));
            log_weights(j) = log_prior + log_lik;
        }

        // Numerically stable softmax: subtract max before exp
        double log_max = arma::max(log_weights);
        arma::vec::fixed<kNumModels> weights;
        for (arma::uword j = 0; j < kNumModels; ++j) {
            weights(j) = std::exp(log_weights(j) - log_max);
        }

        double normalization = arma::sum(weights);
        if (normalization < 1e-300) {
            // Fallback: uniform distribution
            modelProbs.fill(1.0 / static_cast<double>(kNumModels));
        } else {
            for (arma::uword j = 0; j < kNumModels; ++j) {
                modelProbs(j) = weights(j) / normalization;
                modelProbs(j) = std::max(modelProbs(j), 1e-10);
            }
            // Re-normalize to ensure sum = 1.0
            modelProbs /= arma::sum(modelProbs);
        }
    }

    // Combination step (spec:L608)
    // x_combined = sum_j mu_j * x_j
    // P_combined = sum_j mu_j * [P_j + (x_j - x_combined)(x_j - x_combined)^T]
    void combine(arma::vec& x, arma::mat& P) {
        CommonStateVec x_combined;
        x_combined.zeros();
        for (arma::uword j = 0; j < kNumModels; ++j) {
            x_combined += modelProbs(j) * subModelStates[j];
        }

        CommonStateMat P_combined;
        P_combined.zeros();
        for (arma::uword j = 0; j < kNumModels; ++j) {
            CommonStateVec diff = subModelStates[j] - x_combined;
            P_combined += modelProbs(j) * (subModelCovs[j] + diff * diff.t());
        }

        // Write back to dynamic output (callers may use dynamic arma::vec/mat)
        x = arma::vec(x_combined.memptr(), static_cast<arma::uword>(kCommonStateDim));
        P = arma::mat(P_combined.memptr(),
                      static_cast<arma::uword>(kCommonStateDim),
                      static_cast<arma::uword>(kCommonStateDim));
    }

    // Get current model probabilities
    arma::vec::fixed<kNumModels> getModelProbabilities() const {
        return modelProbs;
    }

    // Dummy f(), F(), Q() for trait compatibility
    // IMM itself doesn't have f/F; those are delegated to sub-models
    CommonStateVec f(const CommonStateVec& x, double /*dt*/) const {
        return x;  // No-op; filter calls sub-models directly
    }

    CommonStateMat F(const CommonStateVec& /*x*/, double /*dt*/) const {
        CommonStateMat result;
        result.eye();
        return result;
    }

    void cacheState(const CommonStateVec& /*x*/) {}

    CommonStateMat Q(double /*dt*/) const {
        CommonStateMat result;
        result.zeros();
        return result;
    }
};

// Mark IMM as IMM in type traits
template <typename... Models>
struct is_imm<IMM<Models...>> : std::true_type {};

// state_traits specialization for IMM
// Since IMM's kStateDim depends on template parameters, we use a helper struct
// that can be computed at runtime, and we provide specializations for common cases.

// Generic specialization for any IMM<Models...>
// Uses a static method to compute the common state dimension
template <typename... Models>
struct state_traits<IMM<Models...>> {
    // Compute common state dimension at runtime
    static int computeCommonStateDim() {
        return IMM<Models...>::kCommonStateDim;
    }

    // kStateDim equals the common (maximum) state dimension across all sub-models
    enum { kStateDim = IMM<Models...>::kCommonStateDim };
    enum { kIsCartesianVelocity = 1 };  // true
    enum { kIsAngleSpace = 0 };  // false

    static std::array<arma::uword, 3> positionIndices() {
        return {{0, 1, 2}};
    }

    static arma::vec3 velocity(const arma::vec& x) {
        if (x.n_rows >= 6) {
            return x.subvec(3, 5);
        }
        return arma::vec3(arma::fill::zeros);
    }

    static arma::mat velocityJacobian(const arma::vec& x) {
        arma::mat J = arma::zeros(3, x.n_rows);
        if (x.n_rows >= 6) {
            J(0, 3) = 1.0;
            J(1, 4) = 1.0;
            J(2, 5) = 1.0;
        }
        return J;
    }

    static std::vector<arma::uword> angularStateIndices() {
        return {};
    }
};

}  // namespace stt

#endif  // STT_MODELS_MOTION_IMM_HPP

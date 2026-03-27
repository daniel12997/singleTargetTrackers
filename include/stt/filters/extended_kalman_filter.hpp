#ifndef STT_FILTERS_EXTENDED_KALMAN_FILTER_HPP
#define STT_FILTERS_EXTENDED_KALMAN_FILTER_HPP

// Extended Kalman Filter (spec:L220-222).
//
// First-order linearization via Jacobians. Measurement models provide
// analytic H(x, platform). Motion models provide f(x, dt) and F(x, dt).
// Joseph form covariance update (spec:L805).
// Innovation angle wrapping (spec:L725).
//
// All workspace matrices are pre-allocated as fixed-size members — zero heap
// allocation on the predict/update hot path.
//
// References:
//   Bar-Shalom, Li & Kirubarajan (2001) (spec:L1054)

#include <stt/filters/filter_base.hpp>
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/platform/covariance_platform.hpp>
#include <stt/utils/angle_wrap.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#include <armadillo>
#pragma GCC diagnostic pop

#include <type_traits>

namespace stt {

// Inherits from MotionModel to surface motion model params at top level (spec:L127).
template <typename MotionModel>
struct EKFParams : public MotionModel {
    double refLat = 0.0;
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;
    arma::mat initialSensorCov = arma::eye(3, 3) * 100.0;  // For AugmentedState (spec:L185)

    // PDAF wrapper fields (spec:L392-429)
    double detectionProbability = 0.9;  // P_D
    double clutterDensity = 1e-6;       // lambda_c
    double pdaGateThreshold = 9.21;     // chi-squared gate threshold

    // OOSM wrapper fields (spec:L431-454)
    double maxLag = 5.0;           // Maximum OOSM delay in seconds
    arma::uword historyDepth = 50; // Number of stored prediction steps
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class EKF
    : public FilterBase<EKF<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    static_assert(!is_considered_state<PlatformPolicy>::value,
        "ConsideredState is only valid with SchmidtKF (spec:L329)");

    using Base = FilterBase<EKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

    // OOSM wrapper is a friend for accessing protected members
    template <typename>
    friend class OOSM;

    // Pre-allocated workspace — zero heap allocation on hot path
    StateMat<Base::N> F_ws_;
    StateMat<Base::N> Q_ws_;
    ObsMat<Base::Nz, Base::N> H_ws_;
    GainMat<Base::N, Base::Nz> K_ws_;
    StateMat<Base::N> P_temp_ws_;
    MeasMat<Base::Nz> S_ws_;
    MeasVec<Base::Nz> z_pred_ws_;

public:
    explicit EKF(const EKFParams<MotionModel>& params) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);
        initialSensorCov_ = params.initialSensorCov;
        Base::enableSmoothing_ = params.enableSmoothing;
    }

    // Override setState to handle AugmentedState initialization
    void setState(const arma::vec& x, const arma::mat& P) {
        setStateImpl(x, P, is_augmented_state<PlatformPolicy>{});
    }

private:
    arma::mat initialSensorCov_;
    bool sensorInitialized_ = false;

    // Helper: setState for non-AugmentedState (standard behavior)
    void setStateImpl(const arma::vec& x, const arma::mat& P, std::false_type) {
        Base::x_ = x;
        Base::P_ = P;
        Base::enforceSymmetry(Base::P_);
        Base::initialized_ = true;
        // For IMM motion models, distribute common state to sub-models
        Base::initSubModelsIfIMM(x, P, is_imm<MotionModel>{});
    }

    // Helper: setState for AugmentedState (builds augmented state)
    void setStateImpl(const arma::vec& x, const arma::mat& P, std::true_type) {
        const int augDim = PlatformPolicy::kAugDim;
        const int targetDim = Base::kStateDim;
        const int totalDim = targetDim + augDim;

        if (initialSensorCov_.n_rows != static_cast<arma::uword>(augDim) ||
            initialSensorCov_.n_cols != static_cast<arma::uword>(augDim)) {
            throw std::invalid_argument("initialSensorCov must match AugmentedState dimension");
        }

        // Build augmented state: [target_state; sensor_state=zeros]
        Base::x_.zeros();
        Base::x_.subvec(0, static_cast<arma::uword>(targetDim) - 1) = x;

        // Build augmented covariance
        Base::P_.zeros();
        Base::P_.submat(0, 0,
                        static_cast<arma::uword>(targetDim) - 1,
                        static_cast<arma::uword>(targetDim) - 1) = P;
        Base::P_.submat(static_cast<arma::uword>(targetDim),
                        static_cast<arma::uword>(targetDim),
                        static_cast<arma::uword>(totalDim) - 1,
                        static_cast<arma::uword>(totalDim) - 1) = initialSensorCov_;

        Base::enforceSymmetry(Base::P_);
        Base::initialized_ = true;
    }

    template <typename Platform>
    void predictImpl(double dt, const Platform& platform) {
        predictImpl_AugmentedState(dt, platform, is_augmented_state<PlatformPolicy>{});
    }

    // Standard predict (non-AugmentedState): dispatch on IMM first, then kIsAngleSpace
    template <typename Platform>
    void predictImpl_AugmentedState(double dt, const Platform& platform, std::false_type) {
        predictImpl_IMM(dt, platform, typename is_imm<MotionModel>::type{});
    }

    // IMM predict path (spec:L613-615)
    template <typename Platform>
    void predictImpl_IMM(double dt, const Platform& /*platform*/, std::true_type) {
        StateVec<Base::N> x_pre = Base::x_;
        StateMat<Base::N> P_pre = Base::P_;

        Base::motionModel_.interact(Base::x_, Base::P_);
        Base::motionModel_.predictSubModels(dt);
        const arma::uword nModels = static_cast<arma::uword>(
            std::remove_reference<decltype(Base::motionModel_)>::type::kNumModels);
        Base::x_.zeros();
        Base::P_.zeros();
        for (arma::uword j = 0; j < nModels; ++j) {
            Base::x_ += Base::motionModel_.modelProbs(j) * Base::motionModel_.subModelStates[j];
            Base::P_ += Base::motionModel_.modelProbs(j) * Base::motionModel_.subModelCovs[j];
        }
        Base::enforceSymmetry(Base::P_);

        // IMM has no single Jacobian — store with identity as placeholder
        Base::storePredictPoint(x_pre, P_pre, Base::I_N_, true);
    }

    // Non-IMM predict path: dispatch on kIsAngleSpace
    template <typename Platform>
    void predictImpl_IMM(double dt, const Platform& platform, std::false_type) {
        predictImpl_AngleSpace(dt, platform,
            std::integral_constant<bool, state_traits<MotionModel>::kIsAngleSpace>{});
    }

    // AngleSpaceState predict: use 3-arg f/F with provided platform (spec:L96)
    template <typename Platform>
    void predictImpl_AngleSpace(double dt, const Platform& platform, std::true_type) {
        StateVec<Base::N> x_pre = Base::x_;
        StateMat<Base::N> P_pre = Base::P_;

        Base::motionModel_.cacheState(Base::x_);
        F_ws_ = Base::motionModel_.F(Base::x_, dt, platform);
        StateVec<Base::N> x_new = Base::motionModel_.f(Base::x_, dt, platform);
        Q_ws_ = Base::motionModel_.Q(dt);
        Base::P_ = F_ws_ * Base::P_ * F_ws_.t() + Q_ws_;
        Base::x_ = x_new;
        Base::enforceSymmetry(Base::P_);

        Base::storePredictPoint(x_pre, P_pre, F_ws_, true);
    }

    // Cartesian-state predict: platform not needed for predict
    template <typename Platform>
    void predictImpl_AngleSpace(double dt, const Platform& /*platform*/, std::false_type) {
        StateVec<Base::N> x_pre = Base::x_;
        StateMat<Base::N> P_pre = Base::P_;

        F_ws_ = Base::motionModel_.F(Base::x_, dt);
        Q_ws_ = Base::motionModel_.Q(dt);
        Base::x_ = Base::motionModel_.f(Base::x_, dt);
        Base::P_ = F_ws_ * Base::P_ * F_ws_.t() + Q_ws_;
        Base::enforceSymmetry(Base::P_);

        Base::storePredictPoint(x_pre, P_pre, F_ws_, true);
    }

    // Augmented predict (propagates sensor state as identity transition)
    template <typename Platform>
    void predictImpl_AugmentedState(double dt, const Platform& /*platform*/, std::true_type) {
        StateVec<Base::N> x_pre = Base::x_;
        StateMat<Base::N> P_pre = Base::P_;

        const arma::uword augDim = static_cast<arma::uword>(PlatformPolicy::kAugDim);
        const arma::uword targetDim = static_cast<arma::uword>(Base::kStateDim);

        // Extract target-only state (fixed subvec)
        StateVec<Base::N_target> x_target = Base::x_.subvec(0, targetDim - 1);

        // Propagate target state using target-dim F, Q, f
        StateMat<Base::N_target> F_target =
            Base::motionModel_.F(x_target, dt);
        StateMat<Base::N_target> Q_target =
            Base::motionModel_.Q(dt);
        StateVec<Base::N_target> x_target_pred =
            Base::motionModel_.f(x_target, dt);

        // Build full augmented Jacobian: block diagonal [F_target, I_aug]
        F_ws_.zeros();
        F_ws_.submat(0, 0, targetDim - 1, targetDim - 1) = F_target;
        for (arma::uword i = 0; i < augDim; ++i) {
            F_ws_(targetDim + i, targetDim + i) = 1.0;
        }

        // Build augmented process noise: block diagonal [Q_target, 0]
        Q_ws_.zeros();
        Q_ws_.submat(0, 0, targetDim - 1, targetDim - 1) = Q_target;

        // Update state: target part propagated, sensor unchanged
        Base::x_.subvec(0, targetDim - 1) = x_target_pred;
        Base::P_ = F_ws_ * Base::P_ * F_ws_.t() + Q_ws_;
        Base::enforceSymmetry(Base::P_);

        Base::storePredictPoint(x_pre, P_pre, F_ws_, true);
    }

    template <typename Platform>
    void updateImpl(const MeasVec<Base::Nz>& z, const MeasMat<Base::Nz>& R,
                    const Platform& platform) {
        updateImpl_AugmentedState(z, R, platform, is_augmented_state<PlatformPolicy>{});
    }

    // Standard update (non-AugmentedState): dispatch on IMM first
    template <typename Platform>
    void updateImpl_AugmentedState(const MeasVec<Base::Nz>& z, const MeasMat<Base::Nz>& R,
                                   const Platform& platform, std::false_type) {
        updateImpl_IMM(z, R, platform, typename is_imm<MotionModel>::type{});
    }

    // IMM update path (spec:L617-621)
    template <typename Platform>
    void updateImpl_IMM(const MeasVec<Base::Nz>& z, const MeasMat<Base::Nz>& R,
                        const Platform& platform, std::true_type) {
        Base::motionModel_.updateSubModels(z, R, Base::measModel_, platform);
        Base::motionModel_.updateModelProbs();
        Base::motionModel_.combine(Base::x_, Base::P_);
        Base::enforceSymmetry(Base::P_);

        // Probability-weighted combined innovation for diagnostics
        const arma::uword kNumModels = static_cast<arma::uword>(
            std::remove_reference<decltype(Base::motionModel_)>::type::kNumModels);
        arma::vec probs = Base::motionModel_.getModelProbabilities();
        Base::innovation_.zeros();
        for (arma::uword j = 0; j < kNumModels; ++j) {
            Base::innovation_ += probs(j) * Base::motionModel_.subModelInnovations[j];
        }
        Base::S_ = Base::motionModel_.subModelInnovationCovs[0];

        Base::storeUpdatePoint();
    }

    // Non-IMM, non-AugmentedState update path: handles MeasNoiseProp
    template <typename Platform>
    void updateImpl_IMM(const MeasVec<Base::Nz>& z, const MeasMat<Base::Nz>& R,
                        const Platform& platform, std::false_type) {
        // For AngleSpaceState models, cache the platform
        cachePlatformIfAngleSpace(platform,
            std::integral_constant<bool, state_traits<MotionModel>::kIsAngleSpace>{});
        updateImpl_NonAugmented(z, R, platform);
    }

    // Cache platform in motion model for AngleSpace models (spec:L96)
    template <typename Platform>
    void cachePlatformIfAngleSpace(const Platform& platform, std::true_type) {
        Base::motionModel_.cachePlatform(platform);
    }

    template <typename Platform>
    void cachePlatformIfAngleSpace(const Platform& /*platform*/, std::false_type) {}

    // Standard EKF update (non-IMM, non-AugmentedState)
    template <typename Platform>
    void updateImpl_NonAugmented(const MeasVec<Base::Nz>& z, const MeasMat<Base::Nz>& R,
                                  const Platform& platform) {
        // Compute R_effective for MeasNoiseProp (spec:L59)
        MeasMat<Base::Nz> R_eff = computeREffective(R, platform);

        H_ws_ = Base::measModel_.template H<MotionModel>(Base::x_, platform);
        z_pred_ws_ = Base::measModel_.template h<MotionModel>(Base::x_, platform);

        Base::innovation_ = z - z_pred_ws_;
        Base::wrapInnovation(Base::innovation_, z, z_pred_ws_);

        S_ws_ = H_ws_ * Base::P_ * H_ws_.t() + R_eff;
        Base::S_ = S_ws_;

        K_ws_ = arma::solve(S_ws_, H_ws_ * Base::P_).t();

        Base::x_ += K_ws_ * Base::innovation_;

        P_temp_ws_ = Base::I_N_ - K_ws_ * H_ws_;
        Base::P_ = P_temp_ws_ * Base::P_ * P_temp_ws_.t() + K_ws_ * R_eff * K_ws_.t();
        Base::enforceSymmetry(Base::P_);

        Base::storeUpdatePoint();
    }

    // Augmented update: uses full H matrix including sensor columns
    template <typename Platform>
    void updateImpl_AugmentedState(const MeasVec<Base::Nz>& z, const MeasMat<Base::Nz>& R,
                                   const Platform& platform, std::true_type) {
        const arma::uword targetDim = static_cast<arma::uword>(Base::kStateDim);

        // On first update, initialize sensor state with platform position (spec:L185)
        if (!sensorInitialized_) {
            Base::x_.subvec(targetDim, targetDim + 2) = platform.position;
            sensorInitialized_ = true;
        }

        // Extract target-only state for measurement function
        StateVec<Base::N_target> x_target = Base::x_.subvec(0, targetDim - 1);

        // Compute H_target (Nz × N_target) and Jp (Nz × augDim)
        auto H_target = Base::measModel_.template H<MotionModel>(x_target, platform);
        z_pred_ws_ = Base::measModel_.template h<MotionModel>(x_target, platform);
        arma::mat Jp = Base::measModel_.template Jp<MotionModel>(x_target, platform);

        // Build augmented H matrix [H_target | -Jp] stored in H_ws_
        H_ws_.zeros();
        H_ws_.submat(0, 0, Base::Nz - 1, targetDim - 1) = H_target;
        H_ws_.submat(0, targetDim, Base::Nz - 1, Base::N - 1) = -Jp;

        // Compute R_effective for MeasNoiseProp
        MeasMat<Base::Nz> R_eff = computeREffectiveAugmented(R, platform, x_target);

        Base::innovation_ = z - z_pred_ws_;
        Base::wrapInnovation(Base::innovation_, z, z_pred_ws_);

        S_ws_ = H_ws_ * Base::P_ * H_ws_.t() + R_eff;
        Base::S_ = S_ws_;

        K_ws_ = arma::solve(S_ws_, H_ws_ * Base::P_).t();

        Base::x_ += K_ws_ * Base::innovation_;

        P_temp_ws_ = Base::I_N_ - K_ws_ * H_ws_;
        Base::P_ = P_temp_ws_ * Base::P_ * P_temp_ws_.t() + K_ws_ * R_eff * K_ws_.t();
        Base::enforceSymmetry(Base::P_);

        Base::storeUpdatePoint();
    }

    // Helper: compute R_effective = R for non-CovariancePlatform
    template <typename Platform>
    MeasMat<Base::Nz> computeREffective(const MeasMat<Base::Nz>& R,
                                         const Platform& /*platform*/) {
        return R;
    }

    // Specialization for CovariancePlatform<MeasNoiseProp>
    MeasMat<Base::Nz> computeREffective(const MeasMat<Base::Nz>& R,
                                         const CovariancePlatform<MeasNoiseProp>& platform) {
        arma::mat Jp = Base::measModel_.template Jp<MotionModel>(Base::x_, platform);
        MeasMat<Base::Nz> result = R + Jp * platform.covariance * Jp.t();
        return result;
    }

    // Helper: compute R_effective for AugmentedState case (non-CovariancePlatform)
    template <typename Platform>
    MeasMat<Base::Nz> computeREffectiveAugmented(const MeasMat<Base::Nz>& R,
                                                   const Platform& /*platform*/,
                                                   const StateVec<Base::N_target>& /*x_target*/) {
        return R;
    }

    // Specialization for CovariancePlatform<MeasNoiseProp> with AugmentedState
    MeasMat<Base::Nz> computeREffectiveAugmented(
        const MeasMat<Base::Nz>& R,
        const CovariancePlatform<MeasNoiseProp>& platform,
        const StateVec<Base::N_target>& x_target) {
        arma::mat Jp = Base::measModel_.template Jp<MotionModel>(x_target, platform);
        MeasMat<Base::Nz> result = R + Jp * platform.covariance * Jp.t();
        return result;
    }

    // Specialization for CovariancePlatform<AugmentedState<M>>
    template <int M>
    MeasMat<Base::Nz> computeREffectiveAugmented(
        const MeasMat<Base::Nz>& R,
        const CovariancePlatform<AugmentedState<M>>& platform,
        const StateVec<Base::N_target>& x_target) {
        if (platform.covariance.n_rows == 3 && platform.covariance.n_cols == 3) {
            arma::mat Jp = Base::measModel_.template Jp<MotionModel>(x_target, platform);
            MeasMat<Base::Nz> result = R + Jp * platform.covariance * Jp.t();
            return result;
        }
        return R;
    }
};

}  // namespace stt

#endif  // STT_FILTERS_EXTENDED_KALMAN_FILTER_HPP

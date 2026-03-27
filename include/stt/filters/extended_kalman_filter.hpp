#ifndef STT_FILTERS_EXTENDED_KALMAN_FILTER_HPP
#define STT_FILTERS_EXTENDED_KALMAN_FILTER_HPP

// Extended Kalman Filter (spec:L220-222).
//
// First-order linearization via Jacobians. Measurement models provide
// analytic H(x, platform). Motion models provide f(x, dt) and F(x, dt).
// Joseph form covariance update (spec:L805).
// Innovation angle wrapping (spec:L725).
//
// References:
//   Bar-Shalom, Li & Kirubarajan (2001) (spec:L1054)

#include <stt/filters/filter_base.hpp>
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/platform/covariance_platform.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>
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

public:
    explicit EKF(const EKFParams<MotionModel>& params) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);
        initialSensorCov_ = params.initialSensorCov;
        enableSmoothing_ = params.enableSmoothing;
    }

    // Override setState to handle AugmentedState initialization
    void setState(const arma::vec& x, const arma::mat& P) {
        setStateImpl(x, P, is_augmented_state<PlatformPolicy>{});
    }

private:
    arma::mat initialSensorCov_;
    bool sensorInitialized_ = false;
    bool enableSmoothing_ = false;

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

        if (initialSensorCov_.n_rows != augDim || initialSensorCov_.n_cols != augDim) {
            throw std::invalid_argument("initialSensorCov must match AugmentedState dimension");
        }

        // Build augmented state: [target_state; sensor_state]
        Base::x_ = arma::join_vert(x, arma::zeros(augDim));

        // Build augmented covariance
        Base::P_ = arma::zeros(totalDim, totalDim);
        Base::P_.submat(0, 0, targetDim - 1, targetDim - 1) = P;
        Base::P_.submat(targetDim, targetDim, totalDim - 1, totalDim - 1) = initialSensorCov_;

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
    // 1. interact() — mix sub-model states
    // 2. predictSubModels() — propagate each sub-model with its own f/F/Q
    // combine() is NOT called here; it runs only after update() (spec:L623)
    template <typename Platform>
    void predictImpl_IMM(double dt, const Platform& /*platform*/, std::true_type) {
        // Store pre-predict state for smoothing
        arma::vec x_filtered_prev = Base::x_;
        arma::mat P_filtered_prev = Base::P_;

        Base::motionModel_.interact(Base::x_, Base::P_);
        Base::motionModel_.predictSubModels(dt);
        // Probability-weighted mean (not full combine — no spread-of-means)
        const arma::uword nModels = static_cast<arma::uword>(
            std::remove_reference<decltype(Base::motionModel_)>::type::kNumModels);
        Base::x_.zeros();
        Base::P_.zeros();
        for (arma::uword j = 0; j < nModels; ++j) {
            Base::x_ += Base::motionModel_.modelProbs(j) * Base::motionModel_.subModelStates[j];
            Base::P_ += Base::motionModel_.modelProbs(j) * Base::motionModel_.subModelCovs[j];
        }
        Base::enforceSymmetry(Base::P_);

        // Store track point for smoothing (IMM path - just store state/cov without Jacobian)
        if (enableSmoothing_) {
            TrackPoint pt;
            pt.timestamp = 0.0;
            pt.x_filtered = x_filtered_prev;
            pt.P_filtered = P_filtered_prev;
            pt.x_predicted = Base::x_;
            pt.P_predicted = Base::P_;
            // IMM combined path doesn't have a single Jacobian; skip F storage
            this->history_.push_back(pt);
        }
    }

    // Non-IMM predict path: dispatch on kIsAngleSpace
    template <typename Platform>
    void predictImpl_IMM(double dt, const Platform& platform, std::false_type) {
        predictImpl_AngleSpace(dt, platform,
            std::integral_constant<bool, state_traits<MotionModel>::kIsAngleSpace>{});
    }

    // AngleSpaceState predict: use 3-arg f/F with provided platform (spec:L96)
    // The provided platform is forwarded so that the motion model can transform
    // the state using the correct reference frame at this predict step.
    template <typename Platform>
    void predictImpl_AngleSpace(double dt, const Platform& platform, std::true_type) {
        // Store pre-predict state for smoothing
        arma::vec x_filtered_prev = Base::x_;
        arma::mat P_filtered_prev = Base::P_;

        Base::motionModel_.cacheState(Base::x_);
        arma::mat Fmat = Base::motionModel_.F(Base::x_, dt, platform);  // Jacobian at pre-predict state
        arma::vec x_new = Base::motionModel_.f(Base::x_, dt, platform); // propagate, caches predicted Cartesian
        arma::mat Qmat = Base::motionModel_.Q(dt);  // now uses current predicted Cartesian
        Base::P_ = Fmat * Base::P_ * Fmat.t() + Qmat;
        Base::x_ = x_new;
        Base::enforceSymmetry(Base::P_);

        // Store track point for smoothing
        if (enableSmoothing_) {
            TrackPoint pt;
            pt.timestamp = 0.0;
            pt.x_filtered = x_filtered_prev;
            pt.P_filtered = P_filtered_prev;
            pt.x_predicted = Base::x_;
            pt.P_predicted = Base::P_;
            pt.F = Fmat;
            pt.hasJacobian = true;
            this->history_.push_back(pt);
        }
    }

    // Cartesian-state predict: platform not needed for predict
    template <typename Platform>
    void predictImpl_AngleSpace(double dt, const Platform& /*platform*/, std::false_type) {
        // Store pre-predict state for smoothing (spec:L462-470)
        arma::vec x_filtered_prev = Base::x_;
        arma::mat P_filtered_prev = Base::P_;

        arma::mat Fmat = Base::motionModel_.F(Base::x_, dt);
        arma::mat Qmat = Base::motionModel_.Q(dt);
        Base::x_ = Base::motionModel_.f(Base::x_, dt);
        Base::P_ = Fmat * Base::P_ * Fmat.t() + Qmat;
        Base::enforceSymmetry(Base::P_);

        if (enableSmoothing_) {
            TrackPoint pt;
            pt.timestamp = 0.0;
            pt.x_filtered = x_filtered_prev;
            pt.P_filtered = P_filtered_prev;
            pt.x_predicted = Base::x_;
            pt.P_predicted = Base::P_;
            pt.F = Fmat;
            pt.hasJacobian = true;
            this->history_.push_back(pt);
        }
    }

    // Augmented predict (propagates sensor state as identity transition)
    template <typename Platform>
    void predictImpl_AugmentedState(double dt, const Platform& /*platform*/, std::true_type) {
        // Store pre-predict state for smoothing
        arma::vec x_filtered_prev = Base::x_;
        arma::mat P_filtered_prev = Base::P_;

        const int augDim = PlatformPolicy::kAugDim;
        const int targetDim = Base::kStateDim;

        // Extract target-only state and covariance
        arma::vec x_target = Base::x_.subvec(0, targetDim - 1);
        arma::mat P_target = Base::P_.submat(0, 0, targetDim - 1, targetDim - 1);
        arma::mat P_cross = Base::P_.submat(0, targetDim, targetDim - 1, targetDim + augDim - 1);
        arma::mat P_sensor = Base::P_.submat(targetDim, targetDim, targetDim + augDim - 1, targetDim + augDim - 1);

        // Propagate target state and covariance
        arma::mat Fmat = Base::motionModel_.F(x_target, dt);
        arma::mat Qmat = Base::motionModel_.Q(dt);
        arma::vec x_target_pred = Base::motionModel_.f(x_target, dt);
        arma::mat P_target_pred = Fmat * P_target * Fmat.t() + Qmat;

        // Propagate cross-covariance: P_cross_pred = F * P_cross (sensor is constant)
        arma::mat P_cross_pred = Fmat * P_cross;

        // Sensor state remains constant (identity transition)
        arma::vec x_sensor = Base::x_.subvec(targetDim, targetDim + augDim - 1);

        // Rebuild augmented state and covariance
        Base::x_ = arma::join_vert(x_target_pred, x_sensor);
        Base::P_.submat(0, 0, targetDim - 1, targetDim - 1) = P_target_pred;
        Base::P_.submat(0, targetDim, targetDim - 1, targetDim + augDim - 1) = P_cross_pred;
        Base::P_.submat(targetDim, 0, targetDim + augDim - 1, targetDim - 1) = P_cross_pred.t();
        Base::P_.submat(targetDim, targetDim, targetDim + augDim - 1, targetDim + augDim - 1) = P_sensor;

        Base::enforceSymmetry(Base::P_);

        // Store track point for smoothing (store full Jacobian for target-only block)
        if (enableSmoothing_) {
            // Build full Jacobian for augmented state: block diagonal [F, I]
            arma::mat F_aug = arma::zeros(targetDim + augDim, targetDim + augDim);
            F_aug.submat(0, 0, targetDim - 1, targetDim - 1) = Fmat;
            F_aug.submat(targetDim, targetDim, targetDim + augDim - 1, targetDim + augDim - 1) =
                arma::eye(augDim, augDim);
            TrackPoint pt;
            pt.timestamp = 0.0;
            pt.x_filtered = x_filtered_prev;
            pt.P_filtered = P_filtered_prev;
            pt.x_predicted = Base::x_;
            pt.P_predicted = Base::P_;
            pt.F = F_aug;
            pt.hasJacobian = true;
            this->history_.push_back(pt);
        }
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        updateImpl_AugmentedState(z, R, platform, is_augmented_state<PlatformPolicy>{});
    }

    // Standard update (non-AugmentedState): dispatch on IMM first
    template <typename Platform>
    void updateImpl_AugmentedState(const arma::vec& z, const arma::mat& R,
                                   const Platform& platform, std::false_type) {
        updateImpl_IMM(z, R, platform, typename is_imm<MotionModel>::type{});
    }

    // IMM update path (spec:L617-621)
    // 1. updateSubModels() — EKF update for each sub-model
    // 2. updateModelProbs() — Bayesian weight update from likelihoods
    // 3. combine() — merge into common state/cov; store combined innovation
    template <typename Platform>
    void updateImpl_IMM(const arma::vec& z, const arma::mat& R,
                        const Platform& platform, std::true_type) {
        Base::motionModel_.updateSubModels(z, R, Base::measModel_, platform);
        Base::motionModel_.updateModelProbs();
        Base::motionModel_.combine(Base::x_, Base::P_);
        Base::enforceSymmetry(Base::P_);

        // Update combined innovation for diagnostics (probability-weighted)
        const arma::uword kNumModels = static_cast<arma::uword>(
            std::remove_reference<decltype(Base::motionModel_)>::type::kNumModels);
        arma::vec probs = Base::motionModel_.getModelProbabilities();
        Base::innovation_.zeros(z.n_rows);
        for (arma::uword j = 0; j < kNumModels; ++j) {
            Base::innovation_ += probs(j) * Base::motionModel_.subModelInnovations[j];
        }
        // Combined S: use first sub-model's S as representative (or leave from last update)
        Base::S_ = Base::motionModel_.subModelInnovationCovs[0];
    }

    // Non-IMM, non-AugmentedState update path: handles MeasNoiseProp
    template <typename Platform>
    void updateImpl_IMM(const arma::vec& z, const arma::mat& R,
                        const Platform& platform, std::false_type) {
        // For AngleSpaceState models, cache the platform so predict(dt) can use it
        cachePlatformIfAngleSpace(platform,
            std::integral_constant<bool, state_traits<MotionModel>::kIsAngleSpace>{});
        updateImpl_NonAugmented(z, R, platform);
    }

    // Cache platform in motion model for AngleSpace models (spec:L96)
    template <typename Platform>
    void cachePlatformIfAngleSpace(const Platform& platform, std::true_type) {
        Base::motionModel_.cachePlatform(platform);
    }

    // No-op for non-AngleSpace models
    template <typename Platform>
    void cachePlatformIfAngleSpace(const Platform& /*platform*/, std::false_type) {}

    // Standard EKF update (non-IMM, non-AugmentedState): handles MeasNoiseProp
    template <typename Platform>
    void updateImpl_NonAugmented(const arma::vec& z, const arma::mat& R,
                                  const Platform& platform) {
        // Compute R_effective: R + Jp * Cp * Jp^T for MeasNoiseProp (spec:L59)
        arma::mat R_effective = computeREffective(z, R, platform);

        // Pass MotionModel as template arg to measurement model (spec:L636-638)
        arma::mat H = Base::measModel_.template H<MotionModel>(Base::x_, platform);
        arma::vec z_pred = Base::measModel_.template h<MotionModel>(Base::x_, platform);

        // Innovation with angle wrapping (spec:L725)
        Base::innovation_ = z - z_pred;
        auto isAngle = Base::measModel_.isAngularComponent();
        for (size_t i = 0; i < isAngle.size(); ++i) {
            if (isAngle[i]) {
                Base::innovation_(static_cast<arma::uword>(i)) =
                    AngleWrap<double>(z(static_cast<arma::uword>(i))) -
                    AngleWrap<double>(z_pred(static_cast<arma::uword>(i)));
            }
        }

        // Innovation covariance with R_effective
        Base::S_ = H * Base::P_ * H.t() + R_effective;

        // Kalman gain
        arma::mat K = arma::solve(Base::S_, H * Base::P_).t();

        // State update
        Base::x_ = Base::x_ + K * Base::innovation_;

        // Joseph form covariance update (spec:L805)
        const arma::uword n = Base::x_.n_rows;
        arma::mat I = arma::eye(n, n);
        arma::mat IKH = I - K * H;
        Base::P_ = IKH * Base::P_ * IKH.t() + K * R_effective * K.t();
        Base::enforceSymmetry(Base::P_);

        // Update last stored track point with filtered estimate (spec:L462-470)
        if (enableSmoothing_ && !this->history_.empty()) {
            this->history_.points.back().x_filtered = Base::x_;
            this->history_.points.back().P_filtered = Base::P_;
        }
    }

    // Augmented update: uses full H matrix including sensor columns
    template <typename Platform>
    void updateImpl_AugmentedState(const arma::vec& z, const arma::mat& R,
                                   const Platform& platform, std::true_type) {
        const int targetDim = Base::kStateDim;

        // On first update, initialize sensor state with platform position (spec:L185)
        if (!sensorInitialized_) {
            const arma::uword sensorStart = static_cast<arma::uword>(targetDim);
            // Copy platform position into sensor state
            Base::x_.subvec(sensorStart, sensorStart + 2) = platform.position;
            sensorInitialized_ = true;
        }

        // Extract target-only state for measurement function
        arma::vec x_target = Base::x_.subvec(0, targetDim - 1);

        // Compute H matrix (target-only, since measurement depends only on target)
        arma::mat H_target = Base::measModel_.template H<MotionModel>(x_target, platform);
        arma::vec z_pred = Base::measModel_.template h<MotionModel>(x_target, platform);

        // Build augmented H matrix [H_target | -Jp] (sensor columns filled with -Jp)
        arma::mat Jp = Base::measModel_.template Jp<MotionModel>(x_target, platform);
        arma::mat H = arma::join_horiz(H_target, -Jp);

        // Compute R_effective for MeasNoiseProp
        arma::mat R_effective = computeREffectiveAugmented(z, R, platform, x_target);

        // Innovation with angle wrapping
        Base::innovation_ = z - z_pred;
        auto isAngle = Base::measModel_.isAngularComponent();
        for (size_t i = 0; i < isAngle.size(); ++i) {
            if (isAngle[i]) {
                Base::innovation_(static_cast<arma::uword>(i)) =
                    AngleWrap<double>(z(static_cast<arma::uword>(i))) -
                    AngleWrap<double>(z_pred(static_cast<arma::uword>(i)));
            }
        }

        // Innovation covariance with augmented H
        Base::S_ = H * Base::P_ * H.t() + R_effective;

        // Kalman gain
        arma::mat K = arma::solve(Base::S_, H * Base::P_).t();

        // State update
        Base::x_ = Base::x_ + K * Base::innovation_;

        // Joseph form covariance update
        const arma::uword n = Base::x_.n_rows;
        arma::mat I = arma::eye(n, n);
        arma::mat IKH = I - K * H;
        Base::P_ = IKH * Base::P_ * IKH.t() + K * R_effective * K.t();
        Base::enforceSymmetry(Base::P_);
    }

    // Helper: compute R_effective = R + Jp * Cp * Jp^T for MeasNoiseProp (spec:L59)
    template <typename Platform>
    arma::mat computeREffective(const arma::vec& /*z*/, const arma::mat& R, const Platform& /*platform*/) {
        // For non-CovariancePlatform, return R unchanged
        return R;
    }

    // Specialization for CovariancePlatform<MeasNoiseProp>
    arma::mat computeREffective(const arma::vec& /*z*/, const arma::mat& R,
                                const CovariancePlatform<MeasNoiseProp>& platform) {
        arma::mat Jp = Base::measModel_.template Jp<MotionModel>(Base::x_, platform);
        return R + Jp * platform.covariance * Jp.t();
    }

    // Helper: compute R_effective for AugmentedState case
    template <typename Platform>
    arma::mat computeREffectiveAugmented(const arma::vec& /*z*/, const arma::mat& R,
                                          const Platform& /*platform*/, const arma::vec& /*x_target*/) {
        // For non-CovariancePlatform, return R unchanged
        return R;
    }

    // Specialization for CovariancePlatform<MeasNoiseProp> with AugmentedState
    template <int N>
    arma::mat computeREffectiveAugmented(const arma::vec& /*z*/, const arma::mat& R,
                                          const CovariancePlatform<MeasNoiseProp>& platform,
                                          const arma::vec& x_target) {
        arma::mat Jp = Base::measModel_.template Jp<MotionModel>(x_target, platform);
        return R + Jp * platform.covariance * Jp.t();
    }

    // Specialization for CovariancePlatform<AugmentedState<N>>
    template <int N>
    arma::mat computeREffectiveAugmented(const arma::vec& /*z*/, const arma::mat& R,
                                          const CovariancePlatform<AugmentedState<N>>& platform,
                                          const arma::vec& x_target) {
        // For AugmentedState platform, include platform Jacobian if 3x3 covariance
        if (platform.covariance.n_rows == 3 && platform.covariance.n_cols == 3) {
            arma::mat Jp = Base::measModel_.template Jp<MotionModel>(x_target, platform);
            return R + Jp * platform.covariance * Jp.t();
        }
        return R;
    }
};

}  // namespace stt

#endif  // STT_FILTERS_EXTENDED_KALMAN_FILTER_HPP

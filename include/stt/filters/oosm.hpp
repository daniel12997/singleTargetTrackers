#ifndef STT_FILTERS_OOSM_HPP
#define STT_FILTERS_OOSM_HPP

// OOSM (Out-of-Sequence Measurement Handler) — filter wrapper for handling
// measurements that arrive out of temporal order.
//
// Wraps any Kalman-family base filter. Stores a sliding window of recent state
// predictions. When a late measurement arrives with timestamp t_late < t_current,
// applies it retroactively using the Accumulated State Densities (ASD) method.
// The measurement is incorporated into the historical state, and the correction
// is propagated forward to the current time.
//
// Params:
//   maxLag (seconds): maximum OOSM delay; measurements older than this are discarded
//   historyDepth: number of stored prediction steps; oldest entries are evicted when exceeded
//
// References:
//   Bar-Shalom & Li (1993) "Estimation with Applications to Tracking" (spec:L1053)
//   Moore & Teeter (1995) "R-D Filtering for Multi-Sensor Fusion" (spec:L1055)

#include <stt/filters/filter_base.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/state_traits.hpp>
#include <stt/platform/none_platform.hpp>
#include <armadillo>
#include <vector>
#include <iostream>
#include <type_traits>
#include <cmath>

namespace stt {

// History entry: stores state/covariance at prediction boundaries and transition info
struct OOSMHistoryEntry {
    double timestamp = 0.0;       // Time at start of this prediction step
    double timestamp_next = 0.0;  // Time at end of this prediction step
    arma::vec x_filtered;         // Filtered state at start of predict
    arma::mat P_filtered;         // Filtered covariance at start of predict
    arma::vec x_predicted;        // Predicted state at end of predict
    arma::mat P_predicted;        // Predicted covariance at end of predict
    arma::mat F;                  // Transition Jacobian at filtered state (for EKF-like filters)
    arma::mat P_cross;            // Cross-covariance P_{k+1,k} for retrodiction
};

// Helper trait for OOSM compatibility checks.
// OOSM is incompatible with PF-family filters (spec:L452).
template <typename T>
struct is_pf_family : std::false_type {};

// Forward declarations for PF-family types (defined in their own headers)
template <typename, typename, typename> class PF;
template <typename, typename, typename> class BernoulliPF;
template <typename, typename, typename> class ParticleFlowFilter;

template <typename M, typename Meas, typename P>
struct is_pf_family<PF<M, Meas, P>> : std::true_type {};

template <typename M, typename Meas, typename P>
struct is_pf_family<BernoulliPF<M, Meas, P>> : std::true_type {};

template <typename M, typename Meas, typename P>
struct is_pf_family<ParticleFlowFilter<M, Meas, P>> : std::true_type {};

// Forward declaration of primary template.
// Static asserts provide informative diagnostics for unsupported filter types.
// For valid EKF-based filters, the partial specialization below is selected.
template <typename FilterType>
class OOSM {
    static_assert(!is_pf_family<FilterType>::value,
                  "OOSM is incompatible with PF-family filters: "
                  "rolling back particle distributions is unsupported (spec:L452)");
    // Note: OOSM + IMM (e.g., OOSM<EKF<IMM<...>, ...>>) is also disallowed (spec:L452)
    // but cannot be detected here at the primary template level. The caller must
    // ensure the base filter does not use IMM as its motion model.
};

// OOSM wrapper template - specialization for EKF and other Kalman-family filters
// OOSM<BaseFilter> wraps a base filter and adds out-of-sequence measurement handling
template <typename MotionModel, typename MeasurementModel, typename PlatformPolicy>
class OOSM<EKF<MotionModel, MeasurementModel, PlatformPolicy>> {
    // OOSM + IMM is disallowed: rolling back model probabilities is unsupported (spec:L452).
    static_assert(!is_imm<MotionModel>::value,
                  "OOSM<EKF<IMM<...>, ...>> is disallowed: "
                  "rolling back IMM model probabilities is unsupported (spec:L452)");
    // OOSM + AngleSpaceState is not supported: sub-interval retrodiction requires
    // platform at t_late which is not available during propagateCorrection.
    static_assert(!state_traits<MotionModel>::kIsAngleSpace,
                  "OOSM with AngleSpaceState is not supported: "
                  "sub-interval retrodiction requires platform at t_late");
public:
    using MotionModelType = MotionModel;
    using MeasurementModelType = MeasurementModel;
    using PlatformPolicyType = PlatformPolicy;
    using BaseFilterType = EKF<MotionModel, MeasurementModel, PlatformPolicy>;

    static constexpr int kStateDim = EKF<MotionModel, MeasurementModel, PlatformPolicy>::kStateDim;
    static constexpr int kMeasDim = EKF<MotionModel, MeasurementModel, PlatformPolicy>::kMeasDim;

    // Constructor: takes EKFParams (which includes OOSM fields)
    explicit OOSM(const EKFParams<MotionModel>& params) : base_(params) {
        // Extract OOSM params from EKFParams
        maxLag_ = params.maxLag;
        historyDepth_ = params.historyDepth;
        currentTime_ = 0.0;
    }

    // Destructor
    ~OOSM() = default;

    // Move semantics
    OOSM(OOSM&&) = default;
    OOSM& operator=(OOSM&&) = default;

    // Delete copy semantics
    OOSM(const OOSM&) = delete;
    OOSM& operator=(const OOSM&) = delete;

    // Forward state management to base filter
    void setState(const arma::vec& x, const arma::mat& P) {
        base_.setState(x, P);
    }

    arma::vec getState() const {
        return base_.getState();
    }

    arma::mat getCovariance() const {
        return base_.getCovariance();
    }

    // Predict without platform: advance clock, store history, delegate to base filter
    void predict(double dt) {
        // Store pre-predict state and covariance
        OOSMHistoryEntry entry;
        entry.timestamp = currentTime_;
        entry.x_filtered = base_.getState();
        entry.P_filtered = base_.getCovariance();

        // Predict the base filter
        base_.predict(dt);

        // Store post-predict state and covariance
        entry.x_predicted = base_.getState();
        entry.P_predicted = base_.getCovariance();

        // Store transition information (Jacobian and cross-covariance)
        storeTransitionInfo(entry, entry.x_filtered, dt);

        // Advance clock and store
        currentTime_ += dt;
        entry.timestamp_next = currentTime_;
        history_.push_back(entry);

        // Evict oldest entries if history exceeds depth
        while (history_.size() > historyDepth_) {
            history_.erase(history_.begin());
        }
    }

    // Predict with platform: advance clock, store history, delegate to base filter
    template <typename Platform>
    void predict(double dt, const Platform& platform) {
        // Store pre-predict state and covariance
        OOSMHistoryEntry entry;
        entry.timestamp = currentTime_;
        entry.x_filtered = base_.getState();
        entry.P_filtered = base_.getCovariance();

        // Predict the base filter
        base_.predict(dt, platform);

        // Store post-predict state and covariance
        entry.x_predicted = base_.getState();
        entry.P_predicted = base_.getCovariance();

        // Store transition information
        storeTransitionInfo(entry, entry.x_filtered, dt);

        // Advance clock and store
        currentTime_ += dt;
        entry.timestamp_next = currentTime_;
        history_.push_back(entry);

        // Evict oldest entries if history exceeds depth
        while (history_.size() > historyDepth_) {
            history_.erase(history_.begin());
        }
    }

    // Forward update to base filter; also update most recent history entry with post-update state
    template <typename Platform>
    void update(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        base_.update(z, R, platform);
        if (!history_.empty()) {
            history_.back().x_filtered = base_.getState();
            history_.back().P_filtered = base_.getCovariance();
        }
    }

    // Forward update without platform; also update most recent history entry with post-update state
    void update(const arma::vec& z, const arma::mat& R) {
        base_.update(z, R);
        if (!history_.empty()) {
            history_.back().x_filtered = base_.getState();
            history_.back().P_filtered = base_.getCovariance();
        }
    }

    // OOSM update: apply late measurement retroactively using ASD method (spec:L438-443)
    template <typename Platform>
    void updateOOSM(const arma::vec& z_late, const arma::mat& R_late,
                    double t_late, const Platform& platform_late) {
        // Check if measurement is from the future or too old (spec:L439)
        if (t_late > currentTime_ || currentTime_ - t_late > maxLag_) {
            // Discard the measurement silently
            return;
        }

        // Find history entry at or before t_late (spec:L439)
        arma::sword history_idx = -1;
        if (!history_.empty()) {
            for (arma::sword i = static_cast<arma::sword>(history_.size()) - 1; i >= 0; --i) {
                if (history_[static_cast<arma::uword>(i)].timestamp <= t_late) {
                    history_idx = i;
                    break;
                }
            }
        }

        if (history_idx < 0) {
            // No history entry found (t_late is before all stored history)
            return;
        }

        // Sub-interval predict from history entry to exact t_late timestamp (spec:L440)
        arma::uword idx = static_cast<arma::uword>(history_idx);
        double dt_sub = t_late - history_[idx].timestamp;
        arma::vec x_at_late = history_[idx].x_filtered;
        arma::mat P_at_late = history_[idx].P_filtered;

        if (dt_sub > 1e-10) {
            // Need to predict to the exact t_late timestamp
            // Use the motion model to propagate (access through protected member)
            x_at_late = base_.motionModel_.f(x_at_late, dt_sub);
            arma::mat F_sub = base_.motionModel_.F(history_[idx].x_filtered, dt_sub);
            arma::mat Q_sub = base_.motionModel_.Q(dt_sub);
            P_at_late = F_sub * P_at_late * F_sub.t() + Q_sub;
            enforceSymmetry(P_at_late);
        }

        // Apply the measurement update to the historical state (spec:L440)
        // This is a standard Kalman update at the historical step
        // Access measurement model through the base filter (protected member)
        arma::vec z_pred = base_.measModel_.template h<MotionModel>(x_at_late, platform_late);
        arma::mat H = base_.measModel_.template H<MotionModel>(x_at_late, platform_late);

        arma::vec innovation = z_late - z_pred;
        arma::mat S = H * P_at_late * H.t() + R_late;
        arma::mat K = arma::solve(S, H * P_at_late).t();

        arma::vec dx = K * innovation;
        x_at_late += dx;

        // Joseph form covariance update (spec:L805)
        arma::mat I_KH = arma::eye(kStateDim, kStateDim) - K * H;
        P_at_late = I_KH * P_at_late * I_KH.t() + K * R_late * K.t();
        enforceSymmetry(P_at_late);

        // Propagate correction forward through all subsequent history entries (spec:L450)
        // propagateCorrection calls base_.setState(x_corrected, P_corrected) internally
        // to set the current-time state; do not overwrite it here.
        propagateCorrection(static_cast<arma::uword>(history_idx), x_at_late, P_at_late,
                            t_late);
    }

    // Forward sensor state accessors
    arma::vec getSensorState() const {
        return base_.getSensorState();
    }

    arma::mat getSensorCovariance() const {
        return base_.getSensorCovariance();
    }

    // Proxy: get track history from base filter
    TrackHistory getTrackHistory() const {
        return base_.getTrackHistory();
    }

    // Proxy: describe configuration including OOSM parameters
    std::string describeConfig() const {
        std::string desc = "OOSM<" + base_.describeConfig() + ">";
        desc += " maxLag=" + std::to_string(maxLag_);
        desc += " historyDepth=" + std::to_string(historyDepth_);
        return desc;
    }

protected:
    BaseFilterType base_;

private:
    double currentTime_ = 0.0;
    double maxLag_ = 5.0;
    arma::uword historyDepth_ = 50;
    std::vector<OOSMHistoryEntry> history_;

    // Store transition information (Jacobian and cross-covariance) for retrodiction
    void storeTransitionInfo(OOSMHistoryEntry& entry, const arma::vec& x_filtered, double dt) {
        // For EKF/IEKF/SqrtEKF/SchmidtKF, store the Jacobian at the filtered state
        // and compute cross-covariance P_{k+1,k} (spec:L448)
        entry.F = base_.motionModel_.F(x_filtered, dt);
        // Compute cross-covariance: P_{k+1,k} = F * P_{k|k}
        entry.P_cross = entry.F * entry.P_filtered;
    }

    // Propagate retroactive correction forward through history (spec:L450)
    // Multi-step cross-covariance: P_{l,k} = F_{l-1} * F_{l-2} * ... * F_k * P_{k|k}
    // t_corrected: the exact time of x_corrected/P_corrected (may be sub-interval within start_idx)
    void propagateCorrection(arma::uword start_idx, arma::vec x_corrected,
                             arma::mat P_corrected, double t_corrected) {
        // Starting from the corrected state at t_corrected, forward predict through
        // all subsequent history entries to update the current state

        // Process each subsequent history entry
        for (arma::uword i = start_idx + 1; i < history_.size(); ++i) {
            // For the first step, account for any sub-interval offset: the corrected
            // state is at t_corrected (which may be partway through start_idx's interval),
            // so the first dt goes from t_corrected to the end of start_idx's interval
            // (= history_[start_idx].timestamp_next = history_[i].timestamp).
            // For all subsequent steps, use the full interval width.
            double t_from = (i == start_idx + 1) ? t_corrected : history_[i].timestamp;
            double dt_step = history_[i].timestamp_next - t_from;

            if (dt_step > 1e-10) {
                // Forward predict using transition matrices (spec:L450)
                // For sub-interval first step, recompute F at dt_step (stored F is for full interval)
                arma::mat F_step = (i == start_idx + 1 && t_corrected > history_[start_idx].timestamp + 1e-10)
                    ? base_.motionModel_.F(x_corrected, dt_step)
                    : history_[i].F;
                arma::mat Q_step = base_.motionModel_.Q(dt_step);

                x_corrected = base_.motionModel_.f(x_corrected, dt_step);
                P_corrected = F_step * P_corrected * F_step.t() + Q_step;
                enforceSymmetry(P_corrected);

                // Update history entry with corrected values
                history_[i].x_predicted = x_corrected;
                history_[i].P_predicted = P_corrected;

                // Note: x_filtered and P_filtered remain unchanged per ASD method
                // (spec:L450 — use original Jacobians as first-order approximation)
            }
        }

        // Finally, update base filter with corrected current state
        base_.setState(x_corrected, P_corrected);
    }

    // Enforce covariance symmetry
    void enforceSymmetry(arma::mat& P) {
        P = (P + P.t()) * 0.5;
    }
};

}  // namespace stt

#endif  // STT_FILTERS_OOSM_HPP

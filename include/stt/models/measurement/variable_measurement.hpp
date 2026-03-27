#ifndef STT_MODELS_MEASUREMENT_VARIABLE_MEASUREMENT_HPP
#define STT_MODELS_MEASUREMENT_VARIABLE_MEASUREMENT_HPP

// VariableMeasurement — runtime-selectable observable subsets (spec:L675-718).
//
// Template params define the superset of possible observables.
// Runtime ObservableMask selects the active subset per update.
// z and R dimensions must match the number of active observables.
//
// VariableMeasurement is excluded from the fixed-size hot path because its
// actual measurement dimension varies at runtime based on ObservableMask.
// is_variable_measurement<VariableMeasurement<...>> is specialized as
// true_type at the bottom of this file so filters can gate accordingly.
//
// References:
//   Blackman & Popoli (1999) (spec:L1120)

#include <stt/frames/ned.hpp>
#include <stt/models/measurement/measurement_primitives.hpp>
#include <stt/models/motion/state_traits.hpp>
#include <stt/types.hpp>
#include <type_traits>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

// ObservableMask bitfield (spec:L694-700)
enum ObservableMask : uint8_t {
    Az = 1 << 0,
    El = 1 << 1,
    R  = 1 << 2,
    Rr = 1 << 3
};

inline ObservableMask operator|(ObservableMask a, ObservableMask b) {
    return static_cast<ObservableMask>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}

inline bool operator&(ObservableMask a, ObservableMask b) {
    return (static_cast<uint8_t>(a) & static_cast<uint8_t>(b)) != 0;
}

// C++11 compatible: Observables are type tags, not non-type enum values.
// Usage: VariableMeasurement<Frame, ObsAz, ObsEl, ObsR, ObsRr>
// The ObservableMask enum is used at runtime only (for the mask argument).
struct ObsAz {};
struct ObsEl {};
struct ObsR {};
struct ObsRr {};

template <typename Frame, typename... Observables>
struct VariableMeasurement {
    static_assert(std::is_same<Frame, NED>::value,
        "Non-NED frames not yet implemented (Stage 5)");

    // kMeasDim = superset size (spec:L718)
    static constexpr int kMeasDim = sizeof...(Observables);

    template <typename MotionModel, typename Platform>
    arma::vec h(const arma::vec& x, const Platform& platform, ObservableMask mask) const {
        // Compute all observables, then select active ones
        std::vector<double> all_h;
        std::vector<bool> active;
        computeAll<MotionModel>(x, platform, mask, all_h, active);

        arma::uword dim = 0;
        for (bool a : active) if (a) ++dim;
        arma::vec result(dim);
        arma::uword idx = 0;
        for (size_t i = 0; i < active.size(); ++i) {
            if (active[i]) result(idx++) = all_h[i];
        }
        return result;
    }

    template <typename MotionModel, typename Platform>
    arma::mat H(const arma::vec& x, const Platform& platform, ObservableMask mask) const {
        // Compute all Jacobian rows, then select active ones
        std::vector<arma::rowvec> all_H;
        std::vector<bool> active;
        computeAllJacobian<MotionModel>(x, platform, mask, all_H, active);

        arma::uword dim = 0;
        for (bool a : active) if (a) ++dim;
        arma::mat result(dim, static_cast<arma::uword>(state_traits<MotionModel>::kStateDim));
        arma::uword idx = 0;
        for (size_t i = 0; i < active.size(); ++i) {
            if (active[i]) result.row(idx++) = all_H[i];
        }
        return result;
    }

    template <typename MotionModel, typename Platform>
    arma::mat Jp(const arma::vec& /*x*/, const Platform& /*platform*/) const {
        return arma::zeros(kMeasDim, 3);  // placeholder
    }

    std::vector<bool> isAngularComponent(ObservableMask mask) const {
        std::vector<bool> result;
        // Canonical order: Az, El, R, Rr
        if (mask & Az) result.push_back(true);
        if (mask & El) result.push_back(true);
        if (mask & R)  result.push_back(false);
        if (mask & Rr) result.push_back(false);
        return result;
    }

    std::vector<bool> isAngularComponent() const {
        // Return flags for all configured observables
        return isAngularComponent(Az | El | R | Rr);
    }

private:
    template <typename MotionModel, typename Platform>
    void computeAll(const arma::vec& x, const Platform& platform, ObservableMask mask,
                    std::vector<double>& values, std::vector<bool>& active) const {
        values.clear();
        active.clear();
        // Canonical order: Az, El, R, Rr
        values.push_back(meas::azimuthNED<MotionModel>(x, platform));
        active.push_back(mask & Az);
        values.push_back(meas::elevationNED<MotionModel>(x, platform));
        active.push_back(mask & El);
        values.push_back(meas::range<MotionModel, Frame>(x, platform));
        active.push_back(mask & R);
        values.push_back(meas::rangeRate<MotionModel, Frame>(x, platform));
        active.push_back(mask & Rr);
    }

    template <typename MotionModel, typename Platform>
    void computeAllJacobian(const arma::vec& x, const Platform& platform, ObservableMask mask,
                            std::vector<arma::rowvec>& rows, std::vector<bool>& active) const {
        rows.clear();
        active.clear();
        rows.push_back(meas::azimuthJacobianNED<MotionModel>(x, platform));
        active.push_back(mask & Az);
        rows.push_back(meas::elevationJacobianNED<MotionModel>(x, platform));
        active.push_back(mask & El);
        rows.push_back(meas::rangeJacobian<MotionModel, Frame>(x, platform));
        active.push_back(mask & R);
        rows.push_back(meas::rangeRateJacobian<MotionModel, Frame>(x, platform));
        active.push_back(mask & Rr);
    }
};

}  // namespace stt

// ── is_variable_measurement specialization ──
// Tells FilterBase (and any future consumers) that VariableMeasurement must
// use the dynamic code path rather than the fixed-size hot path.
namespace stt {
template <typename Frame, typename... Observables>
struct is_variable_measurement<VariableMeasurement<Frame, Observables...>>
    : std::true_type {};
}  // namespace stt

#endif  // STT_MODELS_MEASUREMENT_VARIABLE_MEASUREMENT_HPP

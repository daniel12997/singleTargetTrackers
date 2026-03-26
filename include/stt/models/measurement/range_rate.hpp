#ifndef STT_MODELS_MEASUREMENT_RANGE_RATE_HPP
#define STT_MODELS_MEASUREMENT_RANGE_RATE_HPP

// Range rate measurement model (1D).
//
// z = [range_rate]^T (spec:L651, L673)
// No angle wrapping applies to range rate component.
//
// References:
//   Blackman & Popoli (1999) (spec:L1120)
//   Crouse (2014) (spec:L1122)

#include <stt/models/measurement/measurement_primitives.hpp>
#include <stt/models/motion/state_traits.hpp>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

template <typename Frame>
struct RangeRate {
    static constexpr int kMeasDim = 1;

    template <typename MotionModel, typename Platform>
    arma::vec h(const arma::vec& x, const Platform& platform) const {
        // For AngleSpaceState, direct extraction (spec:L735-757)
        // Range rate is always at index 5 for both 6-state and 9-state
        if (state_traits<MotionModel>::kIsAngleSpace) {
            return arma::vec({x(5)});  // r_dot directly
        }
        return arma::vec({
            meas::rangeRate<MotionModel, Frame>(x, platform)
        });
    }

    template <typename MotionModel, typename Platform>
    arma::mat H(const arma::vec& x, const Platform& platform) const {
        arma::mat Hmat(1, state_traits<MotionModel>::kStateDim);

        // For AngleSpaceState, H is a constant selection matrix
        if (state_traits<MotionModel>::kIsAngleSpace) {
            Hmat.zeros();
            Hmat(0, 5) = 1.0;  // r_dot
            return Hmat;
        }

        Hmat.row(0) = meas::rangeRateJacobian<MotionModel, Frame>(x, platform);
        return Hmat;
    }

    template <typename MotionModel, typename Platform>
    arma::mat Jp(const arma::vec& /*x*/, const Platform& /*platform*/) const {
        return arma::zeros(1, 3);
    }

    std::vector<bool> isAngularComponent() const {
        return {false};
    }
};

template <typename Frame>
constexpr int RangeRate<Frame>::kMeasDim;

}  // namespace stt

#endif  // STT_MODELS_MEASUREMENT_RANGE_RATE_HPP

#ifndef STT_MODELS_MEASUREMENT_RANGE_RANGE_RATE_HPP
#define STT_MODELS_MEASUREMENT_RANGE_RANGE_RATE_HPP

// Range+Range Rate measurement model (2D).
//
// z = [range, range_rate]^T (spec:L651, L673)
// No angle wrapping applies to range or range rate components.
//
// References:
//   Blackman & Popoli (1999) (spec:L1120)
//   Crouse (2014) (spec:L1122)

#include <stt/models/measurement/measurement_primitives.hpp>
#include <stt/models/motion/state_traits.hpp>
#include <stt/types.hpp>
#include <array>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

template <typename Frame>
struct RangeRangeRate {
    static constexpr int kMeasDim = 2;

    template <typename MotionModel, typename Platform>
    MeasVec<2> h(const arma::vec& x, const Platform& platform) const {
        MeasVec<2> z;
        z(0) = meas::range<MotionModel, Frame>(x, platform);
        z(1) = meas::rangeRate<MotionModel, Frame>(x, platform);
        return z;
    }

    template <typename MotionModel, typename Platform>
    ObsMat<2, static_cast<arma::uword>(state_traits<MotionModel>::kStateDim)>
    H(const arma::vec& x, const Platform& platform) const {
        static constexpr arma::uword N =
            static_cast<arma::uword>(state_traits<MotionModel>::kStateDim);
        ObsMat<2, N> Hmat;
        Hmat.zeros();
        Hmat.row(0) = meas::rangeJacobian<MotionModel, Frame>(x, platform);
        Hmat.row(1) = meas::rangeRateJacobian<MotionModel, Frame>(x, platform);
        return Hmat;
    }

    template <typename MotionModel, typename Platform>
    ObsMat<2, 3> Jp(const arma::vec& /*x*/, const Platform& /*platform*/) const {
        ObsMat<2, 3> J;
        J.zeros();
        return J;
    }

    std::array<bool, 2> isAngularComponent() const {
        return {{false, false}};
    }
};

template <typename Frame>
constexpr int RangeRangeRate<Frame>::kMeasDim;

}  // namespace stt

#endif  // STT_MODELS_MEASUREMENT_RANGE_RANGE_RATE_HPP

#ifndef STT_MODELS_MEASUREMENT_ELEVATION_RANGE_RATE_HPP
#define STT_MODELS_MEASUREMENT_ELEVATION_RANGE_RATE_HPP

// Elevation+Range Rate measurement model (2D).
//
// z = [elevation, range_rate]^T (spec:L651, L673)
// Angle wrapping applies to elevation component (spec:L720-731).
//
// References:
//   Blackman & Popoli (1999) (spec:L1120)
//   Crouse (2014) (spec:L1122)

#include <stt/frames/ned.hpp>
#include <stt/models/measurement/measurement_primitives.hpp>
#include <stt/models/motion/state_traits.hpp>
#include <stt/types.hpp>
#include <array>
#include <type_traits>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

template <typename Frame>
struct ElRangeRate {
    static_assert(std::is_same<Frame, NED>::value,
        "Non-NED frames not yet implemented (Stage 5)");

    static constexpr int kMeasDim = 2;

    template <typename MotionModel, typename Platform>
    MeasVec<2> h(const arma::vec& x, const Platform& platform) const {
        MeasVec<2> z;
        z(0) = meas::elevationNED<MotionModel>(x, platform);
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
        Hmat.row(0) = meas::elevationJacobianNED<MotionModel>(x, platform);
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
        return {{true, false}};
    }
};

template <typename Frame>
constexpr int ElRangeRate<Frame>::kMeasDim;

}  // namespace stt

#endif  // STT_MODELS_MEASUREMENT_ELEVATION_RANGE_RATE_HPP

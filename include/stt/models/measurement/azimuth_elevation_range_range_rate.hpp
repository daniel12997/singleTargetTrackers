#ifndef STT_MODELS_MEASUREMENT_AZIMUTH_ELEVATION_RANGE_RANGE_RATE_HPP
#define STT_MODELS_MEASUREMENT_AZIMUTH_ELEVATION_RANGE_RANGE_RATE_HPP

// Azimuth+Elevation+Range+Range Rate measurement model (4D).
//
// z = [azimuth, elevation, range, range_rate]^T (spec:L651, L673)
// Angle wrapping applies to azimuth and elevation components (spec:L720-731).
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
struct AzElRangeRangeRate {
    static_assert(std::is_same<Frame, NED>::value,
        "Non-NED frames not yet implemented (Stage 5)");

    static constexpr int kMeasDim = 4;

    template <typename MotionModel, typename Platform>
    MeasVec<4> h(const arma::vec& x, const Platform& platform) const {
        MeasVec<4> z;
        z(0) = meas::azimuthNED<MotionModel>(x, platform);
        z(1) = meas::elevationNED<MotionModel>(x, platform);
        z(2) = meas::range<MotionModel, Frame>(x, platform);
        z(3) = meas::rangeRate<MotionModel, Frame>(x, platform);
        return z;
    }

    template <typename MotionModel, typename Platform>
    ObsMat<4, static_cast<arma::uword>(state_traits<MotionModel>::kStateDim)>
    H(const arma::vec& x, const Platform& platform) const {
        static constexpr arma::uword N =
            static_cast<arma::uword>(state_traits<MotionModel>::kStateDim);
        ObsMat<4, N> Hmat;
        Hmat.zeros();
        Hmat.row(0) = meas::azimuthJacobianNED<MotionModel>(x, platform);
        Hmat.row(1) = meas::elevationJacobianNED<MotionModel>(x, platform);
        Hmat.row(2) = meas::rangeJacobian<MotionModel, Frame>(x, platform);
        Hmat.row(3) = meas::rangeRateJacobian<MotionModel, Frame>(x, platform);
        return Hmat;
    }

    template <typename MotionModel, typename Platform>
    ObsMat<4, 3> Jp(const arma::vec& /*x*/, const Platform& /*platform*/) const {
        ObsMat<4, 3> J;
        J.zeros();
        return J;
    }

    std::array<bool, 4> isAngularComponent() const {
        return {{true, true, false, false}};
    }
};

template <typename Frame>
constexpr int AzElRangeRangeRate<Frame>::kMeasDim;

}  // namespace stt

#endif  // STT_MODELS_MEASUREMENT_AZIMUTH_ELEVATION_RANGE_RANGE_RATE_HPP

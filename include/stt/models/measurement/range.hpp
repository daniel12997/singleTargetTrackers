#ifndef STT_MODELS_MEASUREMENT_RANGE_HPP
#define STT_MODELS_MEASUREMENT_RANGE_HPP

// Range measurement model (1D).
//
// z = [range]^T (spec:L651, L673)
// No angle wrapping applies to range component.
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
struct Range {
    static constexpr int kMeasDim = 1;

    template <typename MotionModel, typename Platform>
    MeasVec<1> h(const arma::vec& x, const Platform& platform) const {
        MeasVec<1> z;
        // For AngleSpaceState, direct extraction (spec:L735-757)
        if (state_traits<MotionModel>::kIsAngleSpace) {
            z(0) = x(2);  // r directly
            return z;
        }
        z(0) = meas::range<MotionModel, Frame>(x, platform);
        return z;
    }

    template <typename MotionModel, typename Platform>
    ObsMat<1, static_cast<arma::uword>(state_traits<MotionModel>::kStateDim)>
    H(const arma::vec& x, const Platform& platform) const {
        static constexpr arma::uword N =
            static_cast<arma::uword>(state_traits<MotionModel>::kStateDim);
        ObsMat<1, N> Hmat;
        Hmat.zeros();

        // For AngleSpaceState, H is a constant selection matrix
        if (state_traits<MotionModel>::kIsAngleSpace) {
            Hmat(0, 2) = 1.0;  // r
            return Hmat;
        }

        Hmat.row(0) = meas::rangeJacobian<MotionModel, Frame>(x, platform);
        return Hmat;
    }

    template <typename MotionModel, typename Platform>
    ObsMat<1, 3> Jp(const arma::vec& /*x*/, const Platform& /*platform*/) const {
        ObsMat<1, 3> J;
        J.zeros();
        return J;
    }

    std::array<bool, 1> isAngularComponent() const {
        return {{false}};
    }
};

template <typename Frame>
constexpr int Range<Frame>::kMeasDim;

}  // namespace stt

#endif  // STT_MODELS_MEASUREMENT_RANGE_HPP

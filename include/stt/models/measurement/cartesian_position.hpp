#ifndef STT_MODELS_MEASUREMENT_CARTESIAN_POSITION_HPP
#define STT_MODELS_MEASUREMENT_CARTESIAN_POSITION_HPP

// CartesianPosition — linear position measurement model.
//
// Extracts target Cartesian position: h(x) = Hx where H = [I_3, 0] (spec:L663-671).
// Frame template parameter accepted for API consistency but has no effect.
//
// References:
//   Bar-Shalom, Li & Kirubarajan (2001) (spec:L1054)

#include <stt/models/motion/state_traits.hpp>
#include <stt/frames/ned.hpp>
#include <stt/types.hpp>
#include <array>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

template <typename Frame>
struct CartesianPosition {
    static constexpr int kMeasDim = 3;

    template <typename MotionModel, typename Platform>
    MeasVec<3> h(const arma::vec& x, const Platform& /*platform*/) const {
        // CartesianPosition is incompatible with AngleSpaceState: the state is in
        // sensor-relative spherical coordinates, not Cartesian (spec:L741).
        static_assert(state_traits<MotionModel>::kIsAngleSpace == 0,
                      "CartesianPosition is incompatible with AngleSpaceState (spec:L741)");
        auto idx = state_traits<MotionModel>::positionIndices();
        MeasVec<3> z;
        z(0) = x(idx[0]);
        z(1) = x(idx[1]);
        z(2) = x(idx[2]);
        return z;
    }

    template <typename MotionModel, typename Platform>
    ObsMat<3, static_cast<arma::uword>(state_traits<MotionModel>::kStateDim)>
    H(const arma::vec& /*x*/, const Platform& /*platform*/) const {
        static_assert(state_traits<MotionModel>::kIsAngleSpace == 0,
                      "CartesianPosition is incompatible with AngleSpaceState (spec:L741)");
        static constexpr arma::uword N =
            static_cast<arma::uword>(state_traits<MotionModel>::kStateDim);
        ObsMat<3, N> Hmat;
        Hmat.zeros();
        auto idx = state_traits<MotionModel>::positionIndices();
        Hmat(0, idx[0]) = 1.0;
        Hmat(1, idx[1]) = 1.0;
        Hmat(2, idx[2]) = 1.0;
        return Hmat;
    }

    template <typename MotionModel, typename Platform>
    ObsMat<3, 3> Jp(const arma::vec& /*x*/, const Platform& /*platform*/) const {
        ObsMat<3, 3> J;
        J.zeros();
        return J;  // absolute position measurement — independent of platform
    }

    std::array<bool, 3> isAngularComponent() const {
        return {{false, false, false}};
    }
};

// Out-of-class definition for header-only ODR compliance
template <typename Frame>
constexpr int CartesianPosition<Frame>::kMeasDim;

}  // namespace stt

#endif  // STT_MODELS_MEASUREMENT_CARTESIAN_POSITION_HPP

#ifndef STT_MODELS_MEASUREMENT_AZIMUTH_ELEVATION_RANGE_HPP
#define STT_MODELS_MEASUREMENT_AZIMUTH_ELEVATION_RANGE_HPP

// Az+El+Range measurement model (3D).
//
// z = [azimuth, elevation, range]^T (spec:L651, L673)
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

// Measurement model templated on Frame only (spec:L33-35).
// h()/H() are template member functions taking MotionModel as a template
// parameter — the filter provides MotionModel when calling these methods.
template <typename Frame>
struct AzElRange {
    static_assert(std::is_same<Frame, NED>::value,
        "Non-NED frames not yet implemented (Stage 5)");

    static constexpr int kMeasDim = 3;

    // MotionModel is a template parameter on the member functions, provided by
    // the filter when calling: measModel_.template h<MotionModel>(x, platform)
    //
    // Frame dispatch: calls frame-aware primitives that dispatch on Frame tag.
    // - NED: az=atan2(east,north), el=atan2(-down,horiz)
    // - ENU: az=atan2(north,east), el=atan2(up,horiz) (spec:L535)
    // - ECEF: rotate to local NED tangent plane at platform, then NED formula
    // - FSD<P>/Sensor<P>: rotate from parent frame to body frame, then compute
    //
    // The azimuth/elevation/range/rangeRate primitives are overloaded on Frame:
    //   meas::azimuth<MotionModel, Frame>(x, platform)
    //   meas::elevation<MotionModel, Frame>(x, platform)
    // etc. Each frame specialization applies the correct convention.
    template <typename MotionModel, typename Platform>
    MeasVec<3> h(const arma::vec& x, const Platform& platform) const {
        MeasVec<3> z;
        // For AngleSpaceState, direct extraction (spec:L735-757)
        if (state_traits<MotionModel>::kIsAngleSpace) {
            z(0) = x(0);  // az
            z(1) = x(1);  // el
            z(2) = x(2);  // r
            return z;
        }
        // For Cartesian-state models
        z(0) = meas::azimuthNED<MotionModel>(x, platform);
        z(1) = meas::elevationNED<MotionModel>(x, platform);
        z(2) = meas::range<MotionModel, Frame>(x, platform);
        return z;
    }

    template <typename MotionModel, typename Platform>
    ObsMat<3, static_cast<arma::uword>(state_traits<MotionModel>::kStateDim)>
    H(const arma::vec& x, const Platform& platform) const {
        static constexpr arma::uword N =
            static_cast<arma::uword>(state_traits<MotionModel>::kStateDim);
        ObsMat<3, N> Hmat;
        Hmat.zeros();

        // For AngleSpaceState, H is a constant selection matrix (spec:L752)
        if (state_traits<MotionModel>::kIsAngleSpace) {
            Hmat(0, 0) = 1.0;  // az
            Hmat(1, 1) = 1.0;  // el
            Hmat(2, 2) = 1.0;  // r
            return Hmat;
        }

        // For Cartesian-state models
        Hmat.row(0) = meas::azimuthJacobianNED<MotionModel>(x, platform);
        Hmat.row(1) = meas::elevationJacobianNED<MotionModel>(x, platform);
        Hmat.row(2) = meas::rangeJacobian<MotionModel, Frame>(x, platform);
        return Hmat;
    }

    template <typename MotionModel, typename Platform>
    ObsMat<3, 3> Jp(const arma::vec& x, const Platform& platform) const {
        // Platform Jacobian: Jp = -H_target_pos w.r.t. platform position (spec:L59)
        // Since h(x,p) = h(x - p), we have dh/dp = -dh/dx (negative of position Jacobian)
        ObsMat<3, 3> Jp_mat;
        Jp_mat.zeros();

        auto posIdx = state_traits<MotionModel>::positionIndices();

        // Row 0: azimuth Jacobian w.r.t. platform position (negated)
        auto daz_dx = meas::azimuthJacobianNED<MotionModel>(x, platform);
        Jp_mat(0, 0) = -daz_dx(posIdx[0]);
        Jp_mat(0, 1) = -daz_dx(posIdx[1]);
        Jp_mat(0, 2) = -daz_dx(posIdx[2]);

        // Row 1: elevation Jacobian w.r.t. platform position (negated)
        auto del_dx = meas::elevationJacobianNED<MotionModel>(x, platform);
        Jp_mat(1, 0) = -del_dx(posIdx[0]);
        Jp_mat(1, 1) = -del_dx(posIdx[1]);
        Jp_mat(1, 2) = -del_dx(posIdx[2]);

        // Row 2: range Jacobian w.r.t. platform position (negated)
        auto dr_dx = meas::rangeJacobian<MotionModel, Frame>(x, platform);
        Jp_mat(2, 0) = -dr_dx(posIdx[0]);
        Jp_mat(2, 1) = -dr_dx(posIdx[1]);
        Jp_mat(2, 2) = -dr_dx(posIdx[2]);

        return Jp_mat;
    }

    std::array<bool, 3> isAngularComponent() const {
        return {{true, true, false}};  // az, el are angular; range is not
    }
};

// Out-of-class definition for header-only ODR compliance
template <typename Frame>
constexpr int AzElRange<Frame>::kMeasDim;

}  // namespace stt

#endif  // STT_MODELS_MEASUREMENT_AZIMUTH_ELEVATION_RANGE_HPP

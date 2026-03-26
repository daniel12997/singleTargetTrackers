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
#include <type_traits>
#include <armadillo>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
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
    arma::vec h(const arma::vec& x, const Platform& platform) const {
        // For AngleSpaceState, direct extraction (spec:L735-757)
        if (state_traits<MotionModel>::kIsAngleSpace) {
            return arma::vec({x(0), x(1), x(2)});  // [az, el, r] directly
        }
        // For Cartesian-state models
        return arma::vec({
            meas::azimuthNED<MotionModel>(x, platform),
            meas::elevationNED<MotionModel>(x, platform),
            meas::range<MotionModel, Frame>(x, platform)
        });
    }

    template <typename MotionModel, typename Platform>
    arma::mat H(const arma::vec& x, const Platform& platform) const {
        arma::mat Hmat(3, state_traits<MotionModel>::kStateDim);

        // For AngleSpaceState, H is a constant selection matrix (spec:L752)
        if (state_traits<MotionModel>::kIsAngleSpace) {
            Hmat.zeros();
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
    arma::mat Jp(const arma::vec& x, const Platform& platform) const {
        // Platform Jacobian: Jp = -H_target_pos w.r.t. platform position (spec:L59)
        // Since h(x,p) = h(x - p), we have dh/dp = -dh/dx (negative of position Jacobian)
        arma::mat Jp_mat(3, 3);

        // Row 0: azimuth Jacobian w.r.t. platform position
        arma::rowvec daz_dp = -meas::azimuthJacobianNED<MotionModel>(x, platform).subvec(
            state_traits<MotionModel>::positionIndices()[0],
            state_traits<MotionModel>::positionIndices()[2]);
        Jp_mat.row(0) = daz_dp;

        // Row 1: elevation Jacobian w.r.t. platform position
        arma::rowvec del_dp = -meas::elevationJacobianNED<MotionModel>(x, platform).subvec(
            state_traits<MotionModel>::positionIndices()[0],
            state_traits<MotionModel>::positionIndices()[2]);
        Jp_mat.row(1) = del_dp;

        // Row 2: range Jacobian w.r.t. platform position
        arma::rowvec dr_dp = -meas::rangeJacobian<MotionModel, Frame>(x, platform).subvec(
            state_traits<MotionModel>::positionIndices()[0],
            state_traits<MotionModel>::positionIndices()[2]);
        Jp_mat.row(2) = dr_dp;

        return Jp_mat;
    }

    std::vector<bool> isAngularComponent() const {
        return {true, true, false};  // az, el are angular; range is not
    }
};

// Out-of-class definition for header-only ODR compliance
template <typename Frame>
constexpr int AzElRange<Frame>::kMeasDim;

}  // namespace stt

#endif  // STT_MODELS_MEASUREMENT_AZIMUTH_ELEVATION_RANGE_HPP

#ifndef STT_FILTERS_EXTENDED_KALMAN_FILTER_HPP
#define STT_FILTERS_EXTENDED_KALMAN_FILTER_HPP

// Extended Kalman Filter (spec:L220-222).
//
// First-order linearization via Jacobians. Measurement models provide
// analytic H(x, platform). Motion models provide f(x, dt) and F(x, dt).
// Joseph form covariance update (spec:L805).
// Innovation angle wrapping (spec:L725).
//
// References:
//   Bar-Shalom, Li & Kirubarajan (2001) (spec:L1054)

#include <stt/filters/filter_base.hpp>
#include <stt/utils/angle_wrap.hpp>
#include <armadillo>

namespace stt {

// Inherits from MotionModel to surface motion model params at top level (spec:L127).
template <typename MotionModel>
struct EKFParams : public MotionModel {
    double refLat = 0.0;
    double refLon = 0.0;
    double refAlt = 0.0;
    bool enableSmoothing = false;
    // PDAF fields (used when wrapping with PDAF<>, spec:L161)
    double detectionProbability = 0.9;
    double clutterDensity = 1e-6;
    double pdaGateThreshold = 9.21;
    // OOSM fields (used when wrapping with OOSM<>, spec:L162)
    double maxLag = 5.0;
    int historyDepth = 50;
    // AugmentedState fields (spec:L165)
    arma::mat initialSensorCov;  // 3x3 for AugmentedState<3>, 6x6 for AugmentedState<6>
};

template <typename MotionModel, typename MeasurementModel,
          typename PlatformPolicy = NonePlatform>
class EKF
    : public FilterBase<EKF<MotionModel, MeasurementModel, PlatformPolicy>,
                        MotionModel, MeasurementModel, PlatformPolicy> {
    using Base = FilterBase<EKF, MotionModel, MeasurementModel, PlatformPolicy>;
    friend Base;

public:
    explicit EKF(const EKFParams<MotionModel>& params) {
        Base::motionModel_ = static_cast<const MotionModel&>(params);
    }

private:
    template <typename Platform>
    void predictImpl(double dt, const Platform& /*platform*/) {
        // For AngleSpaceState models, the platform is needed in the predict step
        // (spec:L96). The motion model's f() and F() must receive the platform.
        // For Cartesian-state models, the platform is ignored by f()/F().
        // The motion model interface must support f(x, dt, platform) for
        // AngleSpaceState variants. This is handled in Stage 7 (AngleSpaceState).
        arma::mat Fmat = Base::motionModel_.F(Base::x_, dt);
        arma::mat Qmat = Base::motionModel_.Q(dt);

        Base::x_ = Base::motionModel_.f(Base::x_, dt);
        Base::P_ = Fmat * Base::P_ * Fmat.t() + Qmat;
        Base::enforceSymmetry(Base::P_);
    }

    template <typename Platform>
    void updateImpl(const arma::vec& z, const arma::mat& R, const Platform& platform) {
        // Pass MotionModel as template arg to measurement model (spec:L636-638)
        arma::mat H = Base::measModel_.template H<MotionModel>(Base::x_, platform);
        arma::vec z_pred = Base::measModel_.template h<MotionModel>(Base::x_, platform);

        // Innovation with angle wrapping (spec:L725)
        Base::innovation_ = z - z_pred;
        auto isAngle = Base::measModel_.isAngularComponent();
        for (size_t i = 0; i < isAngle.size(); ++i) {
            if (isAngle[i]) {
                Base::innovation_(static_cast<arma::uword>(i)) =
                    AngleWrap<double>(z(static_cast<arma::uword>(i))) -
                    AngleWrap<double>(z_pred(static_cast<arma::uword>(i)));
            }
        }

        // Innovation covariance
        Base::S_ = H * Base::P_ * H.t() + R;

        // Kalman gain
        arma::mat K = arma::solve(Base::S_, H * Base::P_).t();

        // State update
        Base::x_ = Base::x_ + K * Base::innovation_;

        // Joseph form covariance update (spec:L805)
        const arma::uword n = Base::x_.n_rows;
        arma::mat I = arma::eye(n, n);
        arma::mat IKH = I - K * H;
        Base::P_ = IKH * Base::P_ * IKH.t() + K * R * K.t();
        Base::enforceSymmetry(Base::P_);
    }
};

}  // namespace stt

#endif  // STT_FILTERS_EXTENDED_KALMAN_FILTER_HPP

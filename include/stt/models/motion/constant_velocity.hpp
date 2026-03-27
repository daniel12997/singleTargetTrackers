#ifndef STT_MODELS_MOTION_CONSTANT_VELOCITY_HPP
#define STT_MODELS_MOTION_CONSTANT_VELOCITY_HPP

// Constant Velocity 3D motion model.
//
// State: [px, py, pz, vx, vy, vz] (6-state) (spec:L65-68)
// Process noise from scalar q (acceleration PSD) (spec:L511-517):
//   Q_1d(dt) = q * [dt³/3  dt²/2; dt²/2  dt]
//
// References:
//   Li & Jilkov (2003) "Survey of Maneuvering Target Tracking. Part I" (spec:L1104)
//   Bar-Shalom, Li & Kirubarajan (2001) "Estimation with Applications" (spec:L1054)

#include <stt/models/motion/state_traits.hpp>
#include <stt/types.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

namespace stt {

template <typename Tag = void>
struct ConstantVelocity3D {
    double q = 1.0;

    static constexpr arma::uword N = 6;

    StateVec<N> f(const StateVec<N>& x, double dt) const {
        StateVec<N> xp = x;
        xp(0) += x(3) * dt;
        xp(1) += x(4) * dt;
        xp(2) += x(5) * dt;
        return xp;
    }

    StateMat<N> F(const StateVec<N>& /*x*/, double dt) const {
        StateMat<N> Fmat;
        Fmat.eye();
        Fmat(0, 3) = dt;
        Fmat(1, 4) = dt;
        Fmat(2, 5) = dt;
        return Fmat;
    }

    void cacheState(const StateVec<N>& /*x*/) {}  // no-op for state-independent Q

    StateMat<N> Q(double dt) const {
        const double dt2 = dt * dt;
        const double dt3 = dt2 * dt;
        arma::mat22 Q1d;
        Q1d(0, 0) = q * dt3 / 3.0;
        Q1d(0, 1) = q * dt2 / 2.0;
        Q1d(1, 0) = q * dt2 / 2.0;
        Q1d(1, 1) = q * dt;
        StateMat<N> Qmat;
        Qmat.zeros();
        Qmat(0, 0) = Q1d(0, 0);  Qmat(0, 3) = Q1d(0, 1);
        Qmat(3, 0) = Q1d(1, 0);  Qmat(3, 3) = Q1d(1, 1);
        Qmat(1, 1) = Q1d(0, 0);  Qmat(1, 4) = Q1d(0, 1);
        Qmat(4, 1) = Q1d(1, 0);  Qmat(4, 4) = Q1d(1, 1);
        Qmat(2, 2) = Q1d(0, 0);  Qmat(2, 5) = Q1d(0, 1);
        Qmat(5, 2) = Q1d(1, 0);  Qmat(5, 5) = Q1d(1, 1);
        return Qmat;
    }
};

template <>
struct state_traits<ConstantVelocity3D<>> {
    static constexpr int kStateDim = 6;
    static constexpr bool kIsCartesianVelocity = true;
    static constexpr bool kIsAngleSpace = false;

    static std::array<arma::uword, 3> positionIndices() { return {{0, 1, 2}}; }

    static arma::vec3 velocity(const arma::vec& x) {
        return x.subvec(3, 5);
    }

    static arma::mat velocityJacobian(const arma::vec& /*x*/) {
        arma::mat J = arma::zeros(3, 6);
        J(0, 3) = 1.0;
        J(1, 4) = 1.0;
        J(2, 5) = 1.0;
        return J;
    }

    static std::vector<arma::uword> angularStateIndices() { return {}; }
};

constexpr int state_traits<ConstantVelocity3D<>>::kStateDim;
constexpr bool state_traits<ConstantVelocity3D<>>::kIsCartesianVelocity;
constexpr bool state_traits<ConstantVelocity3D<>>::kIsAngleSpace;

}  // namespace stt

#endif  // STT_MODELS_MOTION_CONSTANT_VELOCITY_HPP

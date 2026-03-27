#ifndef STT_MODELS_MOTION_ORNSTEIN_UHLENBECK_HPP
#define STT_MODELS_MOTION_ORNSTEIN_UHLENBECK_HPP

// Ornstein-Uhlenbeck 3D motion model (spec:L569-584).
//
// State: [px, py, pz, vx, vy, vz] (6-state, spec:L570)
// Velocity decays exponentially toward zero (mean-reverting).
// F_1d = [1, tau*(1-exp(-dt/tau)); 0, exp(-dt/tau)] (spec:L579-581)
// Q via Van Loan from q_ou (spec:L582).
//
// References:
//   Uhlenbeck & Ornstein (1930) (spec:L1106)
//   Li & Jilkov (2003) (spec:L1104)

#include <stt/models/motion/state_traits.hpp>
#include <stt/types.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

#include <cmath>

namespace stt {

template <typename Tag = void>
struct OrnsteinUhlenbeck3D {
    double tau_ou = 10.0;  // velocity correlation time (s)
    double q_ou = 1.0;     // spectral density (m²/s³)

    static constexpr arma::uword N = 6;

    StateVec<N> f(const StateVec<N>& x, double dt) const {
        const double edt = std::exp(-dt / tau_ou);
        arma::mat22 F1d;
        F1d(0, 0) = 1.0;
        F1d(0, 1) = tau_ou * (1.0 - edt);
        F1d(1, 0) = 0.0;
        F1d(1, 1) = edt;

        StateVec<N> xp;
        for (arma::uword axis = 0; axis < 3; ++axis) {
            arma::vec2 s = {x(axis), x(axis + 3)};
            arma::vec2 sp = F1d * s;
            xp(axis) = sp(0);
            xp(axis + 3) = sp(1);
        }
        return xp;
    }

    StateMat<N> F(const StateVec<N>& /*x*/, double dt) const {
        const double edt = std::exp(-dt / tau_ou);
        arma::mat22 F1d;
        F1d(0, 0) = 1.0;  F1d(0, 1) = tau_ou * (1.0 - edt);
        F1d(1, 0) = 0.0;  F1d(1, 1) = edt;

        StateMat<N> Fmat;
        Fmat.zeros();
        for (arma::uword axis = 0; axis < 3; ++axis) {
            Fmat(axis, axis) = F1d(0, 0);
            Fmat(axis, axis + 3) = F1d(0, 1);
            Fmat(axis + 3, axis) = F1d(1, 0);
            Fmat(axis + 3, axis + 3) = F1d(1, 1);
        }
        return Fmat;
    }

    void cacheState(const StateVec<N>& /*x*/) {}  // no-op for state-independent Q

    StateMat<N> Q(double dt) const {
        // Van Loan method
        const double beta = 1.0 / tau_ou;
        arma::mat22 A_c = {{0, 1}, {0, -beta}};
        arma::mat22 GQG = arma::zeros(2, 2);
        GQG(1, 1) = q_ou;

        arma::mat Z = arma::zeros(4, 4);
        Z.submat(0, 0, 1, 1) = -A_c * dt;
        Z.submat(0, 2, 1, 3) = GQG * dt;
        Z.submat(2, 2, 3, 3) = A_c.t() * dt;

        arma::mat M = arma::expmat(Z);
        arma::mat22 M12 = M.submat(0, 2, 1, 3);
        arma::mat22 M22 = M.submat(2, 2, 3, 3);
        arma::mat22 Q1d = M22.t() * M12;
        Q1d = (Q1d + Q1d.t()) / 2.0;

        StateMat<N> Qmat;
        Qmat.zeros();
        for (arma::uword axis = 0; axis < 3; ++axis) {
            Qmat(axis, axis) = Q1d(0, 0);
            Qmat(axis, axis + 3) = Q1d(0, 1);
            Qmat(axis + 3, axis) = Q1d(1, 0);
            Qmat(axis + 3, axis + 3) = Q1d(1, 1);
        }
        return Qmat;
    }
};

template <>
struct state_traits<OrnsteinUhlenbeck3D<>> {
    static constexpr int kStateDim = 6;
    static constexpr bool kIsCartesianVelocity = true;
    static constexpr bool kIsAngleSpace = false;

    static std::array<arma::uword, 3> positionIndices() { return {{0, 1, 2}}; }
    static arma::vec3 velocity(const arma::vec& x) { return x.subvec(3, 5); }
    static arma::mat velocityJacobian(const arma::vec& /*x*/) {
        arma::mat J = arma::zeros(3, 6);
        J(0, 3) = 1.0; J(1, 4) = 1.0; J(2, 5) = 1.0;
        return J;
    }
    static std::vector<arma::uword> angularStateIndices() { return {}; }
};

constexpr int state_traits<OrnsteinUhlenbeck3D<>>::kStateDim;
constexpr bool state_traits<OrnsteinUhlenbeck3D<>>::kIsCartesianVelocity;
constexpr bool state_traits<OrnsteinUhlenbeck3D<>>::kIsAngleSpace;

}  // namespace stt

#endif  // STT_MODELS_MOTION_ORNSTEIN_UHLENBECK_HPP

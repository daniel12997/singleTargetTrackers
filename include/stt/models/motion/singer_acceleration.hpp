#ifndef STT_MODELS_MOTION_SINGER_ACCELERATION_HPP
#define STT_MODELS_MOTION_SINGER_ACCELERATION_HPP

// Singer Acceleration 3D motion model (spec:L556-567).
//
// Models acceleration as exponentially correlated random process.
// Per-axis F_1d(dt) given in spec:L558-562.
// Q(dt) via Van Loan matrix exponential method (spec:L564, L1116).
// sigma_a = a_max/3 (Gaussian 3-sigma, spec:L564).
//
// References:
//   Singer (1970) (spec:L1102)
//   Van Loan (1978) (spec:L1116)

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
struct SingerAcceleration3D {
    double tau = 5.0;     // correlation time (s)
    double a_max = 3.0;   // maximum acceleration (m/s²)

    static constexpr arma::uword N = 9;

    StateVec<N> f(const StateVec<N>& x, double dt) const {
        const double alpha = 1.0 / tau;
        const double eadt = std::exp(-alpha * dt);

        arma::mat33 F1d;
        F1d(0, 0) = 1.0;
        F1d(0, 1) = dt;
        F1d(0, 2) = (alpha * dt - 1.0 + eadt) / (alpha * alpha);
        F1d(1, 0) = 0.0;
        F1d(1, 1) = 1.0;
        F1d(1, 2) = (1.0 - eadt) / alpha;
        F1d(2, 0) = 0.0;
        F1d(2, 1) = 0.0;
        F1d(2, 2) = eadt;

        StateVec<N> xp;
        for (arma::uword axis = 0; axis < 3; ++axis) {
            arma::vec3 state_1d = {x(axis), x(axis + 3), x(axis + 6)};
            arma::vec3 pred_1d = F1d * state_1d;
            xp(axis) = pred_1d(0);
            xp(axis + 3) = pred_1d(1);
            xp(axis + 6) = pred_1d(2);
        }
        return xp;
    }

    StateMat<N> F(const StateVec<N>& /*x*/, double dt) const {
        const double alpha = 1.0 / tau;
        const double eadt = std::exp(-alpha * dt);

        arma::mat33 F1d;
        F1d(0, 0) = 1.0;  F1d(0, 1) = dt;  F1d(0, 2) = (alpha * dt - 1.0 + eadt) / (alpha * alpha);
        F1d(1, 0) = 0.0;  F1d(1, 1) = 1.0; F1d(1, 2) = (1.0 - eadt) / alpha;
        F1d(2, 0) = 0.0;  F1d(2, 1) = 0.0; F1d(2, 2) = eadt;

        StateMat<N> Fmat;
        Fmat.zeros();
        for (arma::uword axis = 0; axis < 3; ++axis) {
            arma::uword idx[3] = {axis, axis + 3, axis + 6};
            for (arma::uword i = 0; i < 3; ++i)
                for (arma::uword j = 0; j < 3; ++j)
                    Fmat(idx[i], idx[j]) = F1d(i, j);
        }
        return Fmat;
    }

    void cacheState(const StateVec<N>& /*x*/) {}  // no-op for state-independent Q

    StateMat<N> Q(double dt) const {
        // Van Loan method (spec:L564, L1116)
        const double alpha = 1.0 / tau;
        const double sigma_a = a_max / 3.0;  // spec:L564
        const double q_s = 2.0 * sigma_a * sigma_a / tau;

        // Per-axis continuous-time system matrix A_c (3×3)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
        arma::mat33 A_c(arma::fill::zeros);
#pragma GCC diagnostic pop
        A_c(0, 1) = 1.0;
        A_c(1, 2) = 1.0;
        A_c(2, 2) = -alpha;

        // Per-axis noise input: G = [0; 0; 1], Q_c_scalar = q_s
        arma::mat33 GQG(arma::fill::zeros);
        GQG(2, 2) = q_s;

        // Van Loan block matrix: Z = [-A_c, GQG; 0, A_c'] * dt
        arma::mat Z = arma::zeros(6, 6);
        Z.submat(0, 0, 2, 2) = -A_c * dt;
        Z.submat(0, 3, 2, 5) = GQG * dt;
        Z.submat(3, 3, 5, 5) = A_c.t() * dt;

        arma::mat M = arma::expmat(Z);

        // Q_d = M_22' * M_12
        arma::mat33 M12 = M.submat(0, 3, 2, 5);
        arma::mat33 M22 = M.submat(3, 3, 5, 5);
        arma::mat33 Q1d = M22.t() * M12;
        Q1d = (Q1d + Q1d.t()) / 2.0;  // enforce symmetry

        // Block-diagonal 9×9
        StateMat<N> Qmat;
        Qmat.zeros();
        for (arma::uword axis = 0; axis < 3; ++axis) {
            arma::uword idx[3] = {axis, axis + 3, axis + 6};
            for (arma::uword i = 0; i < 3; ++i)
                for (arma::uword j = 0; j < 3; ++j)
                    Qmat(idx[i], idx[j]) = Q1d(i, j);
        }
        return Qmat;
    }
};

template <>
struct state_traits<SingerAcceleration3D<>> {
    static constexpr int kStateDim = 9;
    static constexpr bool kIsCartesianVelocity = true;
    static constexpr bool kIsAngleSpace = false;

    static std::array<arma::uword, 3> positionIndices() { return {{0, 1, 2}}; }

    static arma::vec3 velocity(const arma::vec& x) {
        return x.subvec(3, 5);
    }

    static arma::mat velocityJacobian(const arma::vec& /*x*/) {
        arma::mat J = arma::zeros(3, 9);
        J(0, 3) = 1.0;  J(1, 4) = 1.0;  J(2, 5) = 1.0;
        return J;
    }

    static std::vector<arma::uword> angularStateIndices() { return {}; }
};

constexpr int state_traits<SingerAcceleration3D<>>::kStateDim;
constexpr bool state_traits<SingerAcceleration3D<>>::kIsCartesianVelocity;
constexpr bool state_traits<SingerAcceleration3D<>>::kIsAngleSpace;

}  // namespace stt

#endif  // STT_MODELS_MOTION_SINGER_ACCELERATION_HPP

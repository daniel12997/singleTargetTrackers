#ifndef STT_MODELS_MOTION_CONSTANT_ACCELERATION_HPP
#define STT_MODELS_MOTION_CONSTANT_ACCELERATION_HPP

// Constant Acceleration 3D motion model.
//
// State: [px, py, pz, vx, vy, vz, ax, ay, az] (9-state) (spec:L75-78)
// Process noise from scalar q (jerk PSD) (spec:L520-529):
//   Q_1d(dt) = q * [dt⁵/20 dt⁴/8  dt³/6]
//                  [dt⁴/8  dt³/3  dt²/2]
//                  [dt³/6  dt²/2  dt   ]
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
struct ConstantAcceleration3D {
    double q = 1.0;

    static constexpr arma::uword N = 9;

    StateVec<N> f(const StateVec<N>& x, double dt) const {
        StateVec<N> xp = x;
        const double dt2 = dt * dt;
        // pos += vel*dt + 0.5*acc*dt²
        xp(0) += x(3) * dt + 0.5 * x(6) * dt2;
        xp(1) += x(4) * dt + 0.5 * x(7) * dt2;
        xp(2) += x(5) * dt + 0.5 * x(8) * dt2;
        // vel += acc*dt
        xp(3) += x(6) * dt;
        xp(4) += x(7) * dt;
        xp(5) += x(8) * dt;
        // acc unchanged
        return xp;
    }

    StateMat<N> F(const StateVec<N>& /*x*/, double dt) const {
        const double dt2 = dt * dt;
        StateMat<N> Fmat;
        Fmat.eye();
        for (arma::uword i = 0; i < 3; ++i) {
            Fmat(i, i + 3) = dt;
            Fmat(i, i + 6) = 0.5 * dt2;
            Fmat(i + 3, i + 6) = dt;
        }
        return Fmat;
    }

    void cacheState(const StateVec<N>& /*x*/) {}  // no-op for state-independent Q

    StateMat<N> Q(double dt) const {
        const double dt2 = dt * dt;
        const double dt3 = dt2 * dt;
        const double dt4 = dt3 * dt;
        const double dt5 = dt4 * dt;

        // Per-axis 3x3 block (spec:L523-528)
        arma::mat33 Q1d;
        Q1d(0, 0) = q * dt5 / 20.0;  Q1d(0, 1) = q * dt4 / 8.0;   Q1d(0, 2) = q * dt3 / 6.0;
        Q1d(1, 0) = q * dt4 / 8.0;   Q1d(1, 1) = q * dt3 / 3.0;   Q1d(1, 2) = q * dt2 / 2.0;
        Q1d(2, 0) = q * dt3 / 6.0;   Q1d(2, 1) = q * dt2 / 2.0;   Q1d(2, 2) = q * dt;

        // Block-diagonal 9x9: rows/cols {0,3,6}, {1,4,7}, {2,5,8}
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
struct state_traits<ConstantAcceleration3D<>> {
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

constexpr int state_traits<ConstantAcceleration3D<>>::kStateDim;
constexpr bool state_traits<ConstantAcceleration3D<>>::kIsCartesianVelocity;
constexpr bool state_traits<ConstantAcceleration3D<>>::kIsAngleSpace;

}  // namespace stt

#endif  // STT_MODELS_MOTION_CONSTANT_ACCELERATION_HPP

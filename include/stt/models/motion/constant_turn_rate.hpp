#ifndef STT_MODELS_MOTION_CONSTANT_TURN_RATE_HPP
#define STT_MODELS_MOTION_CONSTANT_TURN_RATE_HPP

// Constant Turn Rate and Velocity 3D motion model (spec:L530-553).
//
// State: [px, py, pz, v, heading, pitch, omega] (7-state, spec:L70-73)
// Nonlinear transition — requires EKF/UKF/PF.
// NED: heading from North toward East, pitch positive up (spec:L535).
// heading wrapped to [-pi, pi] after predict (spec:L535).
// Q via Van Loan from q_v, q_ang, q_omega (spec:L552).
//
// References:
//   Best & Norton (1997) (spec:L1108)
//   Li & Jilkov (2003) (spec:L1104)
//   Van Loan (1978) (spec:L1116)

#include <stt/models/motion/state_traits.hpp>
#include <stt/types.hpp>
#include <stt/utils/angle_wrap.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

#include <cmath>
#include <type_traits>

namespace stt {

// Forward declaration to enable the AngleSpaceState compatibility check below.
struct AngleSpaceState;

// CTRV: Tag is unused (CTRV is incompatible with AngleSpaceState, spec:L82)
// but the template parameter is present for API uniformity.
template <typename Tag = void>
struct ConstantTurnRate3D {
    // AngleSpaceState + CTRV is disallowed: both reparameterize the state away
    // from Cartesian; combining them is ill-defined (spec:L82).
    static_assert(!std::is_same<Tag, AngleSpaceState>::value,
                  "ConstantTurnRate3D is incompatible with AngleSpaceState (spec:L82)");

    double q_v = 1.0;       // speed spectral density
    double q_ang = 0.01;    // heading and pitch angular spectral density
    double q_omega = 0.001; // turn rate spectral density

    // State indices
    static constexpr int PX = 0, PY = 1, PZ = 2;
    static constexpr int V = 3, HDG = 4, PITCH = 5, OMEGA = 6;

    static constexpr arma::uword N = 7;

    StateVec<N> f(const StateVec<N>& x, double dt) const {
        const double v = x(V), h = x(HDG), p = x(PITCH), w = x(OMEGA);
        const double ch = std::cos(h), sh = std::sin(h);
        const double cp = std::cos(p), sp = std::sin(p);

        StateVec<N> xp = x;

        // NED velocity components (spec:L535)
        // vx = v*cos(h)*cos(p), vy = v*sin(h)*cos(p), vz = -v*sin(p)

        const double eps = 1e-8;
        if (std::abs(w) > eps) {
            // Turn: integrate heading rotation
            const double h_new = h + w * dt;
            const double ch_new = std::cos(h_new), sh_new = std::sin(h_new);

            // Position integration with turn
            // Integral of cos(h + w*t) dt from 0 to dt = (sin(h+w*dt) - sin(h)) / w
            // Integral of sin(h + w*t) dt from 0 to dt = (-cos(h+w*dt) + cos(h)) / w
            xp(PX) += v * cp * (sh_new - sh) / w;
            xp(PY) += v * cp * (-ch_new + ch) / w;
            xp(PZ) += -v * sp * dt;

            xp(HDG) = h_new;
        } else {
            // Straight line (Taylor expansion, spec:L535)
            xp(PX) += v * ch * cp * dt;
            xp(PY) += v * sh * cp * dt;
            xp(PZ) += -v * sp * dt;
            xp(HDG) = h + w * dt;
        }

        // Wrap heading to [-pi, pi]
        xp(HDG) = std::fmod(xp(HDG) + detail::kPi, 2.0 * detail::kPi);
        if (xp(HDG) < 0) xp(HDG) += 2.0 * detail::kPi;
        xp(HDG) -= detail::kPi;

        // speed, pitch, omega unchanged
        return xp;
    }

    StateMat<N> F(const StateVec<N>& x, double dt) const {
        const double v = x(V), h = x(HDG), p = x(PITCH), w = x(OMEGA);
        const double ch = std::cos(h), sh = std::sin(h);
        const double cp = std::cos(p), sp = std::sin(p);

        StateMat<N> Fmat;
        Fmat.eye();
        Fmat(HDG, OMEGA) = dt;

        const double eps = 1e-8;
        if (std::abs(w) > eps) {
            const double h_new = h + w * dt;
            const double ch_n = std::cos(h_new), sh_n = std::sin(h_new);

            // d(px)/d(v) = cp * (sh_n - sh) / w
            Fmat(PX, V) = cp * (sh_n - sh) / w;
            // d(px)/d(h) = v*cp * (ch_n - ch) / w
            Fmat(PX, HDG) = v * cp * (ch_n - ch) / w;
            // d(px)/d(p) = -v*sp * (sh_n - sh) / w
            Fmat(PX, PITCH) = -v * sp * (sh_n - sh) / w;
            // d(px)/d(w) = v*cp * (ch_n*dt*w - (sh_n - sh)) / (w*w)
            Fmat(PX, OMEGA) = v * cp * (ch_n * dt - (sh_n - sh) / w) / w;

            Fmat(PY, V) = cp * (-ch_n + ch) / w;
            Fmat(PY, HDG) = v * cp * (sh_n - sh) / w;
            Fmat(PY, PITCH) = -v * sp * (-ch_n + ch) / w;
            Fmat(PY, OMEGA) = v * cp * (sh_n * dt - (-ch_n + ch) / w) / w;
        } else {
            // Straight line Jacobian
            Fmat(PX, V) = ch * cp * dt;
            Fmat(PX, HDG) = -v * sh * cp * dt;
            Fmat(PX, PITCH) = -v * ch * sp * dt;

            Fmat(PY, V) = sh * cp * dt;
            Fmat(PY, HDG) = v * ch * cp * dt;
            Fmat(PY, PITCH) = -v * sh * sp * dt;
        }

        // d(pz)/d(v) = -sp*dt, d(pz)/d(p) = -v*cp*dt
        Fmat(PZ, V) = -sp * dt;
        Fmat(PZ, PITCH) = -v * cp * dt;

        return Fmat;
    }

    // Q(dt) overload uses cached state from last predict (set by filter before calling)
    // This allows uniform Q(dt) calls from filter base while supporting state-dependent Q.
    mutable StateVec<N> cachedState_;

    void cacheState(const StateVec<N>& x) const { cachedState_ = x; }

    StateMat<N> Q(double dt) const {
        return Q(dt, cachedState_);
    }

    // Full Van Loan with state-dependent A_c (spec:L552).
    // expmat returns dynamic arma::mat — result is copied into fixed StateMat<7>.
    StateMat<N> Q(double dt, const StateVec<N>& x) const {
        arma::mat A_c = continuousA(x);
        arma::mat G = arma::zeros(7, 4);
        G(3, 0) = 1.0;
        G(4, 1) = 1.0;
        G(5, 2) = 1.0;
        G(6, 3) = 1.0;

        arma::vec qc = {q_v, q_ang, q_ang, q_omega};
        arma::mat GQG = G * arma::diagmat(qc) * G.t();

        arma::mat Z = arma::zeros(14, 14);
        Z.submat(0, 0, 6, 6) = -A_c * dt;
        Z.submat(0, 7, 6, 13) = GQG * dt;
        Z.submat(7, 7, 13, 13) = A_c.t() * dt;

        arma::mat M = arma::expmat(Z);
        arma::mat Q_dyn = M.submat(7, 7, 13, 13).t() * M.submat(0, 7, 6, 13);
        Q_dyn = (Q_dyn + Q_dyn.t()) / 2.0;

        // Copy dynamic result into fixed type
        StateMat<N> result;
        result = Q_dyn;
        return result;
    }

private:
    StateMat<N> continuousA(const StateVec<N>& x) const {
        // Continuous-time system matrix for Van Loan
        // A_c is the Jacobian of the continuous dynamics dx/dt = g(x)
        const double v = x(V), h = x(HDG), p = x(PITCH);
        const double ch = std::cos(h), sh = std::sin(h);
        const double cp = std::cos(p), sp = std::sin(p);

        StateMat<N> A;
        A.zeros();
        // d(px_dot)/d(v) = cos(h)*cos(p)
        A(PX, V) = ch * cp;
        A(PX, HDG) = -v * sh * cp;
        A(PX, PITCH) = -v * ch * sp;
        A(PY, V) = sh * cp;
        A(PY, HDG) = v * ch * cp;
        A(PY, PITCH) = -v * sh * sp;
        A(PZ, V) = -sp;
        A(PZ, PITCH) = -v * cp;
        A(HDG, OMEGA) = 1.0;
        return A;
    }
};

template <>
struct state_traits<ConstantTurnRate3D<>> {
    static constexpr int kStateDim = 7;
    static constexpr bool kIsCartesianVelocity = false;  // polar velocity
    static constexpr bool kIsAngleSpace = false;

    static std::array<arma::uword, 3> positionIndices() { return {{0, 1, 2}}; }

    // Convert (v, heading, pitch) -> (vx, vy, vz) in NED (spec:L535)
    static arma::vec3 velocity(const arma::vec& x) {
        const double v = x(3), h = x(4), p = x(5);
        return {
            v * std::cos(h) * std::cos(p),
            v * std::sin(h) * std::cos(p),
            -v * std::sin(p)
        };
    }

    // Jacobian of velocity conversion: 3×7
    static arma::mat velocityJacobian(const arma::vec& x) {
        const double v = x(3), h = x(4), p = x(5);
        const double ch = std::cos(h), sh = std::sin(h);
        const double cp = std::cos(p), sp = std::sin(p);

        arma::mat J = arma::zeros(3, 7);
        // d(vx)/d(v) = cos(h)*cos(p)
        J(0, 3) = ch * cp;
        J(0, 4) = -v * sh * cp;
        J(0, 5) = -v * ch * sp;
        // d(vy)/d(v) = sin(h)*cos(p)
        J(1, 3) = sh * cp;
        J(1, 4) = v * ch * cp;
        J(1, 5) = -v * sh * sp;
        // d(vz)/d(v) = -sin(p)
        J(2, 3) = -sp;
        J(2, 5) = -v * cp;
        return J;
    }

    static std::vector<arma::uword> angularStateIndices() { return {4}; }
};

constexpr int state_traits<ConstantTurnRate3D<>>::kStateDim;
constexpr bool state_traits<ConstantTurnRate3D<>>::kIsCartesianVelocity;
constexpr bool state_traits<ConstantTurnRate3D<>>::kIsAngleSpace;

}  // namespace stt

#endif  // STT_MODELS_MOTION_CONSTANT_TURN_RATE_HPP

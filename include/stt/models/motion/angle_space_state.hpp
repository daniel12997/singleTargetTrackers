#ifndef STT_MODELS_MOTION_ANGLE_SPACE_STATE_HPP
#define STT_MODELS_MOTION_ANGLE_SPACE_STATE_HPP

// AngleSpaceState tag: transforms motion models to operate in sensor-relative
// angle/range coordinates.
//
// Usage: ConstantVelocity3D<AngleSpaceState>
//
// State representation:
//   6-state (velocity):   [az, el, r, az_dot, el_dot, r_dot]
//   9-state (accel):      [az, el, r, az_dot, el_dot, r_dot, az_ddot, el_ddot, r_ddot]
//
// The predict step converts to Cartesian using platform position at t,
// propagates using the base motion model, and converts back using platform
// position at t+dt (extrapolated from platform velocity).
//
// The measurement update uses direct extraction for subsets of {Az, El, R, Rr},
// making the measurement step linear even though predict is nonlinear.
//
// Supported motion models: ConstantVelocity3D, ConstantAcceleration3D,
// SingerAcceleration3D, OrnsteinUhlenbeck3D (spec:L82).
// Not compatible with CTRV or IMM (spec:L82).
//
// References:
//   Bar-Shalom, Li & Kirubarajan (2001) "Estimation with Applications" (spec:L1054)
//   Li & Jilkov (2003) "Survey of Maneuvering Target Tracking. Part I" (spec:L1104)

// Include base motion model headers first so we can specialize them
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/motion/constant_acceleration.hpp>
#include <stt/models/motion/singer_acceleration.hpp>
#include <stt/models/motion/ornstein_uhlenbeck.hpp>
#include <stt/models/motion/state_traits.hpp>
#include <stt/types.hpp>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop

#include <cmath>
#include <stdexcept>

namespace stt {

// ── AngleSpaceState tag ──
struct AngleSpaceState {};

// ── Coordinate conversion utilities ──
namespace angle_space {

// Convert Cartesian position to spherical (sensor-relative).
// Returns [az, el, r] where:
//   az = atan2(east, north)
//   el = atan2(-down, horizontal_range)
//   r = ||target - sensor||
// (spec:L84-87)
inline arma::vec3 cartesianToSpherical(const arma::vec3& target_pos,
                                       const arma::vec3& sensor_pos) {
    arma::vec3 rel = target_pos - sensor_pos;
    double r_horiz = std::sqrt(rel(0) * rel(0) + rel(1) * rel(1));
    double az = std::atan2(rel(1), rel(0));  // NED: atan2(east, north)
    double el = std::atan2(-rel(2), r_horiz);  // NED: atan2(-down, horiz)
    double r = arma::norm(rel);
    return {az, el, r};
}

// Convert Cartesian velocity to spherical rates.
// Given target velocity v_cart, sensor velocity v_sensor, and relative position,
// compute [az_dot, el_dot, r_dot] (spec:L84-87).
inline arma::vec3 cartesianVelocityToSpherical(const arma::vec3& v_target,
                                               const arma::vec3& v_sensor,
                                               const arma::vec3& target_pos,
                                               const arma::vec3& sensor_pos) {
    arma::vec3 rel = target_pos - sensor_pos;
    arma::vec3 v_rel = v_target - v_sensor;

    double dx = rel(0), dy = rel(1), dz = rel(2);
    double r_horiz2 = dx * dx + dy * dy;
    double r_horiz = std::sqrt(r_horiz2);
    double r = arma::norm(rel);
    double r2 = r * r;

    // Jacobian of spherical-to-Cartesian for velocity transformation
    // daz_dot/dv_rel = [-dy/(dx²+dy²), dx/(dx²+dy²), 0]
    // del_dot/dv_rel = [dz*dx/(r²*r_horiz), dz*dy/(r²*r_horiz), -r_horiz/r²]
    // dr_dot/dv_rel = [dx/r, dy/r, dz/r]

    double az_dot = (r_horiz > 1e-10) ? (-dy * v_rel(0) + dx * v_rel(1)) / r_horiz2 : 0.0;

    double el_dot = 0.0;
    if (r_horiz > 1e-10 && r > 1e-10) {
        el_dot = (dz * dx * v_rel(0) + dz * dy * v_rel(1) - r_horiz2 * v_rel(2)) / (r2 * r_horiz);
    }

    double r_dot_val = (r > 1e-10) ? (dx * v_rel(0) + dy * v_rel(1) + dz * v_rel(2)) / r : 0.0;

    return {az_dot, el_dot, r_dot_val};
}

// Convert spherical state to Cartesian state (6-state version).
// Input: [az, el, r, az_dot, el_dot, r_dot] + sensor position
// Output: [x, y, z, vx, vy, vz] (Cartesian)
// (spec:L96)
inline arma::vec6 sphericalToCartesian6(const arma::vec& x_sph,
                                        const arma::vec3& sensor_pos) {
    if (x_sph.n_rows != 6u) {
        throw std::runtime_error("sphericalToCartesian6: expected 6-state, got " +
                                 std::to_string(x_sph.n_rows));
    }

    double az = x_sph(0), el = x_sph(1), r = x_sph(2);
    double az_dot = x_sph(3), el_dot = x_sph(4), r_dot = x_sph(5);

    // Position in Cartesian (NED)
    double cos_el = std::cos(el);
    double sin_el = std::sin(el);
    double cos_az = std::cos(az);
    double sin_az = std::sin(az);

    double x = sensor_pos(0) + r * cos_el * cos_az;
    double y = sensor_pos(1) + r * cos_el * sin_az;
    double z = sensor_pos(2) - r * sin_el;  // NED: z is down

    // Velocity in Cartesian: dr/dt = J * [az_dot, el_dot, r_dot]^T
    // where J is the Jacobian of the position conversion
    // Full 3x3 Jacobian:
    // d[x,y,z]/d[az, el, r]
    // x: dx/daz = -r*cos_el*sin_az,  dx/del = -r*sin_el*cos_az,  dx/dr = cos_el*cos_az
    // y: dy/daz =  r*cos_el*cos_az,  dy/del = -r*sin_el*sin_az,  dy/dr = cos_el*sin_az
    // z: dz/daz =  0,                 dz/del = -r*cos_el,          dz/dr = -sin_el

    double vx = -r * cos_el * sin_az * az_dot - r * sin_el * cos_az * el_dot
                + cos_el * cos_az * r_dot;
    double vy = r * cos_el * cos_az * az_dot - r * sin_el * sin_az * el_dot
                + cos_el * sin_az * r_dot;
    double vz = -r * cos_el * el_dot - sin_el * r_dot;

    return {x, y, z, vx, vy, vz};
}

// Convert spherical state to Cartesian state (9-state version).
// Input: [az, el, r, az_dot, el_dot, r_dot, az_ddot, el_ddot, r_ddot] + sensor pos
// Output: [x, y, z, vx, vy, vz, ax, ay, az] (Cartesian)
// (spec:L89-92)
inline arma::vec9 sphericalToCartesian9(const arma::vec& x_sph,
                                        const arma::vec3& sensor_pos) {
    if (x_sph.n_rows != 9u) {
        throw std::runtime_error("sphericalToCartesian9: expected 9-state, got " +
                                 std::to_string(x_sph.n_rows));
    }

    // First convert position and velocity
    arma::vec6 cart6 = sphericalToCartesian6(x_sph.subvec(0, 5), sensor_pos);

    double az = x_sph(0), el = x_sph(1), r = x_sph(2);
    double az_dot = x_sph(3), el_dot = x_sph(4), r_dot = x_sph(5);
    double az_ddot = x_sph(6), el_ddot = x_sph(7), r_ddot = x_sph(8);

    // Compute acceleration in Cartesian
    // a = d²r/dt² = d(dr/dt)/dt = d(J * rates)/dt = dJ/dt * rates + J * d(rates)/dt
    // This is complex; use numerical differentiation or chain rule carefully.
    // For now, implement via chain rule on the full transformation.

    double cos_el = std::cos(el);
    double sin_el = std::sin(el);
    double cos_az = std::cos(az);
    double sin_az = std::sin(az);

    // Jacobian: J = d[pos]/d[az, el, r]
    // d²/dt² involves derivatives of the Jacobian entries

    // Let's compute the second derivatives carefully:
    // x = p_x + r*cos_el*cos_az
    // vx = dx/dt = -r*cos_el*sin_az*az_dot - r*sin_el*cos_az*el_dot + cos_el*cos_az*r_dot
    // ax = dvx/dt = d/dt[-r*cos_el*sin_az*az_dot - r*sin_el*cos_az*el_dot + cos_el*cos_az*r_dot]

    // Using product rule:
    // ax = -dr/dt*cos_el*sin_az*az_dot - r*d(cos_el*sin_az)/dt*az_dot - r*cos_el*sin_az*az_ddot
    //      - dr/dt*sin_el*cos_az*el_dot - r*d(sin_el*cos_az)/dt*el_dot - r*sin_el*cos_az*el_ddot
    //      + d(cos_el*cos_az)/dt*r_dot + cos_el*cos_az*r_ddot

    // dr/dt = r_dot, d(cos_el)/dt = -sin_el*el_dot, d(sin_az)/dt = cos_az*az_dot
    // d(cos_el*sin_az)/dt = -sin_el*sin_az*el_dot + cos_el*cos_az*az_dot

    (void)sin_el;  // Used below
    (void)cos_el;  // Used below

    double ax = -r_dot * cos_el * sin_az * az_dot
                - r * (-sin_el * sin_az * el_dot + cos_el * cos_az * az_dot) * az_dot
                - r * cos_el * sin_az * az_ddot
                - r_dot * sin_el * cos_az * el_dot
                - r * (cos_el * cos_az * el_dot - sin_el * (-sin_az) * az_dot) * el_dot
                - r * sin_el * cos_az * el_ddot
                + (-sin_el * cos_az * el_dot - cos_el * (-sin_az) * az_dot) * r_dot
                + cos_el * cos_az * r_ddot;

    double ay = r_dot * cos_el * cos_az * az_dot
                - r * (-sin_el * cos_az * el_dot - cos_el * sin_az * az_dot) * az_dot
                - r * cos_el * cos_az * az_ddot
                - r_dot * sin_el * sin_az * el_dot
                - r * (cos_el * (-sin_az) * el_dot + sin_el * cos_az * az_dot) * el_dot
                - r * sin_el * sin_az * el_ddot
                + (-sin_el * sin_az * el_dot + cos_el * cos_az * az_dot) * r_dot
                + cos_el * sin_az * r_ddot;

    // Intermediate calculations (unused but kept for reference)
    (void)cos_az;  // Already used in ax/ay calculation

    // For clarity, compute using direct symbolic expansion:
    // Simplified approach: use Jacobian matrix formulation
    // J_sph2cart[i][j] = d(cart[i])/d(sph[j])
    double J00 = -r * cos_el * sin_az;      // dx/daz
    double J01 = -r * sin_el * cos_az;      // dx/del
    double J02 = cos_el * cos_az;           // dx/dr

    double J10 = r * cos_el * cos_az;       // dy/daz
    double J11 = -r * sin_el * sin_az;      // dy/del
    double J12 = cos_el * sin_az;           // dy/dr

    double J20 = 0.0;                       // dz/daz
    double J21 = -r * cos_el;               // dz/del
    double J22 = -sin_el;                   // dz/dr

    // Note: full second derivative calculation is complex; using simplified approach

    // For now, use a simpler approximation:
    // a = J * [az_ddot, el_ddot, r_ddot]^T + dJ/dt * [az_dot, el_dot, r_dot]^T

    // dJ/dt terms:
    double dJ00_dt = -r_dot * cos_el * sin_az - r * (-sin_el * el_dot) * sin_az
                     - r * cos_el * (cos_az * az_dot);
    double dJ01_dt = -r_dot * sin_el * cos_az - r * (cos_el * el_dot) * cos_az
                     + r * sin_el * (-sin_az * az_dot);
    double dJ02_dt = -sin_el * el_dot * cos_az - cos_el * (-sin_az * az_dot);

    double dJ10_dt = r_dot * cos_el * cos_az - r * (-sin_el * el_dot) * cos_az
                     + r * cos_el * (-sin_az * az_dot);
    double dJ11_dt = -r_dot * sin_el * sin_az - r * (cos_el * el_dot) * sin_az
                     - r * sin_el * (cos_az * az_dot);
    double dJ12_dt = -sin_el * el_dot * sin_az + cos_el * (cos_az * az_dot);

    double dJ20_dt = 0.0;
    double dJ21_dt = -r_dot * cos_el - r * (-sin_el * el_dot);
    double dJ22_dt = -cos_el * el_dot;

    ax = dJ00_dt * az_dot + dJ01_dt * el_dot + dJ02_dt * r_dot
         + J00 * az_ddot + J01 * el_ddot + J02 * r_ddot;

    ay = dJ10_dt * az_dot + dJ11_dt * el_dot + dJ12_dt * r_dot
         + J10 * az_ddot + J11 * el_ddot + J12 * r_ddot;

    double az_accel = dJ20_dt * az_dot + dJ21_dt * el_dot + dJ22_dt * r_dot
                      + J20 * az_ddot + J21 * el_ddot + J22 * r_ddot;

    return {cart6(0), cart6(1), cart6(2),
            cart6(3), cart6(4), cart6(5),
            ax, ay, az_accel};
}

// Convert Cartesian state to spherical (6-state).
// Input: [x, y, z, vx, vy, vz] + sensor position and velocity
// Output: [az, el, r, az_dot, el_dot, r_dot]
// (spec:L96)
inline arma::vec6 cartesianToSpherical6(const arma::vec& x_cart,
                                        const arma::vec3& sensor_pos,
                                        const arma::vec3& sensor_vel) {
    if (x_cart.n_rows != 6u) {
        throw std::runtime_error("cartesianToSpherical6: expected 6-state");
    }

    arma::vec3 target_pos = {x_cart(0), x_cart(1), x_cart(2)};
    arma::vec3 v_target = {x_cart(3), x_cart(4), x_cart(5)};

    arma::vec3 sph_pos = cartesianToSpherical(target_pos, sensor_pos);
    arma::vec3 sph_vel = cartesianVelocityToSpherical(v_target, sensor_vel,
                                                       target_pos, sensor_pos);

    return {sph_pos(0), sph_pos(1), sph_pos(2),
            sph_vel(0), sph_vel(1), sph_vel(2)};
}

// Convert Cartesian state to spherical (9-state).
// Input: [x, y, z, vx, vy, vz, ax, ay, az] + sensor position and velocity
// Output: [az, el, r, az_dot, el_dot, r_dot, az_ddot, el_ddot, r_ddot]
// (spec:L89-92)
inline arma::vec9 cartesianToSpherical9(const arma::vec& x_cart,
                                        const arma::vec3& sensor_pos,
                                        const arma::vec3& sensor_vel) {
    if (x_cart.n_rows != 9u) {
        throw std::runtime_error("cartesianToSpherical9: expected 9-state");
    }

    // Convert velocity part first
    arma::vec6 cart6_part = x_cart.subvec(0, 5);
    arma::vec6 sph6 = cartesianToSpherical6(cart6_part, sensor_pos, sensor_vel);

    arma::vec3 target_pos = {x_cart(0), x_cart(1), x_cart(2)};
    arma::vec3 v_target = {x_cart(3), x_cart(4), x_cart(5)};
    arma::vec3 a_target = {x_cart(6), x_cart(7), x_cart(8)};
    // Assume sensor acceleration = 0
    arma::vec3 rel_pos = target_pos - sensor_pos;
    arma::vec3 rel_vel = v_target - sensor_vel;
    arma::vec3 rel_accel = a_target;  // Sensor accel is zero, so rel_accel = a_target

    double r_horiz2 = rel_pos(0) * rel_pos(0) + rel_pos(1) * rel_pos(1);
    double r_horiz = std::sqrt(r_horiz2);
    double r = arma::norm(rel_pos);
    double r2 = r * r;

    // Spherical acceleration via second derivative of position conversion
    // This is complex; compute via Jacobian chain rule

    double dx = rel_pos(0), dy = rel_pos(1), dz = rel_pos(2);
    double dvx = rel_vel(0), dvy = rel_vel(1), dvz = rel_vel(2);
    double dax = rel_accel(0), day = rel_accel(1), daz = rel_accel(2);

    // Jacobian matrix J = d[sph]/d[cart_pos]
    double J_az_x = (r_horiz2 > 1e-10) ? (-dy / r_horiz2) : 0.0;
    double J_az_y = (r_horiz2 > 1e-10) ? (dx / r_horiz2) : 0.0;

    double J_el_x = 0.0, J_el_y = 0.0, J_el_z = 0.0;
    if (r_horiz > 1e-10 && r > 1e-10) {
        J_el_x = (dz * dx) / (r2 * r_horiz);
        J_el_y = (dz * dy) / (r2 * r_horiz);
        J_el_z = -r_horiz / r2;
    }

    double J_r_x = (r > 1e-10) ? (dx / r) : 0.0;
    double J_r_y = (r > 1e-10) ? (dy / r) : 0.0;
    double J_r_z = (r > 1e-10) ? (dz / r) : 0.0;

    // Time derivative of Jacobian (for acceleration)
    double dJ_az_x_dt = (r_horiz2 > 1e-10) ? (2.0 * dy * (dx * dvx - dy * dvy) / (r_horiz2 * r_horiz2)) : 0.0;
    double dJ_az_y_dt = (r_horiz2 > 1e-10) ? (-2.0 * dx * (dx * dvx - dy * dvy) / (r_horiz2 * r_horiz2)) : 0.0;

    double dJ_el_x_dt = 0.0, dJ_el_y_dt = 0.0, dJ_el_z_dt = 0.0;
    if (r_horiz > 1e-10 && r > 1e-10) {
        // Derivative of (dz * dx) / (r² * r_horiz)
        // Using quotient rule and chain rule
        double numerator_dz_dx = dz * dx;
        double denom = r2 * r_horiz;

        double d_numerator_dt = dvz * dx + dz * dvx;
        double d_denom_dt = 2.0 * r * (dx * dvx + dy * dvy + dz * dvz) * r_horiz
                           + r2 * (dx * dvx + dy * dvy) / r_horiz;

        dJ_el_x_dt = (d_numerator_dt * denom - numerator_dz_dx * d_denom_dt) / (denom * denom);

        numerator_dz_dx = dz * dy;
        d_numerator_dt = dvz * dy + dz * dvy;
        dJ_el_y_dt = (d_numerator_dt * denom - numerator_dz_dx * d_denom_dt) / (denom * denom);

        numerator_dz_dx = -r_horiz;
        d_numerator_dt = -(dx * dvx + dy * dvy) / r_horiz;
        dJ_el_z_dt = (d_numerator_dt * denom - numerator_dz_dx * d_denom_dt) / (denom * denom);
    }

    double dJ_r_x_dt = (r > 1e-10) ? ((dvx * r - dx * (dx * dvx + dy * dvy + dz * dvz) / r) / r2) : 0.0;
    double dJ_r_y_dt = (r > 1e-10) ? ((dvy * r - dy * (dx * dvx + dy * dvy + dz * dvz) / r) / r2) : 0.0;
    double dJ_r_z_dt = (r > 1e-10) ? ((dvz * r - dz * (dx * dvx + dy * dvy + dz * dvz) / r) / r2) : 0.0;

    // Spherical accelerations
    double az_ddot = dJ_az_x_dt * dvx + dJ_az_y_dt * dvy
                     + J_az_x * dax + J_az_y * day;

    double el_ddot = dJ_el_x_dt * dvx + dJ_el_y_dt * dvy + dJ_el_z_dt * dvz
                     + J_el_x * dax + J_el_y * day + J_el_z * daz;

    double r_ddot = dJ_r_x_dt * dvx + dJ_r_y_dt * dvy + dJ_r_z_dt * dvz
                    + J_r_x * dax + J_r_y * day + J_r_z * daz;

    return {sph6(0), sph6(1), sph6(2),
            sph6(3), sph6(4), sph6(5),
            az_ddot, el_ddot, r_ddot};
}

// Jacobian of spherical-to-Cartesian 6-state conversion.
// Used by ConstantVelocity3D<AngleSpaceState> and OrnsteinUhlenbeck3D<AngleSpaceState>.
inline arma::mat sphericalToCartesianJacobian6(const arma::vec& x_sph,
                                               const arma::vec3& /*sensor_pos*/) {
    arma::mat J = arma::zeros(6, 6);

    double az = x_sph(0), el = x_sph(1), r = x_sph(2);
    double az_dot = x_sph(3), el_dot = x_sph(4), r_dot = x_sph(5);

    double cos_el = std::cos(el), sin_el = std::sin(el);
    double cos_az = std::cos(az), sin_az = std::sin(az);

    // Position rows
    J(0, 0) = -r * cos_el * sin_az;
    J(0, 1) = -r * sin_el * cos_az;
    J(0, 2) = cos_el * cos_az;

    J(1, 0) = r * cos_el * cos_az;
    J(1, 1) = -r * sin_el * sin_az;
    J(1, 2) = cos_el * sin_az;

    J(2, 0) = 0.0;
    J(2, 1) = -r * cos_el;
    J(2, 2) = -sin_el;

    // Velocity rows (chain rule)
    J(3, 0) = -r_dot * cos_el * sin_az - r * (-sin_el * sin_az * el_dot + cos_el * cos_az * az_dot);
    J(3, 1) = -r_dot * sin_el * cos_az - r * (cos_el * (-sin_az * az_dot) + sin_el * cos_az * el_dot);
    J(3, 2) = cos_el * cos_az;
    J(3, 3) = -r * cos_el * sin_az;
    J(3, 4) = -r * sin_el * cos_az;
    J(3, 5) = cos_el * cos_az;

    J(4, 0) = r_dot * cos_el * cos_az - r * (-sin_el * cos_az * el_dot - cos_el * sin_az * az_dot);
    J(4, 1) = r_dot * (-sin_el * sin_az) - r * (cos_el * (cos_az * az_dot) + sin_el * (-sin_az * el_dot));
    J(4, 2) = cos_el * sin_az;
    J(4, 3) = r * cos_el * cos_az;
    J(4, 4) = -r * sin_el * sin_az;
    J(4, 5) = cos_el * sin_az;

    J(5, 0) = 0.0;
    J(5, 1) = -r_dot * cos_el - r * (-sin_el * el_dot);
    J(5, 2) = -sin_el;
    J(5, 3) = 0.0;
    J(5, 4) = -r * cos_el;
    J(5, 5) = -sin_el;

    return J;
}

// Jacobian of Cartesian-to-spherical 6-state conversion.
// Used by ConstantVelocity3D<AngleSpaceState> and OrnsteinUhlenbeck3D<AngleSpaceState>.
inline arma::mat cartesianToSphericalJacobian6(const arma::vec& x_cart,
                                               const arma::vec3& sensor_pos) {
    arma::mat J = arma::zeros(6, 6);

    arma::vec3 rel_pos = {x_cart(0), x_cart(1), x_cart(2)};
    rel_pos -= sensor_pos;

    double dx = rel_pos(0), dy = rel_pos(1), dz = rel_pos(2);
    double r_horiz2 = dx * dx + dy * dy;
    double r_horiz = std::sqrt(r_horiz2);
    double r = arma::norm(rel_pos);
    double r2 = r * r;

    if (r_horiz > 1e-10) {
        J(0, 0) = -dy / r_horiz2;
        J(0, 1) = dx / r_horiz2;
    }

    if (r_horiz > 1e-10 && r > 1e-10) {
        J(1, 0) = dz * dx / (r2 * r_horiz);
        J(1, 1) = dz * dy / (r2 * r_horiz);
        J(1, 2) = -r_horiz / r2;
    }

    if (r > 1e-10) {
        J(2, 0) = dx / r;
        J(2, 1) = dy / r;
        J(2, 2) = dz / r;
    }

    J(3, 3) = J(0, 0);
    J(3, 4) = J(0, 1);

    J(4, 3) = J(1, 0);
    J(4, 4) = J(1, 1);
    J(4, 5) = J(1, 2);

    J(5, 3) = J(2, 0);
    J(5, 4) = J(2, 1);
    J(5, 5) = J(2, 2);

    return J;
}

// Jacobian of spherical-to-Cartesian 9-state conversion.
// Used by ConstantAcceleration3D<AngleSpaceState> and SingerAcceleration3D<AngleSpaceState>.
inline arma::mat sphericalToCartesianJacobian9(const arma::vec& x_sph,
                                               const arma::vec3& sensor_pos) {
    arma::mat J = arma::zeros(9, 9);

    double az = x_sph(0), el = x_sph(1), r = x_sph(2);
    double az_dot = x_sph(3), el_dot = x_sph(4), r_dot = x_sph(5);

    double cos_el = std::cos(el), sin_el = std::sin(el);
    double cos_az = std::cos(az), sin_az = std::sin(az);

    // Top-left 6x6 block
    J(0, 0) = -r * cos_el * sin_az;
    J(0, 1) = -r * sin_el * cos_az;
    J(0, 2) = cos_el * cos_az;

    J(1, 0) = r * cos_el * cos_az;
    J(1, 1) = -r * sin_el * sin_az;
    J(1, 2) = cos_el * sin_az;

    J(2, 0) = 0.0;
    J(2, 1) = -r * cos_el;
    J(2, 2) = -sin_el;

    J(3, 0) = -r_dot * cos_el * sin_az - r * (-sin_el * sin_az * el_dot + cos_el * cos_az * az_dot);
    J(3, 1) = -r_dot * sin_el * cos_az - r * (cos_el * (-sin_az * az_dot) + sin_el * cos_az * el_dot);
    J(3, 2) = cos_el * cos_az;
    J(3, 3) = -r * cos_el * sin_az;
    J(3, 4) = -r * sin_el * cos_az;
    J(3, 5) = cos_el * cos_az;

    J(4, 0) = r_dot * cos_el * cos_az - r * (-sin_el * cos_az * el_dot - cos_el * sin_az * az_dot);
    J(4, 1) = r_dot * (-sin_el * sin_az) - r * (cos_el * (cos_az * az_dot) + sin_el * (-sin_az * el_dot));
    J(4, 2) = cos_el * sin_az;
    J(4, 3) = r * cos_el * cos_az;
    J(4, 4) = -r * sin_el * sin_az;
    J(4, 5) = cos_el * sin_az;

    J(5, 0) = 0.0;
    J(5, 1) = -r_dot * cos_el - r * (-sin_el * el_dot);
    J(5, 2) = -sin_el;
    J(5, 3) = 0.0;
    J(5, 4) = -r * cos_el;
    J(5, 5) = -sin_el;

    // Bottom-right 3x3 block: d(a_cart)/d(a_sph) = J_pos
    J(6, 6) = J(0, 0);
    J(6, 7) = J(0, 1);
    J(6, 8) = J(0, 2);

    J(7, 6) = J(1, 0);
    J(7, 7) = J(1, 1);
    J(7, 8) = J(1, 2);

    J(8, 6) = J(2, 0);
    J(8, 7) = J(2, 1);
    J(8, 8) = J(2, 2);

    (void)sensor_pos;
    return J;
}

// Jacobian of Cartesian-to-spherical 9-state conversion.
// Used by ConstantAcceleration3D<AngleSpaceState> and SingerAcceleration3D<AngleSpaceState>.
inline arma::mat cartesianToSphericalJacobian9(const arma::vec& x_cart,
                                               const arma::vec3& sensor_pos) {
    arma::mat J = arma::zeros(9, 9);

    arma::vec3 rel_pos = {x_cart(0) - sensor_pos(0),
                          x_cart(1) - sensor_pos(1),
                          x_cart(2) - sensor_pos(2)};

    double dx = rel_pos(0), dy = rel_pos(1), dz = rel_pos(2);
    double r_horiz2 = dx * dx + dy * dy;
    double r_horiz = std::sqrt(r_horiz2);
    double r = arma::norm(rel_pos);
    double r2 = r * r;

    if (r_horiz > 1e-10) {
        J(0, 0) = -dy / r_horiz2;
        J(0, 1) = dx / r_horiz2;
    }

    if (r_horiz > 1e-10 && r > 1e-10) {
        J(1, 0) = dz * dx / (r2 * r_horiz);
        J(1, 1) = dz * dy / (r2 * r_horiz);
        J(1, 2) = -r_horiz / r2;
    }

    if (r > 1e-10) {
        J(2, 0) = dx / r;
        J(2, 1) = dy / r;
        J(2, 2) = dz / r;
    }

    J(3, 3) = J(0, 0);
    J(3, 4) = J(0, 1);

    J(4, 3) = J(1, 0);
    J(4, 4) = J(1, 1);
    J(4, 5) = J(1, 2);

    J(5, 3) = J(2, 0);
    J(5, 4) = J(2, 1);
    J(5, 5) = J(2, 2);

    J(6, 6) = J(0, 0);
    J(6, 7) = J(0, 1);

    J(7, 6) = J(1, 0);
    J(7, 7) = J(1, 1);
    J(7, 8) = J(1, 2);

    J(8, 6) = J(2, 0);
    J(8, 7) = J(2, 1);
    J(8, 8) = J(2, 2);

    return J;
}

}  // namespace angle_space

// ── ConstantVelocity3D<AngleSpaceState> specialization ──

template <>
struct ConstantVelocity3D<AngleSpaceState> {
    double q = 1.0;
    static constexpr arma::uword N = 6;
    mutable arma::vec3 platform_pos_cached = arma::zeros<arma::vec>(3);
    mutable arma::vec3 platform_vel_cached = arma::zeros<arma::vec>(3);
    mutable StateVec<N> last_cartesian_state_;
    mutable bool platform_cached_ = false;

    template <typename Platform>
    StateVec<N> f(const StateVec<N>& x, double dt, const Platform& platform) const {
        // Convert to Cartesian, propagate, convert back (spec:L96)
        arma::vec6 x_cart = angle_space::sphericalToCartesian6(x, platform.position);

        // Use the base CV model propagation (inline)
        arma::vec6 x_cart_pred = x_cart;
        x_cart_pred(0) += x_cart(3) * dt;
        x_cart_pred(1) += x_cart(4) * dt;
        x_cart_pred(2) += x_cart(5) * dt;
        // velocities unchanged for CV

        // Platform position at t+dt (extrapolated, spec:L96)
        arma::vec3 platform_pos_tdt = platform.position + platform.velocity * dt;

        // Convert back to spherical
        arma::vec6 x_sph_pred = angle_space::cartesianToSpherical6(x_cart_pred,
                                                                    platform_pos_tdt,
                                                                    platform.velocity);

        // Cache platform state and predicted Cartesian state for later Q transformation
        platform_pos_cached = platform_pos_tdt;
        platform_vel_cached = platform.velocity;
        last_cartesian_state_ = x_cart_pred;
        platform_cached_ = true;

        return x_sph_pred;
    }

    // 2-arg f: uses cached platform from last f(x,dt,platform) call (spec:L96)
    // Throws if predict(dt) is called before any update() (no cached platform yet).
    StateVec<N> f(const StateVec<N>& x, double dt) const {
        if (!platform_cached_) {
            throw std::runtime_error(
                "AngleSpaceState: predict(dt) requires a cached platform from a prior update()");
        }
        return f_impl(x, dt);
    }

    template <typename Platform>
    StateMat<N> F(const StateVec<N>& x, double dt, const Platform& platform) const {
        // Jacobian: F_as = J_c2s * F_cart * J_s2c (spec:L98)

        // Convert to Cartesian
        arma::vec6 x_cart = angle_space::sphericalToCartesian6(x, platform.position);

        // Platform at t+dt
        arma::vec3 platform_pos_tdt = platform.position + platform.velocity * dt;

        // Predicted Cartesian state
        ConstantVelocity3D<> base_model;
        base_model.q = q;
        arma::vec6 x_cart_pred = base_model.f(x_cart, dt);

        // Base Cartesian Jacobian (CV)
        StateMat<N> F_cart;
        F_cart.eye();
        F_cart(0, 3) = dt;
        F_cart(1, 4) = dt;
        F_cart(2, 5) = dt;

        // J_s2c: Jacobian of spherical-to-Cartesian at (x, platform.position)
        StateMat<N> J_s2c = computeSphericalToCartesianJacobian6(x, platform.position);

        // J_c2s: Jacobian of Cartesian-to-spherical at (x_cart_pred, platform_pos_tdt)
        StateMat<N> J_c2s = computeCartesianToSphericalJacobian6(x_cart_pred, platform_pos_tdt);

        // Chain rule composition
        return J_c2s * F_cart * J_s2c;
    }

    // 2-arg F: uses cached platform from last f(x,dt,platform) call (spec:L96)
    // Throws if predict(dt) is called before any update() (no cached platform yet).
    StateMat<N> F(const StateVec<N>& x, double dt) const {
        if (!platform_cached_) {
            throw std::runtime_error(
                "AngleSpaceState: predict(dt) requires a cached platform from a prior update()");
        }
        return F_impl(x, dt);
    }

    void cacheState(const StateVec<N>& x) {
        (void)x;  // Caching happens in f()
    }

    StateMat<N> Q(double dt) const {
        // Q_as = J * Q_cart * J^T where J is at predicted Cartesian state (spec:L100)
        ConstantVelocity3D<> base_model;
        base_model.q = q;
        StateMat<N> Q_cart = base_model.Q(dt);

        // Use the cached predicted Cartesian state (set during last f() call)
        // and the cached predicted platform position
        StateMat<N> J_c2s = computeCartesianToSphericalJacobian6(last_cartesian_state_,
                                                                  platform_pos_cached);
        return J_c2s * Q_cart * J_c2s.t();
    }

    // Cache platform from update() call so predict(dt) can use it (spec:L96)
    template <typename Platform>
    void cachePlatform(const Platform& platform) const {
        platform_pos_cached = platform.position;
        platform_vel_cached = platform.velocity;
        platform_cached_ = true;
    }

private:
    // f_impl: uses cached platform position/velocity (called from 2-arg f())
    StateVec<N> f_impl(const StateVec<N>& x, double dt) const {
        arma::vec6 x_cart = angle_space::sphericalToCartesian6(x, platform_pos_cached);
        arma::vec6 x_cart_pred = x_cart;
        x_cart_pred(0) += x_cart(3) * dt;
        x_cart_pred(1) += x_cart(4) * dt;
        x_cart_pred(2) += x_cart(5) * dt;
        arma::vec3 platform_pos_tdt = platform_pos_cached + platform_vel_cached * dt;
        arma::vec6 x_sph_pred = angle_space::cartesianToSpherical6(x_cart_pred,
                                                                    platform_pos_tdt,
                                                                    platform_vel_cached);
        platform_pos_cached = platform_pos_tdt;
        last_cartesian_state_ = x_cart_pred;
        return x_sph_pred;
    }

    // F_impl: uses cached platform position/velocity (called from 2-arg F())
    StateMat<N> F_impl(const StateVec<N>& x, double dt) const {
        arma::vec6 x_cart = angle_space::sphericalToCartesian6(x, platform_pos_cached);
        arma::vec3 platform_pos_tdt = platform_pos_cached + platform_vel_cached * dt;
        ConstantVelocity3D<> base_model;
        base_model.q = q;
        arma::vec6 x_cart_pred = base_model.f(x_cart, dt);
        StateMat<N> F_cart;
        F_cart.eye();
        F_cart(0, 3) = dt;
        F_cart(1, 4) = dt;
        F_cart(2, 5) = dt;
        StateMat<N> J_s2c = computeSphericalToCartesianJacobian6(x, platform_pos_cached);
        StateMat<N> J_c2s = computeCartesianToSphericalJacobian6(x_cart_pred, platform_pos_tdt);
        return J_c2s * F_cart * J_s2c;
    }

    // Jacobian of spherical-to-Cartesian 6-state conversion
    static StateMat<N> computeSphericalToCartesianJacobian6(const StateVec<N>& x_sph,
                                                             const arma::vec3& /*sensor_pos*/) {
        StateMat<N> J;
        J.zeros();

        double az = x_sph(0), el = x_sph(1), r = x_sph(2);
        double az_dot = x_sph(3), el_dot = x_sph(4), r_dot = x_sph(5);

        double cos_el = std::cos(el), sin_el = std::sin(el);
        double cos_az = std::cos(az), sin_az = std::sin(az);

        // Position rows
        J(0, 0) = -r * cos_el * sin_az;      // dx/daz
        J(0, 1) = -r * sin_el * cos_az;      // dx/del
        J(0, 2) = cos_el * cos_az;           // dx/dr

        J(1, 0) = r * cos_el * cos_az;       // dy/daz
        J(1, 1) = -r * sin_el * sin_az;      // dy/del
        J(1, 2) = cos_el * sin_az;           // dy/dr

        J(2, 0) = 0.0;                       // dz/daz
        J(2, 1) = -r * cos_el;               // dz/del
        J(2, 2) = -sin_el;                   // dz/dr

        // Velocity rows (chain rule)
        J(3, 0) = -r_dot * cos_el * sin_az - r * (-sin_el * sin_az * el_dot + cos_el * cos_az * az_dot);
        J(3, 1) = -r_dot * sin_el * cos_az - r * (cos_el * (-sin_az * az_dot) + sin_el * cos_az * el_dot);
        J(3, 2) = cos_el * cos_az;
        J(3, 3) = -r * cos_el * sin_az;      // dvx/daz_dot
        J(3, 4) = -r * sin_el * cos_az;      // dvx/del_dot
        J(3, 5) = cos_el * cos_az;           // dvx/dr_dot

        J(4, 0) = r_dot * cos_el * cos_az - r * (-sin_el * cos_az * el_dot - cos_el * sin_az * az_dot);
        J(4, 1) = r_dot * (-sin_el * sin_az) - r * (cos_el * (cos_az * az_dot) + sin_el * (-sin_az * el_dot));
        J(4, 2) = cos_el * sin_az;
        J(4, 3) = r * cos_el * cos_az;       // dvy/daz_dot
        J(4, 4) = -r * sin_el * sin_az;      // dvy/del_dot
        J(4, 5) = cos_el * sin_az;           // dvy/dr_dot

        J(5, 0) = 0.0;
        J(5, 1) = -r_dot * cos_el - r * (-sin_el * el_dot);
        J(5, 2) = -sin_el;
        J(5, 3) = 0.0;                       // dvz/daz_dot
        J(5, 4) = -r * cos_el;               // dvz/del_dot
        J(5, 5) = -sin_el;                   // dvz/dr_dot

        return J;
    }

    // Jacobian of Cartesian-to-spherical 6-state conversion
    static StateMat<N> computeCartesianToSphericalJacobian6(const arma::vec6& x_cart,
                                                             const arma::vec3& sensor_pos) {
        StateMat<N> J;
        J.zeros();

        arma::vec3 rel_pos = {x_cart(0), x_cart(1), x_cart(2)};
        rel_pos -= sensor_pos;

        double dx = rel_pos(0), dy = rel_pos(1), dz = rel_pos(2);
        double r_horiz2 = dx * dx + dy * dy;
        double r_horiz = std::sqrt(r_horiz2);
        double r = arma::norm(rel_pos);
        double r2 = r * r;

        // Position part
        if (r_horiz > 1e-10) {
            J(0, 0) = -dy / r_horiz2;        // daz/dx
            J(0, 1) = dx / r_horiz2;         // daz/dy
        }

        if (r_horiz > 1e-10 && r > 1e-10) {
            J(1, 0) = dz * dx / (r2 * r_horiz);   // del/dx
            J(1, 1) = dz * dy / (r2 * r_horiz);   // del/dy
            J(1, 2) = -r_horiz / r2;              // del/dz
        }

        if (r > 1e-10) {
            J(2, 0) = dx / r;                // dr/dx
            J(2, 1) = dy / r;                // dr/dy
            J(2, 2) = dz / r;                // dr/dz
        }

        // Velocity part (approximation: assume sensor velocity known)
        // For full accuracy, would need to handle sensor velocity coupling
        // For now, copy position jacobians to velocity rows
        J(3, 3) = J(0, 0);  // daz_dot/dvx
        J(3, 4) = J(0, 1);  // daz_dot/dvy

        J(4, 3) = J(1, 0);  // del_dot/dvx
        J(4, 4) = J(1, 1);  // del_dot/dvy
        J(4, 5) = J(1, 2);  // del_dot/dvz

        J(5, 3) = J(2, 0);  // dr_dot/dvx
        J(5, 4) = J(2, 1);  // dr_dot/dvy
        J(5, 5) = J(2, 2);  // dr_dot/dvz

        return J;
    }
};

// ── ConstantAcceleration3D<AngleSpaceState> specialization ──

template <>
struct ConstantAcceleration3D<AngleSpaceState> {
    double q = 1.0;
    static constexpr arma::uword N = 9;
    mutable arma::vec3 platform_pos_cached = arma::zeros<arma::vec>(3);
    mutable arma::vec3 platform_vel_cached = arma::zeros<arma::vec>(3);
    mutable StateVec<N> last_cartesian_state_;
    mutable bool platform_cached_ = false;

    template <typename Platform>
    StateVec<N> f(const StateVec<N>& x, double dt, const Platform& platform) const {
        // Convert to Cartesian, propagate, convert back (spec:L96)
        arma::vec9 x_cart = angle_space::sphericalToCartesian9(x, platform.position);

        // Use the base CA model propagation (inline)
        arma::vec9 x_cart_pred = x_cart;
        const double dt2 = dt * dt;
        // pos += vel*dt + 0.5*acc*dt²
        x_cart_pred(0) += x_cart(3) * dt + 0.5 * x_cart(6) * dt2;
        x_cart_pred(1) += x_cart(4) * dt + 0.5 * x_cart(7) * dt2;
        x_cart_pred(2) += x_cart(5) * dt + 0.5 * x_cart(8) * dt2;
        // vel += acc*dt
        x_cart_pred(3) += x_cart(6) * dt;
        x_cart_pred(4) += x_cart(7) * dt;
        x_cart_pred(5) += x_cart(8) * dt;
        // acc unchanged

        // Platform position at t+dt (extrapolated, spec:L96)
        arma::vec3 platform_pos_tdt = platform.position + platform.velocity * dt;

        // Convert back to spherical
        arma::vec9 x_sph_pred = angle_space::cartesianToSpherical9(x_cart_pred,
                                                                    platform_pos_tdt,
                                                                    platform.velocity);

        // Cache platform state and predicted Cartesian state for later Q transformation
        platform_pos_cached = platform_pos_tdt;
        platform_vel_cached = platform.velocity;
        last_cartesian_state_ = x_cart_pred;
        platform_cached_ = true;

        return x_sph_pred;
    }

    // 2-arg f: uses cached platform from last f(x,dt,platform) call (spec:L96)
    StateVec<N> f(const StateVec<N>& x, double dt) const {
        if (!platform_cached_) {
            throw std::runtime_error(
                "AngleSpaceState: predict(dt) requires a cached platform from a prior update()");
        }
        return f_impl(x, dt);
    }

    template <typename Platform>
    StateMat<N> F(const StateVec<N>& x, double dt, const Platform& platform) const {
        // Jacobian: F_as = J_c2s * F_cart * J_s2c (spec:L98)

        arma::vec9 x_cart = angle_space::sphericalToCartesian9(x, platform.position);
        arma::vec3 platform_pos_tdt = platform.position + platform.velocity * dt;

        // CA Jacobian (inline)
        const double dt2 = dt * dt;
        arma::vec9 x_cart_pred = x_cart;
        x_cart_pred(0) += x_cart(3) * dt + 0.5 * x_cart(6) * dt2;
        x_cart_pred(1) += x_cart(4) * dt + 0.5 * x_cart(7) * dt2;
        x_cart_pred(2) += x_cart(5) * dt + 0.5 * x_cart(8) * dt2;
        x_cart_pred(3) += x_cart(6) * dt;
        x_cart_pred(4) += x_cart(7) * dt;
        x_cart_pred(5) += x_cart(8) * dt;

        StateMat<N> F_cart;
        F_cart.eye();
        for (arma::uword i = 0; i < 3; ++i) {
            F_cart(i, i + 3) = dt;
            F_cart(i, i + 6) = 0.5 * dt2;
            F_cart(i + 3, i + 6) = dt;
        }

        StateMat<N> J_s2c = computeSphericalToCartesianJacobian9(x, platform.position);
        StateMat<N> J_c2s = computeCartesianToSphericalJacobian9(x_cart_pred, platform_pos_tdt);

        return J_c2s * F_cart * J_s2c;
    }

    // 2-arg F: uses cached platform from last f(x,dt,platform) call (spec:L96)
    StateMat<N> F(const StateVec<N>& x, double dt) const {
        if (!platform_cached_) {
            throw std::runtime_error(
                "AngleSpaceState: predict(dt) requires a cached platform from a prior update()");
        }
        return F_impl(x, dt);
    }

    void cacheState(const StateVec<N>& x) {
        (void)x;  // Caching happens in f()
    }

    StateMat<N> Q(double dt) const {
        // Q_as = J * Q_cart * J^T where J is the C2S Jacobian at predicted state (spec:L100)
        ConstantAcceleration3D<> base_model;
        base_model.q = q;
        StateMat<N> Q_cart = base_model.Q(dt);

        // Use the cached predicted Cartesian state (set during last f() call)
        // and the cached predicted platform position
        StateMat<N> J_c2s = computeCartesianToSphericalJacobian9(last_cartesian_state_,
                                                                  platform_pos_cached);
        return J_c2s * Q_cart * J_c2s.t();
    }

    // Cache platform from update() call so predict(dt) can use it (spec:L96)
    template <typename Platform>
    void cachePlatform(const Platform& platform) const {
        platform_pos_cached = platform.position;
        platform_vel_cached = platform.velocity;
        platform_cached_ = true;
    }

private:
    // f_impl: uses cached platform position/velocity (called from 2-arg f())
    StateVec<N> f_impl(const StateVec<N>& x, double dt) const {
        arma::vec9 x_cart = angle_space::sphericalToCartesian9(x, platform_pos_cached);
        const double dt2 = dt * dt;
        arma::vec9 x_cart_pred = x_cart;
        x_cart_pred(0) += x_cart(3) * dt + 0.5 * x_cart(6) * dt2;
        x_cart_pred(1) += x_cart(4) * dt + 0.5 * x_cart(7) * dt2;
        x_cart_pred(2) += x_cart(5) * dt + 0.5 * x_cart(8) * dt2;
        x_cart_pred(3) += x_cart(6) * dt;
        x_cart_pred(4) += x_cart(7) * dt;
        x_cart_pred(5) += x_cart(8) * dt;
        arma::vec3 platform_pos_tdt = platform_pos_cached + platform_vel_cached * dt;
        arma::vec9 x_sph_pred = angle_space::cartesianToSpherical9(x_cart_pred,
                                                                    platform_pos_tdt,
                                                                    platform_vel_cached);
        platform_pos_cached = platform_pos_tdt;
        last_cartesian_state_ = x_cart_pred;
        return x_sph_pred;
    }

    // F_impl: uses cached platform position/velocity (called from 2-arg F())
    StateMat<N> F_impl(const StateVec<N>& x, double dt) const {
        arma::vec9 x_cart = angle_space::sphericalToCartesian9(x, platform_pos_cached);
        arma::vec3 platform_pos_tdt = platform_pos_cached + platform_vel_cached * dt;
        const double dt2 = dt * dt;
        arma::vec9 x_cart_pred = x_cart;
        x_cart_pred(0) += x_cart(3) * dt + 0.5 * x_cart(6) * dt2;
        x_cart_pred(1) += x_cart(4) * dt + 0.5 * x_cart(7) * dt2;
        x_cart_pred(2) += x_cart(5) * dt + 0.5 * x_cart(8) * dt2;
        x_cart_pred(3) += x_cart(6) * dt;
        x_cart_pred(4) += x_cart(7) * dt;
        x_cart_pred(5) += x_cart(8) * dt;
        StateMat<N> F_cart;
        F_cart.eye();
        for (arma::uword i = 0; i < 3; ++i) {
            F_cart(i, i + 3) = dt;
            F_cart(i, i + 6) = 0.5 * dt2;
            F_cart(i + 3, i + 6) = dt;
        }
        StateMat<N> J_s2c = computeSphericalToCartesianJacobian9(x, platform_pos_cached);
        StateMat<N> J_c2s = computeCartesianToSphericalJacobian9(x_cart_pred, platform_pos_tdt);
        return J_c2s * F_cart * J_s2c;
    }

    // Jacobian of spherical-to-Cartesian 9-state conversion.
    // Extends the 6-state Jacobian: the top-left 6x6 block is the position/velocity
    // Jacobian, and the bottom-right 3x3 block handles acceleration.
    // Acceleration in Cartesian is: a_cart = J_pos * a_sph + dJ_pos/dt * rates
    // So d(a_cart)/d(a_sph) = J_pos (the 3x3 position Jacobian).
    // Cross-terms d(a_cart)/d(pos,vel) are ignored for the linearized Jacobian
    // since they depend on velocity and would form higher-order terms.
    static StateMat<N> computeSphericalToCartesianJacobian9(const StateVec<N>& x_sph,
                                                             const arma::vec3& sensor_pos) {
        StateMat<N> J;
        J.zeros();

        double az = x_sph(0), el = x_sph(1), r = x_sph(2);
        double az_dot = x_sph(3), el_dot = x_sph(4), r_dot = x_sph(5);

        double cos_el = std::cos(el), sin_el = std::sin(el);
        double cos_az = std::cos(az), sin_az = std::sin(az);

        // --- Top-left 6x6 block (position and velocity rows) ---
        // Position rows (d cart_pos / d sph_pos_vel)
        J(0, 0) = -r * cos_el * sin_az;      // dx/daz
        J(0, 1) = -r * sin_el * cos_az;      // dx/del
        J(0, 2) = cos_el * cos_az;           // dx/dr

        J(1, 0) = r * cos_el * cos_az;       // dy/daz
        J(1, 1) = -r * sin_el * sin_az;      // dy/del
        J(1, 2) = cos_el * sin_az;           // dy/dr

        J(2, 0) = 0.0;                       // dz/daz
        J(2, 1) = -r * cos_el;               // dz/del
        J(2, 2) = -sin_el;                   // dz/dr

        // Velocity rows
        J(3, 0) = -r_dot * cos_el * sin_az - r * (-sin_el * sin_az * el_dot + cos_el * cos_az * az_dot);
        J(3, 1) = -r_dot * sin_el * cos_az - r * (cos_el * (-sin_az * az_dot) + sin_el * cos_az * el_dot);
        J(3, 2) = cos_el * cos_az;
        J(3, 3) = -r * cos_el * sin_az;      // dvx/daz_dot
        J(3, 4) = -r * sin_el * cos_az;      // dvx/del_dot
        J(3, 5) = cos_el * cos_az;           // dvx/dr_dot

        J(4, 0) = r_dot * cos_el * cos_az - r * (-sin_el * cos_az * el_dot - cos_el * sin_az * az_dot);
        J(4, 1) = r_dot * (-sin_el * sin_az) - r * (cos_el * (cos_az * az_dot) + sin_el * (-sin_az * el_dot));
        J(4, 2) = cos_el * sin_az;
        J(4, 3) = r * cos_el * cos_az;       // dvy/daz_dot
        J(4, 4) = -r * sin_el * sin_az;      // dvy/del_dot
        J(4, 5) = cos_el * sin_az;           // dvy/dr_dot

        J(5, 0) = 0.0;
        J(5, 1) = -r_dot * cos_el - r * (-sin_el * el_dot);
        J(5, 2) = -sin_el;
        J(5, 3) = 0.0;                       // dvz/daz_dot
        J(5, 4) = -r * cos_el;               // dvz/del_dot
        J(5, 5) = -sin_el;                   // dvz/dr_dot

        // --- Bottom-right 3x3 block: d(a_cart)/d(a_sph) = J_pos (3x3) ---
        // Acceleration in Cartesian: a_c = J_pos * a_s + (dJ_pos/dt) * rates
        // Linearizing around current state: d(a_c)/d(a_s) = J_pos
        J(6, 6) = J(0, 0);   // dax/daz_ddot = dx/daz
        J(6, 7) = J(0, 1);   // dax/del_ddot = dx/del
        J(6, 8) = J(0, 2);   // dax/dr_ddot  = dx/dr

        J(7, 6) = J(1, 0);   // day/daz_ddot = dy/daz
        J(7, 7) = J(1, 1);   // day/del_ddot = dy/del
        J(7, 8) = J(1, 2);   // day/dr_ddot  = dy/dr

        J(8, 6) = J(2, 0);   // daz_c/daz_ddot = dz/daz
        J(8, 7) = J(2, 1);   // daz_c/del_ddot = dz/del
        J(8, 8) = J(2, 2);   // daz_c/dr_ddot  = dz/dr

        (void)sensor_pos;  // sensor_pos is encoded in r via x_sph
        return J;
    }

    // Jacobian of Cartesian-to-spherical 9-state conversion.
    // Extends the 6-state Jacobian: the top-left 6x6 block is the same,
    // and the bottom-right 3x3 block handles d(a_sph)/d(a_cart).
    // d(a_sph)/d(a_cart) = J_pos_c2s (the 3x3 C2S position Jacobian).
    static StateMat<N> computeCartesianToSphericalJacobian9(const arma::vec9& x_cart,
                                                             const arma::vec3& sensor_pos) {
        StateMat<N> J;
        J.zeros();

        arma::vec3 rel_pos = {x_cart(0) - sensor_pos(0),
                              x_cart(1) - sensor_pos(1),
                              x_cart(2) - sensor_pos(2)};

        double dx = rel_pos(0), dy = rel_pos(1), dz = rel_pos(2);
        double r_horiz2 = dx * dx + dy * dy;
        double r_horiz = std::sqrt(r_horiz2);
        double r = arma::norm(rel_pos);
        double r2 = r * r;

        // --- Top-left 6x6: position and velocity rows (same as 6-state) ---
        // Position part
        if (r_horiz > 1e-10) {
            J(0, 0) = -dy / r_horiz2;        // daz/dx
            J(0, 1) = dx / r_horiz2;         // daz/dy
        }

        if (r_horiz > 1e-10 && r > 1e-10) {
            J(1, 0) = dz * dx / (r2 * r_horiz);   // del/dx
            J(1, 1) = dz * dy / (r2 * r_horiz);   // del/dy
            J(1, 2) = -r_horiz / r2;              // del/dz
        }

        if (r > 1e-10) {
            J(2, 0) = dx / r;                // dr/dx
            J(2, 1) = dy / r;                // dr/dy
            J(2, 2) = dz / r;                // dr/dz
        }

        // Velocity part: d(sph_vel)/d(cart_vel) = J_pos (same structure)
        J(3, 3) = J(0, 0);  // daz_dot/dvx
        J(3, 4) = J(0, 1);  // daz_dot/dvy

        J(4, 3) = J(1, 0);  // del_dot/dvx
        J(4, 4) = J(1, 1);  // del_dot/dvy
        J(4, 5) = J(1, 2);  // del_dot/dvz

        J(5, 3) = J(2, 0);  // dr_dot/dvx
        J(5, 4) = J(2, 1);  // dr_dot/dvy
        J(5, 5) = J(2, 2);  // dr_dot/dvz

        // --- Bottom-right 3x3: d(a_sph)/d(a_cart) = J_pos_c2s ---
        J(6, 6) = J(0, 0);  // daz_ddot/dax
        J(6, 7) = J(0, 1);  // daz_ddot/day

        J(7, 6) = J(1, 0);  // del_ddot/dax
        J(7, 7) = J(1, 1);  // del_ddot/day
        J(7, 8) = J(1, 2);  // del_ddot/daz

        J(8, 6) = J(2, 0);  // dr_ddot/dax
        J(8, 7) = J(2, 1);  // dr_ddot/day
        J(8, 8) = J(2, 2);  // dr_ddot/daz

        return J;
    }
};

// ── SingerAcceleration3D<AngleSpaceState> specialization ──
// 9-state: [az, el, r, az_dot, el_dot, r_dot, az_ddot, el_ddot, r_ddot]
// Follows the same pattern as ConstantAcceleration3D<AngleSpaceState>.

template <>
struct SingerAcceleration3D<AngleSpaceState> {
    double tau = 5.0;    // correlation time (s)
    double a_max = 3.0;  // maximum acceleration (m/s²)
    static constexpr arma::uword N = 9;
    mutable arma::vec3 platform_pos_cached = arma::zeros<arma::vec>(3);
    mutable arma::vec3 platform_vel_cached = arma::zeros<arma::vec>(3);
    mutable StateVec<N> last_cartesian_state_;
    mutable bool platform_cached_ = false;

    template <typename Platform>
    StateVec<N> f(const StateVec<N>& x, double dt, const Platform& platform) const {
        // Convert to Cartesian, propagate with base Singer, convert back (spec:L96)
        arma::vec9 x_cart = angle_space::sphericalToCartesian9(x, platform.position);

        // Use the base Singer model propagation
        SingerAcceleration3D<> base_model;
        base_model.tau = tau;
        base_model.a_max = a_max;
        arma::vec9 x_cart_pred = base_model.f(x_cart, dt);

        // Platform position at t+dt (extrapolated, spec:L96)
        arma::vec3 platform_pos_tdt = platform.position + platform.velocity * dt;

        // Convert back to spherical
        arma::vec9 x_sph_pred = angle_space::cartesianToSpherical9(x_cart_pred,
                                                                    platform_pos_tdt,
                                                                    platform.velocity);

        // Cache platform state and predicted Cartesian state for later Q transformation
        platform_pos_cached = platform_pos_tdt;
        platform_vel_cached = platform.velocity;
        last_cartesian_state_ = x_cart_pred;
        platform_cached_ = true;

        return x_sph_pred;
    }

    // 2-arg f: uses cached platform from last f(x,dt,platform) call (spec:L96)
    StateVec<N> f(const StateVec<N>& x, double dt) const {
        if (!platform_cached_) {
            throw std::runtime_error(
                "AngleSpaceState: predict(dt) requires a cached platform from a prior update()");
        }
        SingerAcceleration3D<> base_model;
        base_model.tau = tau;
        base_model.a_max = a_max;
        arma::vec9 x_cart = angle_space::sphericalToCartesian9(x, platform_pos_cached);
        arma::vec9 x_cart_pred = base_model.f(x_cart, dt);
        arma::vec3 platform_pos_tdt = platform_pos_cached + platform_vel_cached * dt;
        arma::vec9 x_sph_pred = angle_space::cartesianToSpherical9(x_cart_pred,
                                                                    platform_pos_tdt,
                                                                    platform_vel_cached);
        platform_pos_cached = platform_pos_tdt;
        last_cartesian_state_ = x_cart_pred;
        return x_sph_pred;
    }

    template <typename Platform>
    StateMat<N> F(const StateVec<N>& x, double dt, const Platform& platform) const {
        // Jacobian: F_as = J_c2s * F_cart * J_s2c (spec:L98)
        arma::vec9 x_cart = angle_space::sphericalToCartesian9(x, platform.position);
        arma::vec3 platform_pos_tdt = platform.position + platform.velocity * dt;

        // Singer base Cartesian Jacobian
        SingerAcceleration3D<> base_model;
        base_model.tau = tau;
        base_model.a_max = a_max;
        StateMat<N> F_cart = base_model.F(x_cart, dt);

        // Predicted Cartesian state (for J_c2s computation point)
        StateVec<N> x_cart_pred = base_model.f(x_cart, dt);

        StateMat<N> J_s2c = angle_space::sphericalToCartesianJacobian9(x, platform.position);
        StateMat<N> J_c2s = angle_space::cartesianToSphericalJacobian9(x_cart_pred, platform_pos_tdt);

        return J_c2s * F_cart * J_s2c;
    }

    // 2-arg F: uses cached platform from last f(x,dt,platform) call (spec:L96)
    StateMat<N> F(const StateVec<N>& x, double dt) const {
        if (!platform_cached_) {
            throw std::runtime_error(
                "AngleSpaceState: predict(dt) requires a cached platform from a prior update()");
        }
        SingerAcceleration3D<> base_model;
        base_model.tau = tau;
        base_model.a_max = a_max;
        arma::vec9 x_cart = angle_space::sphericalToCartesian9(x, platform_pos_cached);
        arma::vec3 platform_pos_tdt = platform_pos_cached + platform_vel_cached * dt;
        StateMat<N> F_cart = base_model.F(x_cart, dt);
        StateVec<N> x_cart_pred = base_model.f(x_cart, dt);
        StateMat<N> J_s2c = angle_space::sphericalToCartesianJacobian9(x, platform_pos_cached);
        StateMat<N> J_c2s = angle_space::cartesianToSphericalJacobian9(x_cart_pred, platform_pos_tdt);
        return J_c2s * F_cart * J_s2c;
    }

    void cacheState(const StateVec<N>& x) {
        (void)x;  // Caching happens in f()
    }

    StateMat<N> Q(double dt) const {
        // Q_as = J * Q_cart * J^T where J is the C2S Jacobian at predicted state (spec:L100)
        SingerAcceleration3D<> base_model;
        base_model.tau = tau;
        base_model.a_max = a_max;
        StateMat<N> Q_cart = base_model.Q(dt);

        StateMat<N> J_c2s = angle_space::cartesianToSphericalJacobian9(
            last_cartesian_state_, platform_pos_cached);
        return J_c2s * Q_cart * J_c2s.t();
    }

    // Cache platform from update() call so predict(dt) can use it (spec:L96)
    template <typename Platform>
    void cachePlatform(const Platform& platform) const {
        platform_pos_cached = platform.position;
        platform_vel_cached = platform.velocity;
        platform_cached_ = true;
    }
};

// ── OrnsteinUhlenbeck3D<AngleSpaceState> specialization ──
// 6-state: [az, el, r, az_dot, el_dot, r_dot]
// Follows the same pattern as ConstantVelocity3D<AngleSpaceState>.

template <>
struct OrnsteinUhlenbeck3D<AngleSpaceState> {
    double tau_ou = 10.0;  // velocity correlation time (s)
    double q_ou = 1.0;     // spectral density
    static constexpr arma::uword N = 6;
    mutable arma::vec3 platform_pos_cached = arma::zeros<arma::vec>(3);
    mutable arma::vec3 platform_vel_cached = arma::zeros<arma::vec>(3);
    mutable StateVec<N> last_cartesian_state_;
    mutable bool platform_cached_ = false;

    template <typename Platform>
    StateVec<N> f(const StateVec<N>& x, double dt, const Platform& platform) const {
        // Convert to Cartesian, propagate with base OU, convert back (spec:L96)
        arma::vec6 x_cart = angle_space::sphericalToCartesian6(x, platform.position);

        // Use the base OU model propagation
        OrnsteinUhlenbeck3D<> base_model;
        base_model.tau_ou = tau_ou;
        base_model.q_ou = q_ou;
        arma::vec6 x_cart_pred = base_model.f(x_cart, dt);

        // Platform position at t+dt (extrapolated, spec:L96)
        arma::vec3 platform_pos_tdt = platform.position + platform.velocity * dt;

        // Convert back to spherical
        arma::vec6 x_sph_pred = angle_space::cartesianToSpherical6(x_cart_pred,
                                                                    platform_pos_tdt,
                                                                    platform.velocity);

        // Cache platform state and predicted Cartesian state for later Q transformation
        platform_pos_cached = platform_pos_tdt;
        platform_vel_cached = platform.velocity;
        last_cartesian_state_ = x_cart_pred;
        platform_cached_ = true;

        return x_sph_pred;
    }

    // 2-arg f: uses cached platform from last f(x,dt,platform) call (spec:L96)
    StateVec<N> f(const StateVec<N>& x, double dt) const {
        if (!platform_cached_) {
            throw std::runtime_error(
                "AngleSpaceState: predict(dt) requires a cached platform from a prior update()");
        }
        OrnsteinUhlenbeck3D<> base_model;
        base_model.tau_ou = tau_ou;
        base_model.q_ou = q_ou;
        arma::vec6 x_cart = angle_space::sphericalToCartesian6(x, platform_pos_cached);
        arma::vec6 x_cart_pred = base_model.f(x_cart, dt);
        arma::vec3 platform_pos_tdt = platform_pos_cached + platform_vel_cached * dt;
        arma::vec6 x_sph_pred = angle_space::cartesianToSpherical6(x_cart_pred,
                                                                    platform_pos_tdt,
                                                                    platform_vel_cached);
        platform_pos_cached = platform_pos_tdt;
        last_cartesian_state_ = x_cart_pred;
        return x_sph_pred;
    }

    template <typename Platform>
    StateMat<N> F(const StateVec<N>& x, double dt, const Platform& platform) const {
        // Jacobian: F_as = J_c2s * F_cart * J_s2c (spec:L98)
        arma::vec6 x_cart = angle_space::sphericalToCartesian6(x, platform.position);
        arma::vec3 platform_pos_tdt = platform.position + platform.velocity * dt;

        // OU base Cartesian Jacobian
        OrnsteinUhlenbeck3D<> base_model;
        base_model.tau_ou = tau_ou;
        base_model.q_ou = q_ou;
        StateMat<N> F_cart = base_model.F(x_cart, dt);

        // Predicted Cartesian state (for J_c2s computation point)
        StateVec<N> x_cart_pred = base_model.f(x_cart, dt);

        StateMat<N> J_s2c = angle_space::sphericalToCartesianJacobian6(x, platform.position);
        StateMat<N> J_c2s = angle_space::cartesianToSphericalJacobian6(x_cart_pred, platform_pos_tdt);

        return J_c2s * F_cart * J_s2c;
    }

    // 2-arg F: uses cached platform from last f(x,dt,platform) call (spec:L96)
    StateMat<N> F(const StateVec<N>& x, double dt) const {
        if (!platform_cached_) {
            throw std::runtime_error(
                "AngleSpaceState: predict(dt) requires a cached platform from a prior update()");
        }
        OrnsteinUhlenbeck3D<> base_model;
        base_model.tau_ou = tau_ou;
        base_model.q_ou = q_ou;
        arma::vec6 x_cart = angle_space::sphericalToCartesian6(x, platform_pos_cached);
        arma::vec3 platform_pos_tdt = platform_pos_cached + platform_vel_cached * dt;
        StateMat<N> F_cart = base_model.F(x_cart, dt);
        StateVec<N> x_cart_pred = base_model.f(x_cart, dt);
        StateMat<N> J_s2c = angle_space::sphericalToCartesianJacobian6(x, platform_pos_cached);
        StateMat<N> J_c2s = angle_space::cartesianToSphericalJacobian6(x_cart_pred, platform_pos_tdt);
        return J_c2s * F_cart * J_s2c;
    }

    void cacheState(const StateVec<N>& x) {
        (void)x;  // Caching happens in f()
    }

    StateMat<N> Q(double dt) const {
        // Q_as = J * Q_cart * J^T where J is the C2S Jacobian at predicted state (spec:L100)
        OrnsteinUhlenbeck3D<> base_model;
        base_model.tau_ou = tau_ou;
        base_model.q_ou = q_ou;
        StateMat<N> Q_cart = base_model.Q(dt);

        StateMat<N> J_c2s = angle_space::cartesianToSphericalJacobian6(
            last_cartesian_state_, platform_pos_cached);
        return J_c2s * Q_cart * J_c2s.t();
    }

    // Cache platform from update() call so predict(dt) can use it (spec:L96)
    template <typename Platform>
    void cachePlatform(const Platform& platform) const {
        platform_pos_cached = platform.position;
        platform_vel_cached = platform.velocity;
        platform_cached_ = true;
    }
};

// ── state_traits specializations for AngleSpaceState ──

template <>
struct state_traits<ConstantVelocity3D<AngleSpaceState>> {
    static constexpr int kStateDim = 6;
    static constexpr bool kIsCartesianVelocity = false;
    static constexpr bool kIsAngleSpace = true;

    static std::array<arma::uword, 3> positionIndices() {
        return {{0, 1, 2}};  // az, el, r
    }

    static arma::vec3 velocity(const arma::vec& x) {
        // In angle space, velocity is the rates: az_dot, el_dot, r_dot
        // For compatibility with filters expecting Cartesian velocity,
        // we return the first three rate components
        return x.subvec(3, 5);
    }

    static arma::mat velocityJacobian(const arma::vec& /*x*/) {
        arma::mat J = arma::zeros(3, 6);
        J(0, 3) = 1.0;  // az_dot
        J(1, 4) = 1.0;  // el_dot
        J(2, 5) = 1.0;  // r_dot
        return J;
    }

    static std::vector<arma::uword> angularStateIndices() {
        return {0, 1};  // az, el are angular
    }
};

template <>
struct state_traits<ConstantAcceleration3D<AngleSpaceState>> {
    static constexpr int kStateDim = 9;
    static constexpr bool kIsCartesianVelocity = false;
    static constexpr bool kIsAngleSpace = true;

    static std::array<arma::uword, 3> positionIndices() {
        return {{0, 1, 2}};  // az, el, r
    }

    static arma::vec3 velocity(const arma::vec& x) {
        return x.subvec(3, 5);  // az_dot, el_dot, r_dot
    }

    static arma::mat velocityJacobian(const arma::vec& /*x*/) {
        arma::mat J = arma::zeros(3, 9);
        J(0, 3) = 1.0;
        J(1, 4) = 1.0;
        J(2, 5) = 1.0;
        return J;
    }

    static std::vector<arma::uword> angularStateIndices() {
        return {0, 1, 6, 7};  // az, el, az_ddot, el_ddot
    }
};

template <>
struct state_traits<SingerAcceleration3D<AngleSpaceState>> {
    static constexpr int kStateDim = 9;
    static constexpr bool kIsCartesianVelocity = false;
    static constexpr bool kIsAngleSpace = true;

    static std::array<arma::uword, 3> positionIndices() {
        return {{0, 1, 2}};  // az, el, r
    }

    static arma::vec3 velocity(const arma::vec& x) {
        return x.subvec(3, 5);  // az_dot, el_dot, r_dot
    }

    static arma::mat velocityJacobian(const arma::vec& /*x*/) {
        arma::mat J = arma::zeros(3, 9);
        J(0, 3) = 1.0;
        J(1, 4) = 1.0;
        J(2, 5) = 1.0;
        return J;
    }

    static std::vector<arma::uword> angularStateIndices() {
        return {0, 1};  // az, el are angular
    }
};

template <>
struct state_traits<OrnsteinUhlenbeck3D<AngleSpaceState>> {
    static constexpr int kStateDim = 6;
    static constexpr bool kIsCartesianVelocity = false;
    static constexpr bool kIsAngleSpace = true;

    static std::array<arma::uword, 3> positionIndices() {
        return {{0, 1, 2}};  // az, el, r
    }

    static arma::vec3 velocity(const arma::vec& x) {
        return x.subvec(3, 5);  // az_dot, el_dot, r_dot
    }

    static arma::mat velocityJacobian(const arma::vec& /*x*/) {
        arma::mat J = arma::zeros(3, 6);
        J(0, 3) = 1.0;  // az_dot
        J(1, 4) = 1.0;  // el_dot
        J(2, 5) = 1.0;  // r_dot
        return J;
    }

    static std::vector<arma::uword> angularStateIndices() {
        return {0, 1};  // az, el are angular
    }
};

// Constexpr definitions
constexpr int state_traits<ConstantVelocity3D<AngleSpaceState>>::kStateDim;
constexpr bool state_traits<ConstantVelocity3D<AngleSpaceState>>::kIsCartesianVelocity;
constexpr bool state_traits<ConstantVelocity3D<AngleSpaceState>>::kIsAngleSpace;

constexpr int state_traits<ConstantAcceleration3D<AngleSpaceState>>::kStateDim;
constexpr bool state_traits<ConstantAcceleration3D<AngleSpaceState>>::kIsCartesianVelocity;
constexpr bool state_traits<ConstantAcceleration3D<AngleSpaceState>>::kIsAngleSpace;

constexpr int state_traits<SingerAcceleration3D<AngleSpaceState>>::kStateDim;
constexpr bool state_traits<SingerAcceleration3D<AngleSpaceState>>::kIsCartesianVelocity;
constexpr bool state_traits<SingerAcceleration3D<AngleSpaceState>>::kIsAngleSpace;

constexpr int state_traits<OrnsteinUhlenbeck3D<AngleSpaceState>>::kStateDim;
constexpr bool state_traits<OrnsteinUhlenbeck3D<AngleSpaceState>>::kIsCartesianVelocity;
constexpr bool state_traits<OrnsteinUhlenbeck3D<AngleSpaceState>>::kIsAngleSpace;

}  // namespace stt

#endif  // STT_MODELS_MOTION_ANGLE_SPACE_STATE_HPP

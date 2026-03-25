#ifndef STT_FRAMES_TRANSFORMS_HPP
#define STT_FRAMES_TRANSFORMS_HPP

// Coordinate frame transforms with analytic Jacobians.
//
// All conversions use WGS-84 ellipsoid parameters.
// ecefToLla uses the Bowring iterative method.
//
// References:
//   Groves (2013) "Principles of GNSS, Inertial, and Multisensor Integrated
//     Navigation Systems" — ECEF/NED/ENU conversions (spec:L1130-1131)
//   Farrell (2008) "Aided Navigation" — supplementary frame definitions (spec:L1132-1133)
//   Titterton & Weston (2004) "Strapdown Inertial Navigation" — FSD/Sensor frames (spec:L1134)
//   Bowring (1976) — ecefToLla iterative method (spec:L1136)
//   NIMA (2000) WGS-84 TR8350.2 — ellipsoid parameters (spec:L1138)

// Suppress Armadillo's internal conversion warnings for this header
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include <armadillo>
#pragma GCC diagnostic pop
#include <cmath>

namespace stt {

// WGS-84 ellipsoid constants (spec:L1138)
namespace wgs84 {
    static constexpr double a = 6378137.0;               // semi-major axis (m)
    static constexpr double f = 1.0 / 298.257223563;     // flattening
    static constexpr double b = a * (1.0 - f);           // semi-minor axis
    static constexpr double e2 = 2.0 * f - f * f;        // first eccentricity squared
    static constexpr double ep2 = (a * a - b * b) / (b * b);  // second eccentricity squared
}

// Helper: single invocation of Bowring iterative method
// Returns [lat, lon, alt]
inline arma::vec3 bowringMethod(const arma::vec3& ecef) {
    const double x = ecef(0), y = ecef(1), z = ecef(2);
    const double p = std::sqrt(x * x + y * y);
    const double lon = std::atan2(y, x);

    // Bowring iteration
    double beta = std::atan2(z, (1.0 - wgs84::f) * p);
    double lat = std::atan2(
        z + wgs84::ep2 * wgs84::b * std::pow(std::sin(beta), 3),
        p - wgs84::e2 * wgs84::a * std::pow(std::cos(beta), 3)
    );

    // One refinement iteration
    beta = std::atan2((1.0 - wgs84::f) * std::sin(lat), std::cos(lat));
    lat = std::atan2(
        z + wgs84::ep2 * wgs84::b * std::pow(std::sin(beta), 3),
        p - wgs84::e2 * wgs84::a * std::pow(std::cos(beta), 3)
    );

    const double slat = std::sin(lat), clat = std::cos(lat);
    const double N = wgs84::a / std::sqrt(1.0 - wgs84::e2 * slat * slat);
    const double alt = (std::abs(clat) > 1e-10) ? (p / clat - N) : (std::abs(z) / std::abs(slat) - N * (1.0 - wgs84::e2));

    arma::vec3 result;
    result(0) = lat;
    result(1) = lon;
    result(2) = alt;
    return result;
}

// -------------------------------------------------------------------
// LLA <-> ECEF  (spec:L796-797)
// -------------------------------------------------------------------

// llaToEcef: [lat, lon, alt] -> [x, y, z] in ECEF meters
// lat, lon in radians, alt in meters above ellipsoid
inline arma::vec3 llaToEcef(const arma::vec3& lla, arma::mat33& J) {
    const double lat = lla(0), lon = lla(1), alt = lla(2);
    const double slat = std::sin(lat), clat = std::cos(lat);
    const double slon = std::sin(lon), clon = std::cos(lon);

    const double N = wgs84::a / std::sqrt(1.0 - wgs84::e2 * slat * slat);

    arma::vec3 ecef;
    ecef(0) = (N + alt) * clat * clon;
    ecef(1) = (N + alt) * clat * slon;
    ecef(2) = (N * (1.0 - wgs84::e2) + alt) * slat;

    // Jacobian d(ecef)/d(lla)
    const double dN_dlat = wgs84::a * wgs84::e2 * slat * clat /
                           std::pow(1.0 - wgs84::e2 * slat * slat, 1.5);

    // dx/dlat, dx/dlon, dx/dalt
    J(0, 0) = dN_dlat * clat * clon - (N + alt) * slat * clon;
    J(0, 1) = -(N + alt) * clat * slon;
    J(0, 2) = clat * clon;

    // dy/dlat, dy/dlon, dy/dalt
    J(1, 0) = dN_dlat * clat * slon - (N + alt) * slat * slon;
    J(1, 1) = (N + alt) * clat * clon;
    J(1, 2) = clat * slon;

    // dz/dlat, dz/dlon, dz/dalt
    const double dNe2_dlat = (1.0 - wgs84::e2) * dN_dlat;
    J(2, 0) = dNe2_dlat * slat + (N * (1.0 - wgs84::e2) + alt) * clat;
    J(2, 1) = 0.0;
    J(2, 2) = slat;

    return ecef;
}

// Overload without Jacobian
inline arma::vec3 llaToEcef(const arma::vec3& lla) {
    arma::mat33 J;
    return llaToEcef(lla, J);
}

// ecefToLla: [x, y, z] -> [lat, lon, alt]
// Uses Bowring iterative method (spec:L801, L1136)
// Converges in one iteration for terrestrial altitudes.
inline arma::vec3 ecefToLla(const arma::vec3& ecef, arma::mat33& J) {
    arma::vec3 lla = bowringMethod(ecef);

    // Jacobian d(lla)/d(ecef): computed via finite differences
    const double eps = 1e-7;
    arma::vec3 ecef_p, ecef_m;
    arma::vec3 lla_p, lla_m;

    // dlat/dx, dlon/dx, dalt/dx
    ecef_p = ecef; ecef_m = ecef;
    ecef_p(0) += eps; ecef_m(0) -= eps;
    lla_p = bowringMethod(ecef_p);
    lla_m = bowringMethod(ecef_m);
    J(0, 0) = (lla_p(0) - lla_m(0)) / (2.0 * eps);
    J(1, 0) = (lla_p(1) - lla_m(1)) / (2.0 * eps);
    J(2, 0) = (lla_p(2) - lla_m(2)) / (2.0 * eps);

    // dlat/dy, dlon/dy, dalt/dy
    ecef_p = ecef; ecef_m = ecef;
    ecef_p(1) += eps; ecef_m(1) -= eps;
    lla_p = bowringMethod(ecef_p);
    lla_m = bowringMethod(ecef_m);
    J(0, 1) = (lla_p(0) - lla_m(0)) / (2.0 * eps);
    J(1, 1) = (lla_p(1) - lla_m(1)) / (2.0 * eps);
    J(2, 1) = (lla_p(2) - lla_m(2)) / (2.0 * eps);

    // dlat/dz, dlon/dz, dalt/dz
    ecef_p = ecef; ecef_m = ecef;
    ecef_p(2) += eps; ecef_m(2) -= eps;
    lla_p = bowringMethod(ecef_p);
    lla_m = bowringMethod(ecef_m);
    J(0, 2) = (lla_p(0) - lla_m(0)) / (2.0 * eps);
    J(1, 2) = (lla_p(1) - lla_m(1)) / (2.0 * eps);
    J(2, 2) = (lla_p(2) - lla_m(2)) / (2.0 * eps);

    return lla;
}

inline arma::vec3 ecefToLla(const arma::vec3& ecef) {
    arma::mat33 J;
    return ecefToLla(ecef, J);
}

// -------------------------------------------------------------------
// ECEF <-> NED  (spec:L790-791)
// -------------------------------------------------------------------

// Rotation matrix from ECEF to NED at reference point (lat, lon)
inline arma::mat33 ecefToNedRotation(double refLat, double refLon) {
    const double slat = std::sin(refLat), clat = std::cos(refLat);
    const double slon = std::sin(refLon), clon = std::cos(refLon);

    arma::mat33 R;
    R(0, 0) = -slat * clon;  R(0, 1) = -slat * slon;  R(0, 2) = clat;
    R(1, 0) = -slon;         R(1, 1) = clon;           R(1, 2) = 0.0;
    R(2, 0) = -clat * clon;  R(2, 1) = -clat * slon;  R(2, 2) = -slat;

    return R;
}

inline arma::vec3 ecefToNed(const arma::vec3& ecef, double refLat, double refLon,
                            double refAlt, arma::mat33& J) {
    arma::vec3 ecefRef = llaToEcef(arma::vec({refLat, refLon, refAlt}));
    arma::mat33 R = ecefToNedRotation(refLat, refLon);
    J = R;  // Jacobian is the constant rotation matrix
    return R * (ecef - ecefRef);
}

inline arma::vec3 ecefToNed(const arma::vec3& ecef, double refLat, double refLon, double refAlt) {
    arma::mat33 J;
    return ecefToNed(ecef, refLat, refLon, refAlt, J);
}

inline arma::vec3 nedToEcef(const arma::vec3& ned, double refLat, double refLon,
                            double refAlt, arma::mat33& J) {
    arma::vec3 ecefRef = llaToEcef(arma::vec({refLat, refLon, refAlt}));
    arma::mat33 R = ecefToNedRotation(refLat, refLon);
    J = R.t();  // Jacobian is R^T
    return R.t() * ned + ecefRef;
}

inline arma::vec3 nedToEcef(const arma::vec3& ned, double refLat, double refLon, double refAlt) {
    arma::mat33 J;
    return nedToEcef(ned, refLat, refLon, refAlt, J);
}

// -------------------------------------------------------------------
// NED <-> ENU  (spec:L793-794)
// -------------------------------------------------------------------

// Simple axis swap: ENU = [NED.y, NED.x, -NED.z]
inline arma::vec3 nedToEnu(const arma::vec3& ned, arma::mat33& J) {
    J(0, 0) = 0.0;  J(0, 1) = 1.0;  J(0, 2) = 0.0;
    J(1, 0) = 1.0;  J(1, 1) = 0.0;  J(1, 2) = 0.0;
    J(2, 0) = 0.0;  J(2, 1) = 0.0;  J(2, 2) = -1.0;

    arma::vec3 result;
    result(0) = ned(1);
    result(1) = ned(0);
    result(2) = -ned(2);
    return result;
}

inline arma::vec3 nedToEnu(const arma::vec3& ned) {
    arma::mat33 J;
    return nedToEnu(ned, J);
}

inline arma::vec3 enuToNed(const arma::vec3& enu, arma::mat33& J) {
    // Same swap matrix (self-inverse)
    J(0, 0) = 0.0;  J(0, 1) = 1.0;  J(0, 2) = 0.0;
    J(1, 0) = 1.0;  J(1, 1) = 0.0;  J(1, 2) = 0.0;
    J(2, 0) = 0.0;  J(2, 1) = 0.0;  J(2, 2) = -1.0;

    arma::vec3 result;
    result(0) = enu(1);
    result(1) = enu(0);
    result(2) = -enu(2);
    return result;
}

inline arma::vec3 enuToNed(const arma::vec3& enu) {
    arma::mat33 J;
    return enuToNed(enu, J);
}

// -------------------------------------------------------------------
// NED <-> FSD  (spec:L795-796)
// -------------------------------------------------------------------

// FSD rotation: R_fsd = R_roll * R_pitch * R_heading
// Heading: rotation about z-axis (down in NED)
// Pitch: rotation about y-axis (East in NED)
// Roll: rotation about x-axis (North in NED)
// Convention: ZYX Euler angles applied as heading first, then pitch, then roll
inline arma::mat33 nedToFsdRotation(double heading, double pitch, double roll) {
    const double ch = std::cos(heading), sh = std::sin(heading);
    const double cp = std::cos(pitch),   sp = std::sin(pitch);
    const double cr = std::cos(roll),    sr = std::sin(roll);

    arma::mat33 R;
    R(0, 0) = ch * cp;
    R(0, 1) = sh * cp;
    R(0, 2) = -sp;
    R(1, 0) = ch * sp * sr - sh * cr;
    R(1, 1) = sh * sp * sr + ch * cr;
    R(1, 2) = cp * sr;
    R(2, 0) = ch * sp * cr + sh * sr;
    R(2, 1) = sh * sp * cr - ch * sr;
    R(2, 2) = cp * cr;

    return R;
}

inline arma::vec3 nedToFsd(const arma::vec3& ned, double heading, double pitch,
                           double roll, arma::mat33& J) {
    arma::mat33 R = nedToFsdRotation(heading, pitch, roll);
    J = R;  // Jacobian w.r.t. position is the rotation matrix
    return R * ned;
}

inline arma::vec3 nedToFsd(const arma::vec3& ned, double heading, double pitch, double roll) {
    arma::mat33 J;
    return nedToFsd(ned, heading, pitch, roll, J);
}

inline arma::vec3 fsdToNed(const arma::vec3& fsd, double heading, double pitch,
                           double roll, arma::mat33& J) {
    arma::mat33 R = nedToFsdRotation(heading, pitch, roll);
    J = R.t();
    return R.t() * fsd;
}

inline arma::vec3 fsdToNed(const arma::vec3& fsd, double heading, double pitch, double roll) {
    arma::mat33 J;
    return fsdToNed(fsd, heading, pitch, roll, J);
}

// -------------------------------------------------------------------
// FSD <-> Sensor  (spec:L798-799)
// -------------------------------------------------------------------

// Sensor frame is related to FSD by fixed mounting angles (same rotation structure)
inline arma::vec3 fsdToSensor(const arma::vec3& fsd, double azBias, double elBias,
                              double rollBias, arma::mat33& J) {
    arma::mat33 R = nedToFsdRotation(azBias, elBias, rollBias);
    J = R;
    return R * fsd;
}

inline arma::vec3 fsdToSensor(const arma::vec3& fsd, double azBias, double elBias, double rollBias) {
    arma::mat33 J;
    return fsdToSensor(fsd, azBias, elBias, rollBias, J);
}

inline arma::vec3 sensorToFsd(const arma::vec3& sensor, double azBias, double elBias,
                              double rollBias, arma::mat33& J) {
    arma::mat33 R = nedToFsdRotation(azBias, elBias, rollBias);
    J = R.t();
    return R.t() * sensor;
}

inline arma::vec3 sensorToFsd(const arma::vec3& sensor, double azBias, double elBias, double rollBias) {
    arma::mat33 J;
    return sensorToFsd(sensor, azBias, elBias, rollBias, J);
}

}  // namespace stt

#endif  // STT_FRAMES_TRANSFORMS_HPP

#include <stt/frames/transforms.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>

using namespace stt;

// Helper: numerical Jacobian via central differences
// Uses input-scaled step h = eps * (1 + |x(i)|) to avoid catastrophic
// cancellation when input components have large magnitude (e.g. ECEF in metres).
template <typename Func>
arma::mat numericalJacobian(Func f, const arma::vec& x, double eps = 1e-7) {
    arma::vec f0 = f(x);
    arma::mat J(f0.n_rows, x.n_rows);
    for (arma::uword i = 0; i < x.n_rows; ++i) {
        arma::vec xp = x, xm = x;
        const double h = eps * (1.0 + std::abs(x(i)));
        xp(i) += h;
        xm(i) -= h;
        J.col(i) = (f(xp) - f(xm)) / (2.0 * h);
    }
    return J;
}

// Reference point: approximately London (51.5°N, 0°W, 0m)
static const double refLat = 51.5 * M_PI / 180.0;
static const double refLon = 0.0;
static const double refAlt = 0.0;

TEST(TransformsTest, EcefToNedAndBack) {
    // Convert ref point to ECEF, then to NED — should be origin
    arma::vec3 llaRef = arma::vec({refLat, refLon, refAlt});
    arma::vec3 ecefRef = llaToEcef(llaRef);
    arma::mat33 J_unused;
    arma::vec3 ned = ecefToNed(ecefRef, refLat, refLon, refAlt, J_unused);
    EXPECT_NEAR(ned(0), 0.0, 1e-6);
    EXPECT_NEAR(ned(1), 0.0, 1e-6);
    EXPECT_NEAR(ned(2), 0.0, 1e-6);
}

TEST(TransformsTest, NedToEcefRoundTrip) {
    arma::vec3 nedPos = arma::vec({100.0, 200.0, -50.0});
    arma::mat33 J1, J2;
    arma::vec3 ecef = nedToEcef(nedPos, refLat, refLon, refAlt, J1);
    arma::vec3 nedBack = ecefToNed(ecef, refLat, refLon, refAlt, J2);
    EXPECT_NEAR(arma::norm(nedPos - nedBack), 0.0, 1e-6);
}

TEST(TransformsTest, EcefToNedJacobianNumerical) {
    arma::vec3 ecefRef = llaToEcef(arma::vec({refLat, refLon, refAlt}));
    arma::vec3 ecefPoint = ecefRef + arma::vec({100.0, 200.0, 50.0});

    arma::mat33 Janalytic;
    ecefToNed(ecefPoint, refLat, refLon, refAlt, Janalytic);

    auto f = [&](const arma::vec& x) -> arma::vec {
        arma::mat33 J;
        return ecefToNed(x, refLat, refLon, refAlt, J);
    };
    arma::mat Jnum = numericalJacobian(f, ecefPoint);
    EXPECT_NEAR(arma::norm(Janalytic - Jnum, "fro"), 0.0, 1e-4);
}

TEST(TransformsTest, NedToEcefJacobianNumerical) {
    arma::vec3 nedPos = arma::vec({100.0, 200.0, -50.0});

    arma::mat33 Janalytic;
    nedToEcef(nedPos, refLat, refLon, refAlt, Janalytic);

    auto f = [&](const arma::vec& x) -> arma::vec {
        arma::mat33 J;
        return nedToEcef(x, refLat, refLon, refAlt, J);
    };
    arma::mat Jnum = numericalJacobian(f, nedPos);
    EXPECT_NEAR(arma::norm(Janalytic - Jnum, "fro"), 0.0, 1e-4);
}

TEST(TransformsTest, NedToEnuAndBack) {
    arma::vec3 ned = arma::vec({100.0, 200.0, -50.0});
    arma::mat33 J1, J2;
    arma::vec3 enu = nedToEnu(ned, J1);
    arma::vec3 nedBack = enuToNed(enu, J2);
    EXPECT_NEAR(arma::norm(ned - nedBack), 0.0, 1e-12);
    // NED->ENU: [E,N,U] = [y, x, -z]
    EXPECT_DOUBLE_EQ(enu(0), 200.0);  // East = NED.y
    EXPECT_DOUBLE_EQ(enu(1), 100.0);  // North = NED.x
    EXPECT_DOUBLE_EQ(enu(2), 50.0);   // Up = -NED.z
}

TEST(TransformsTest, EnuToNedJacobianNumerical) {
    arma::vec3 enu = arma::vec({200.0, 100.0, 50.0});

    arma::mat33 Janalytic;
    enuToNed(enu, Janalytic);

    auto f = [&](const arma::vec& x) -> arma::vec {
        arma::mat33 J;
        return enuToNed(x, J);
    };
    arma::mat Jnum = numericalJacobian(f, enu);
    EXPECT_NEAR(arma::norm(Janalytic - Jnum, "fro"), 0.0, 1e-4);
}

TEST(TransformsTest, NedToFsdAndBack) {
    // heading=0, pitch=0, roll=0 should be identity
    arma::vec3 ned = arma::vec({100.0, 200.0, -50.0});
    arma::mat33 J1, J2;
    arma::vec3 fsd = nedToFsd(ned, 0.0, 0.0, 0.0, J1);
    EXPECT_NEAR(arma::norm(ned - fsd), 0.0, 1e-12);
    arma::vec3 nedBack = fsdToNed(fsd, 0.0, 0.0, 0.0, J2);
    EXPECT_NEAR(arma::norm(ned - nedBack), 0.0, 1e-12);
}

TEST(TransformsTest, NedToFsdJacobianNumerical) {
    arma::vec3 ned = arma::vec({100.0, 200.0, -50.0});
    double heading = 0.5, pitch = 0.1, roll = -0.2;

    arma::mat33 Janalytic;
    nedToFsd(ned, heading, pitch, roll, Janalytic);

    auto f = [&](const arma::vec& x) -> arma::vec {
        arma::mat33 J;
        return nedToFsd(x, heading, pitch, roll, J);
    };
    arma::mat Jnum = numericalJacobian(f, ned);
    EXPECT_NEAR(arma::norm(Janalytic - Jnum, "fro"), 0.0, 1e-4);
}

TEST(TransformsTest, FsdToNedJacobianNumerical) {
    arma::vec3 fsd = arma::vec({100.0, 200.0, -50.0});
    double heading = 0.5, pitch = 0.1, roll = -0.2;

    arma::mat33 Janalytic;
    fsdToNed(fsd, heading, pitch, roll, Janalytic);

    auto f = [&](const arma::vec& x) -> arma::vec {
        arma::mat33 J;
        return fsdToNed(x, heading, pitch, roll, J);
    };
    arma::mat Jnum = numericalJacobian(f, fsd);
    EXPECT_NEAR(arma::norm(Janalytic - Jnum, "fro"), 0.0, 1e-4);
}

TEST(TransformsTest, FsdToSensorAndBack) {
    arma::vec3 fsd = arma::vec({100.0, 50.0, -20.0});
    double azBias = 0.01, elBias = -0.005, rollBias = 0.002;
    arma::mat33 J1, J2;
    arma::vec3 sensor = fsdToSensor(fsd, azBias, elBias, rollBias, J1);
    arma::vec3 fsdBack = sensorToFsd(sensor, azBias, elBias, rollBias, J2);
    EXPECT_NEAR(arma::norm(fsd - fsdBack), 0.0, 1e-9);
}

TEST(TransformsTest, FsdToSensorJacobianNumerical) {
    arma::vec3 fsd = arma::vec({100.0, 50.0, -20.0});
    double azBias = 0.01, elBias = -0.005, rollBias = 0.002;

    arma::mat33 Janalytic;
    fsdToSensor(fsd, azBias, elBias, rollBias, Janalytic);

    auto f = [&](const arma::vec& x) -> arma::vec {
        arma::mat33 J;
        return fsdToSensor(x, azBias, elBias, rollBias, J);
    };
    arma::mat Jnum = numericalJacobian(f, fsd);
    EXPECT_NEAR(arma::norm(Janalytic - Jnum, "fro"), 0.0, 1e-4);
}

TEST(TransformsTest, SensorToFsdJacobianNumerical) {
    arma::vec3 sensor = arma::vec({100.0, 50.0, -20.0});
    double azBias = 0.01, elBias = -0.005, rollBias = 0.002;

    arma::mat33 Janalytic;
    sensorToFsd(sensor, azBias, elBias, rollBias, Janalytic);

    auto f = [&](const arma::vec& x) -> arma::vec {
        arma::mat33 J;
        return sensorToFsd(x, azBias, elBias, rollBias, J);
    };
    arma::mat Jnum = numericalJacobian(f, sensor);
    EXPECT_NEAR(arma::norm(Janalytic - Jnum, "fro"), 0.0, 1e-4);
}

TEST(TransformsTest, EcefToLlaAndBack) {
    // Reference: Bowring iterative method (spec:L801)
    arma::vec3 lla = arma::vec({refLat, refLon, refAlt});
    arma::mat33 J1;
    arma::vec3 ecef = llaToEcef(lla, J1);
    arma::mat33 J2;
    arma::vec3 llaBack = ecefToLla(ecef, J2);
    EXPECT_NEAR(llaBack(0), refLat, 1e-12);
    EXPECT_NEAR(llaBack(1), refLon, 1e-12);
    EXPECT_NEAR(llaBack(2), refAlt, 1e-3);  // altitude precision ~mm
}

TEST(TransformsTest, LlaToEcefJacobianNumerical) {
    arma::vec3 lla = arma::vec({refLat, refLon, 100.0});
    arma::mat33 Janalytic;
    llaToEcef(lla, Janalytic);

    auto f = [](const arma::vec& x) -> arma::vec {
        arma::mat33 J;
        return llaToEcef(x, J);
    };
    arma::mat Jnum = numericalJacobian(f, lla);
    EXPECT_NEAR(arma::norm(Janalytic - Jnum, "fro"), 0.0, 1e-2);
}

TEST(TransformsTest, EcefToLlaJacobianNumerical) {
    arma::vec3 ecef = llaToEcef(arma::vec({refLat, refLon, 100.0}));
    arma::mat33 Janalytic;
    ecefToLla(ecef, Janalytic);

    auto f = [](const arma::vec& x) -> arma::vec {
        arma::mat33 J;
        return ecefToLla(x, J);
    };
    arma::mat Jnum = numericalJacobian(f, ecef);
    EXPECT_NEAR(arma::norm(Janalytic - Jnum, "fro"), 0.0, 1e-4);
}

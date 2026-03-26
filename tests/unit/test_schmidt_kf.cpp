#include <stt/filters/schmidt_kalman_filter.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <stt/platform/considered_state.hpp>
#include <gtest/gtest.h>
#include <armadillo>
#include <cmath>

using namespace stt;

TEST(SchmidtKFTest, Construction) {
    SchmidtKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.consideredInitialState = arma::zeros(3);
    params.consideredInitialCov = arma::eye(3, 3) * 0.01;

    SchmidtKF<ConstantVelocity3D<>, AzElRange<NED>, ConsideredState<3>> tracker(params);
}

TEST(SchmidtKFTest, ConsideredStatesNeverUpdated) {
    SchmidtKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    params.consideredInitialState = arma::vec({0.01, -0.005, 0.002});  // sensor biases
    params.consideredInitialCov = arma::eye(3, 3) * 0.001;
    // For simplicity, H_c = I (additive biases on az/el/r)
    params.consideredJacobian = [](const arma::vec&, const arma::vec&, const arma::vec&) {
        return arma::eye(3, 3);
    };

    SchmidtKF<ConstantVelocity3D<>, AzElRange<NED>, ConsideredState<3>> tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);

    arma::vec c_initial = params.consideredInitialState;

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    for (arma::uword i = 0; i < 10; ++i) {
        tracker.predict(1.0);
        arma::vec x = tracker.getState();
        double r = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        tracker.update({az, el, r}, R, platform);
    }

    // Considered states should be unchanged (spec:L325-326)
    arma::vec c_final = tracker.getConsideredState();
    EXPECT_NEAR(arma::norm(c_final - c_initial), 0.0, 1e-12);
}

TEST(SchmidtKFTest, WiderCovarianceThanEKF) {
    // SchmidtKF should produce wider covariance than EKF (accounts for biases)
    SchmidtKFParams<ConstantVelocity3D<>> skf_params;
    skf_params.q = 1.0;
    skf_params.consideredInitialState = arma::zeros(3);
    skf_params.consideredInitialCov = arma::eye(3, 3) * 0.01;
    skf_params.consideredJacobian = [](const arma::vec&, const arma::vec&, const arma::vec&) {
        return arma::eye(3, 3);
    };

    EKFParams<ConstantVelocity3D<>> ekf_params;
    ekf_params.q = 1.0;

    SchmidtKF<ConstantVelocity3D<>, AzElRange<NED>, ConsideredState<3>> skf(skf_params);
    EKF<ConstantVelocity3D<>, AzElRange<NED>> ekf(ekf_params);

    arma::vec x0 = {5000, 3000, -1000, 10, 5, -2};
    arma::mat P0 = arma::eye(6, 6) * 500.0;
    skf.setState(x0, P0);
    ekf.setState(x0, P0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));

    for (arma::uword i = 0; i < 20; ++i) {
        skf.predict(1.0);
        ekf.predict(1.0);
        arma::vec x = ekf.getState();
        double r = arma::norm(x.subvec(0, 2));
        double az = std::atan2(x(1), x(0));
        double el = std::atan2(-x(2), std::sqrt(x(0)*x(0)+x(1)*x(1)));
        arma::vec z = {az, el, r};
        skf.update(z, R, platform);
        ekf.update(z, R, platform);
    }

    // SchmidtKF covariance should be at least as large (wider uncertainty)
    EXPECT_GE(arma::trace(skf.getCovariance()), arma::trace(ekf.getCovariance()) - 1e-6);
}

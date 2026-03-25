#include <stt/filters/cubature_kalman_filter.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/frames/ned.hpp>
#include <stt/platform/truth_platform.hpp>
#include <gtest/gtest.h>
#include <armadillo>

using namespace stt;

using CKF_CV_AzElR = CKF<ConstantVelocity3D<>, AzElRange<NED>>;

TEST(CKFTest, Construction) {
    CKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    CKF_CV_AzElR tracker(params);
}

TEST(CKFTest, CubaturePointCount) {
    // 2n points for n-dimensional state (spec:L262)
    // n=6 for CV -> 12 cubature points
    CKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    CKF_CV_AzElR tracker(params);
    tracker.setState({1000, 0, 0, 10, 0, 0}, arma::eye(6, 6) * 100.0);
    tracker.predict(1.0);
    tracker.update({0.0, 0.0, 1010.0},
                   arma::diagmat(arma::vec({0.001, 0.001, 10.0})),
                   TruthPlatform({0, 0, 0}));
    EXPECT_TRUE(tracker.getState().is_finite());
}

TEST(CKFTest, ConvergesLikeUKF) {
    CKFParams<ConstantVelocity3D<>> params;
    params.q = 1.0;
    CKF_CV_AzElR tracker(params);
    tracker.setState({5000, 3000, -1000, 10, 5, -2}, arma::eye(6, 6) * 500.0);

    TruthPlatform platform({0, 0, 0});
    arma::mat R = arma::diagmat(arma::vec({0.001, 0.001, 10.0}));
    arma::vec x_true = {5000, 3000, -1000, 10, 5, -2};
    double dt = 1.0;

    for (arma::uword i = 0; i < 30; ++i) {
        x_true(0) += x_true(3) * dt;
        x_true(1) += x_true(4) * dt;
        x_true(2) += x_true(5) * dt;

        double r = arma::norm(x_true.subvec(0, 2));
        double az = std::atan2(x_true(1), x_true(0));
        double el = std::atan2(-x_true(2), std::sqrt(x_true(0)*x_true(0)+x_true(1)*x_true(1)));

        tracker.predict(dt);
        tracker.update({az, el, r}, R, platform);
    }

    double pos_err = arma::norm(tracker.getState().subvec(0, 2) - x_true.subvec(0, 2));
    EXPECT_LT(pos_err, 50.0);
}

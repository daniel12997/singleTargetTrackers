#include <stt/utils/angle_wrap.hpp>
#include <gtest/gtest.h>
#include <cmath>

using stt::AngleWrap;

TEST(AngleWrapTest, SubtractionWrapsToMinusPiPi) {
    // Near the +/- pi boundary (spec:L733)
    AngleWrap<double> a(3.0);
    AngleWrap<double> b(-3.0);
    double diff = a - b;
    // 3.0 - (-3.0) = 6.0, wrapped to 6.0 - 2*pi ≈ -0.2832
    EXPECT_NEAR(diff, 6.0 - 2.0 * M_PI, 1e-12);
}

TEST(AngleWrapTest, SubtractionNoWrapNeeded) {
    AngleWrap<double> a(1.0);
    AngleWrap<double> b(0.5);
    double diff = a - b;
    EXPECT_NEAR(diff, 0.5, 1e-12);
}

TEST(AngleWrapTest, SubtractionNegativeSide) {
    AngleWrap<double> a(-3.0);
    AngleWrap<double> b(3.0);
    double diff = a - b;
    // -3.0 - 3.0 = -6.0, wrapped to -6.0 + 2*pi ≈ 0.2832
    EXPECT_NEAR(diff, -6.0 + 2.0 * M_PI, 1e-12);
}

TEST(AngleWrapTest, ImplicitConversionToDouble) {
    AngleWrap<double> a(1.5);
    double val = a;
    EXPECT_DOUBLE_EQ(val, 1.5);
}

TEST(AngleWrapTest, ImplicitConversionFromDouble) {
    AngleWrap<double> a = 1.5;
    EXPECT_DOUBLE_EQ(static_cast<double>(a), 1.5);
}

TEST(AngleWrapTest, ComparisonOperators) {
    // Comparison on wrapped value in [-pi, pi] (spec:L733)
    AngleWrap<double> a(3.14);
    AngleWrap<double> b(-3.14);
    EXPECT_TRUE(a > b);  // 3.14 > -3.14 in [-pi, pi] range

    AngleWrap<double> c(1.0);
    AngleWrap<double> d(1.0);
    EXPECT_TRUE(c == d);
    EXPECT_FALSE(c != d);
    EXPECT_FALSE(c < d);
    EXPECT_TRUE(c <= d);
    EXPECT_TRUE(c >= d);
}

TEST(AngleWrapTest, ComparisonWrapsBeforeComparing) {
    // Values outside [-pi, pi] must be wrapped before comparison (spec:L733)
    AngleWrap<double> a(7.0);   // wrap(7.0) ≈ 0.717
    AngleWrap<double> b(3.14);  // 3.14 < pi, so wrap(3.14) ≈ 3.14
    EXPECT_TRUE(a < b);  // 0.717 < 3.14 (after wrapping)
    EXPECT_FALSE(a > b);
}

TEST(AngleWrapTest, ExactPiBoundary) {
    AngleWrap<double> a(M_PI);
    AngleWrap<double> b(-M_PI);
    double diff = a - b;
    // pi - (-pi) = 2*pi, wrapped to 0
    EXPECT_NEAR(diff, 0.0, 1e-12);
}

TEST(AngleWrapTest, ZeroDifference) {
    AngleWrap<double> a(2.0);
    AngleWrap<double> b(2.0);
    EXPECT_NEAR(a - b, 0.0, 1e-12);
}

TEST(AngleWrapTest, LargeValues) {
    // Values well outside [-pi, pi] — stored as-is, wrapping on subtraction only
    AngleWrap<double> a(10.0);
    AngleWrap<double> b(3.0);
    double diff = a - b;
    // 7.0 wrapped to 7.0 - 2*pi ≈ 0.7168
    EXPECT_NEAR(diff, 7.0 - 2.0 * M_PI, 1e-12);
}

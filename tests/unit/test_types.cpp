// test_types.cpp — tests for stt/types.hpp: fixed-size aliases and effective_dims.

#include <stt/types.hpp>
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/motion/constant_acceleration.hpp>
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/none_platform.hpp>
#include <stt/platform/truth_platform.hpp>
#include <stt/platform/covariance_platform.hpp>
#include <stt/platform/considered_state.hpp>
#include <gtest/gtest.h>
#include <type_traits>

using namespace stt;

// ---------------------------------------------------------------------------
// Type alias verification
// ---------------------------------------------------------------------------

TEST(TypesTest, StateVecIsFixedSize) {
    StateVec<6> v;
    v.zeros();
    EXPECT_EQ(v.n_elem, 6u);
    EXPECT_TRUE((std::is_same<decltype(v), arma::vec::fixed<6>>::value));
}

TEST(TypesTest, StateVecDifferentSizes) {
    StateVec<3> v3;
    StateVec<9> v9;
    StateVec<12> v12;
    v3.zeros(); v9.zeros(); v12.zeros();
    EXPECT_EQ(v3.n_elem, 3u);
    EXPECT_EQ(v9.n_elem, 9u);
    EXPECT_EQ(v12.n_elem, 12u);
}

TEST(TypesTest, StateMatIsFixedSize) {
    StateMat<6> m;
    m.zeros();
    EXPECT_EQ(m.n_rows, 6u);
    EXPECT_EQ(m.n_cols, 6u);
    EXPECT_TRUE((std::is_same<decltype(m), arma::mat::fixed<6, 6>>::value));
}

TEST(TypesTest, MeasVecIsFixedSize) {
    MeasVec<3> v;
    v.zeros();
    EXPECT_EQ(v.n_elem, 3u);
    EXPECT_TRUE((std::is_same<decltype(v), arma::vec::fixed<3>>::value));
}

TEST(TypesTest, MeasMatIsFixedSize) {
    MeasMat<3> m;
    m.zeros();
    EXPECT_EQ(m.n_rows, 3u);
    EXPECT_EQ(m.n_cols, 3u);
}

TEST(TypesTest, GainMatDimensions) {
    GainMat<6, 3> K;
    K.zeros();
    EXPECT_EQ(K.n_rows, 6u);
    EXPECT_EQ(K.n_cols, 3u);
    EXPECT_TRUE((std::is_same<decltype(K), arma::mat::fixed<6, 3>>::value));
}

TEST(TypesTest, ObsMatDimensions) {
    ObsMat<3, 6> H;
    H.zeros();
    EXPECT_EQ(H.n_rows, 3u);
    EXPECT_EQ(H.n_cols, 6u);
    EXPECT_TRUE((std::is_same<decltype(H), arma::mat::fixed<3, 6>>::value));
}

TEST(TypesTest, FixedMatDimensions) {
    FixedMat<4, 7> M;
    M.zeros();
    EXPECT_EQ(M.n_rows, 4u);
    EXPECT_EQ(M.n_cols, 7u);
}

// ---------------------------------------------------------------------------
// effective_dims — non-augmented cases
// ---------------------------------------------------------------------------

TEST(EffectiveDimsTest, NonePlatform) {
    constexpr arma::uword dim =
        effective_dims<ConstantVelocity3D<>, NonePlatform>::N;
    EXPECT_EQ(dim, 6u);
}

TEST(EffectiveDimsTest, TruthPlatform) {
    // TruthPlatform does NOT change effective dimension
    constexpr arma::uword dim =
        effective_dims<ConstantVelocity3D<>, TruthPlatform>::N;
    EXPECT_EQ(dim, 6u);
}

TEST(EffectiveDimsTest, ConsideredState) {
    // ConsideredState does NOT change effective dimension
    constexpr arma::uword dim =
        effective_dims<ConstantVelocity3D<>, ConsideredState<3>>::N;
    EXPECT_EQ(dim, 6u);
}

TEST(EffectiveDimsTest, CovariancePlatformMeasNoiseProp) {
    // CovariancePlatform<MeasNoiseProp> does NOT change effective dimension
    constexpr arma::uword dim =
        effective_dims<ConstantVelocity3D<>, CovariancePlatform<MeasNoiseProp>>::N;
    EXPECT_EQ(dim, 6u);
}

// ---------------------------------------------------------------------------
// effective_dims — augmented cases
// ---------------------------------------------------------------------------

TEST(EffectiveDimsTest, AugmentedState3) {
    constexpr arma::uword dim =
        effective_dims<ConstantVelocity3D<>, AugmentedState<3>>::N;
    EXPECT_EQ(dim, 9u);
}

TEST(EffectiveDimsTest, AugmentedState6) {
    constexpr arma::uword dim =
        effective_dims<ConstantVelocity3D<>, AugmentedState<6>>::N;
    EXPECT_EQ(dim, 12u);
}

TEST(EffectiveDimsTest, AugmentedStateArbitrary) {
    // AugmentedState no longer restricted to 3/6
    constexpr arma::uword dim =
        effective_dims<ConstantVelocity3D<>, AugmentedState<4>>::N;
    EXPECT_EQ(dim, 10u);
}

TEST(EffectiveDimsTest, CovariancePlatformAugmented3) {
    // CovariancePlatform<AugmentedState<3>> DOES augment the state
    constexpr arma::uword dim =
        effective_dims<ConstantVelocity3D<>,
                       CovariancePlatform<AugmentedState<3>>>::N;
    EXPECT_EQ(dim, 9u);
}

TEST(EffectiveDimsTest, CovariancePlatformAugmented6) {
    constexpr arma::uword dim =
        effective_dims<ConstantVelocity3D<>,
                       CovariancePlatform<AugmentedState<6>>>::N;
    EXPECT_EQ(dim, 12u);
}

// ---------------------------------------------------------------------------
// effective_dims — with different motion models
// ---------------------------------------------------------------------------

TEST(EffectiveDimsTest, ConstantAccelNonAugmented) {
    constexpr arma::uword dim =
        effective_dims<ConstantAcceleration3D<>, NonePlatform>::N;
    EXPECT_EQ(dim, 9u);
}

TEST(EffectiveDimsTest, ConstantAccelAugmented3) {
    constexpr arma::uword dim =
        effective_dims<ConstantAcceleration3D<>, AugmentedState<3>>::N;
    EXPECT_EQ(dim, 12u);
}

// ---------------------------------------------------------------------------
// is_variable_measurement
// ---------------------------------------------------------------------------

TEST(VariableMeasurementTest, DefaultIsFalse) {
    // For any non-specialized type, is_variable_measurement is false
    EXPECT_FALSE(is_variable_measurement<int>::value);
}

// Stub type specialized as true_type to verify the customization point works
struct StubVariableMeas {};
namespace stt {
template <>
struct is_variable_measurement<StubVariableMeas> : std::true_type {};
}  // namespace stt

TEST(VariableMeasurementTest, SpecializedIsTrue) {
    EXPECT_TRUE(stt::is_variable_measurement<StubVariableMeas>::value);
}

// ---------------------------------------------------------------------------
// is_augmented_state with CovariancePlatform wrapper
// ---------------------------------------------------------------------------

TEST(AugmentedStateTraitTest, CovariancePlatformAugmentedIsAugmented) {
    // CovariancePlatform<AugmentedState<N>> should be detected as augmented
    EXPECT_TRUE((is_augmented_state<CovariancePlatform<AugmentedState<3>>>::value));
    EXPECT_TRUE((is_augmented_state<CovariancePlatform<AugmentedState<6>>>::value));
}

TEST(AugmentedStateTraitTest, CovariancePlatformMeasNoiseIsNotAugmented) {
    EXPECT_FALSE((is_augmented_state<CovariancePlatform<MeasNoiseProp>>::value));
}

TEST(AugmentedStateTraitTest, AugmentedStateDimViaCovariancePlatform) {
    EXPECT_EQ((augmented_state_dim<CovariancePlatform<AugmentedState<3>>>::value), 3);
    EXPECT_EQ((augmented_state_dim<CovariancePlatform<AugmentedState<6>>>::value), 6);
}

// ---------------------------------------------------------------------------
// Compile-time constexpr verification
// ---------------------------------------------------------------------------

TEST(TypesTest, EffectiveDimsIsConstexpr) {
    // Verify these are truly compile-time constants usable in static_assert
    static_assert(effective_dims<ConstantVelocity3D<>, NonePlatform>::N == 6,
                  "CV3D NonePlatform should be 6");
    static_assert(effective_dims<ConstantVelocity3D<>, AugmentedState<3>>::N == 9,
                  "CV3D AugmentedState<3> should be 9");
    static_assert(
        effective_dims<ConstantVelocity3D<>,
                       CovariancePlatform<AugmentedState<3>>>::N == 9,
        "CV3D CovariancePlatform<AugmentedState<3>> should be 9");
}

// ---------------------------------------------------------------------------
// Arithmetic on fixed types works correctly
// ---------------------------------------------------------------------------

TEST(TypesTest, StateVecArithmetic) {
    StateVec<6> a, b;
    a.fill(1.0);
    b.fill(2.0);
    StateVec<6> c = a + b;
    for (arma::uword i = 0; i < 6; ++i) {
        EXPECT_DOUBLE_EQ(c(i), 3.0);
    }
}

TEST(TypesTest, StateMatIdentity) {
    StateMat<6> I;
    I.eye();
    for (arma::uword i = 0; i < 6; ++i) {
        for (arma::uword j = 0; j < 6; ++j) {
            if (i == j) {
                EXPECT_DOUBLE_EQ(I(i, j), 1.0);
            } else {
                EXPECT_DOUBLE_EQ(I(i, j), 0.0);
            }
        }
    }
}

TEST(TypesTest, GainMatMultiplication) {
    GainMat<6, 3> K;
    K.zeros();
    K(0, 0) = 1.0;
    K(3, 1) = 2.0;

    MeasVec<3> z;
    z.fill(1.0);

    StateVec<6> result = K * z;
    EXPECT_DOUBLE_EQ(result(0), 1.0);
    EXPECT_DOUBLE_EQ(result(3), 2.0);
    EXPECT_DOUBLE_EQ(result(1), 0.0);
}

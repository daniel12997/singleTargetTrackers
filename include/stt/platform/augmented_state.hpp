#ifndef STT_PLATFORM_AUGMENTED_STATE_HPP
#define STT_PLATFORM_AUGMENTED_STATE_HPP

// AugmentedState<N> — platform policy that enlarges the state vector by N states.
// N=3: sensor position [sx, sy, sz]
// N=6: sensor position + velocity [sx, sy, sz, svx, svy, svz]
// Must be specified in the tracker template signature (spec:L45-53).

#include <type_traits>

namespace stt {

// Forward declaration for CovariancePlatform specializations
template <typename Policy>
struct CovariancePlatform;

template <int N>
struct AugmentedState {
    static_assert(N > 0, "AugmentedState dimension must be positive");
    static constexpr int kAugDim = N;
};

// Type trait to detect AugmentedState
template <typename T>
struct is_augmented_state : std::false_type {};

template <int N>
struct is_augmented_state<AugmentedState<N>> : std::true_type {};

// CovariancePlatform<AugmentedState<N>> also counts as augmented —
// the covariance wrapper preserves the augmentation semantics.
template <int N>
struct is_augmented_state<CovariancePlatform<AugmentedState<N>>> : std::true_type {};

// Trait to get augmented state dimension (0 for non-AugmentedState types)
template <typename T>
struct augmented_state_dim : std::integral_constant<int, 0> {};

template <int N>
struct augmented_state_dim<AugmentedState<N>> : std::integral_constant<int, N> {};

// CovariancePlatform<AugmentedState<N>> carries the same augmented dimension.
template <int N>
struct augmented_state_dim<CovariancePlatform<AugmentedState<N>>> : std::integral_constant<int, N> {};

}  // namespace stt

#endif  // STT_PLATFORM_AUGMENTED_STATE_HPP

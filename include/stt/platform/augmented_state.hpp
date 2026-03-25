#ifndef STT_PLATFORM_AUGMENTED_STATE_HPP
#define STT_PLATFORM_AUGMENTED_STATE_HPP

// AugmentedState<N> — platform policy that enlarges the state vector by N states.
// N=3: sensor position [sx, sy, sz]
// N=6: sensor position + velocity [sx, sy, sz, svx, svy, svz]
// Must be specified in the tracker template signature (spec:L45-53).

#include <type_traits>

namespace stt {

template <int N>
struct AugmentedState {
    static_assert(N == 3 || N == 6, "AugmentedState only supports N=3 (position) or N=6 (position+velocity)");
    static constexpr int kAugDim = N;
};

// Type trait to detect AugmentedState
template <typename T>
struct is_augmented_state : std::false_type {};

template <int N>
struct is_augmented_state<AugmentedState<N>> : std::true_type {};

}  // namespace stt

#endif  // STT_PLATFORM_AUGMENTED_STATE_HPP

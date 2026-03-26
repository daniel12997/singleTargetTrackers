#ifndef STT_PLATFORM_CONSIDERED_STATE_HPP
#define STT_PLATFORM_CONSIDERED_STATE_HPP

// ConsideredState<N> — platform policy for Schmidt-Kalman filter.
// Considered parameters contribute to covariance but are never estimated (spec:L293-329).
// Mutually exclusive with AugmentedState<N> (spec:L329).
// Only valid with SchmidtKF (spec:L329).

#include <type_traits>

namespace stt {

// ConsideredState<N> is only valid with SchmidtKF (spec:L329).
// Using it with EKF/UKF/etc will compile but will not correctly implement
// the considered-parameter covariance partitioning.
template <int N>
struct ConsideredState {
    static_assert(N > 0, "ConsideredState dimension must be positive");
    static constexpr int kConsideredDim = N;
};

// Type trait to detect ConsideredState
template <typename T>
struct is_considered_state : std::false_type {};

template <int N>
struct is_considered_state<ConsideredState<N>> : std::true_type {};

}  // namespace stt

#endif  // STT_PLATFORM_CONSIDERED_STATE_HPP

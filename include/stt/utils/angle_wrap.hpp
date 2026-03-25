#ifndef STT_UTILS_ANGLE_WRAP_HPP
#define STT_UTILS_ANGLE_WRAP_HPP

// AngleWrap<T> — lightweight value-wrapper with wrapped subtraction.
//
// Subtraction wraps the result to [-pi, pi]. Comparison operators operate
// on the wrapped value in [-pi, pi] (total order, not circular ordering). Implicit
// conversion to/from T. Addition is NOT overloaded — angular corrections
// are applied explicitly where needed.
//
// Reference: spec lines 733-734
// Usage: AngleWrap<double>(a) - AngleWrap<double>(b) gives wrapped difference.

#include <cmath>

namespace stt {

namespace detail {
    static constexpr double kPi = 3.141592653589793238462643383279502884;
}

template <typename T>
class AngleWrap {
public:
    AngleWrap() : value_(0) {}
    AngleWrap(T value) : value_(value) {}  // NOLINT: implicit conversion intended

    operator T() const { return value_; }  // NOLINT: implicit conversion intended

    T value() const { return value_; }

    // Subtraction wraps result to [-pi, pi]
    friend T operator-(AngleWrap lhs, AngleWrap rhs) {
        T diff = lhs.value_ - rhs.value_;
        return wrap(diff);
    }

    // Comparison operators on WRAPPED value in [-pi, pi] (total order, not circular)
    // Per spec:L733 — operators operate on the wrapped value, not the raw stored value.
    friend bool operator==(AngleWrap lhs, AngleWrap rhs) { return wrap(lhs.value_) == wrap(rhs.value_); }
    friend bool operator!=(AngleWrap lhs, AngleWrap rhs) { return wrap(lhs.value_) != wrap(rhs.value_); }
    friend bool operator<(AngleWrap lhs, AngleWrap rhs) { return wrap(lhs.value_) < wrap(rhs.value_); }
    friend bool operator<=(AngleWrap lhs, AngleWrap rhs) { return wrap(lhs.value_) <= wrap(rhs.value_); }
    friend bool operator>(AngleWrap lhs, AngleWrap rhs) { return wrap(lhs.value_) > wrap(rhs.value_); }
    friend bool operator>=(AngleWrap lhs, AngleWrap rhs) { return wrap(lhs.value_) >= wrap(rhs.value_); }

private:
    T value_;

    static T wrap(T angle) {
        // Wrap to [-pi, pi] using fmod-based approach
        const T pi = static_cast<T>(detail::kPi);
        angle = std::fmod(angle + pi, static_cast<T>(2.0) * pi);
        if (angle < 0) angle += static_cast<T>(2.0) * pi;
        return angle - pi;
    }
};

}  // namespace stt

#endif  // STT_UTILS_ANGLE_WRAP_HPP

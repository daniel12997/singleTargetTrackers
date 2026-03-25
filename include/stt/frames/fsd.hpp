#ifndef STT_FRAMES_FSD_HPP
#define STT_FRAMES_FSD_HPP

// FSD<ParentFrame> — Forward-Starboard-Down body-fixed frame.
// State is maintained in ParentFrame; FSD is used only for measurement conversion
// using the platform's current attitude (heading, pitch, roll) (spec:L779-782).
// Reference: Titterton & Weston (2004) for body frame conventions (spec:L1134)

namespace stt {

template <typename ParentFrame>
struct FSD {};

}  // namespace stt

#endif  // STT_FRAMES_FSD_HPP

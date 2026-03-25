#ifndef STT_FRAMES_SENSOR_HPP
#define STT_FRAMES_SENSOR_HPP

// Sensor<ParentFrame> — Sensor-body frame.
// Related to FSD by fixed mounting angles (azBias, elBias, rollBias).
// State is maintained in ParentFrame; Sensor is used only for measurement
// conversion (spec:L780-782).
// Reference: Titterton & Weston (2004) for mounting angle definitions (spec:L1134)

namespace stt {

template <typename ParentFrame>
struct Sensor {};

}  // namespace stt

#endif  // STT_FRAMES_SENSOR_HPP

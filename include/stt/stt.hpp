#ifndef STT_STT_HPP
#define STT_STT_HPP

// Single Target Trackers — include-all header.
// Include this header to access the entire library.

// Filters
#include <stt/filters/kalman_filter.hpp>
#include <stt/filters/extended_kalman_filter.hpp>
#include <stt/filters/iterated_ekf.hpp>
#include <stt/filters/unscented_kalman_filter.hpp>
#include <stt/filters/cubature_kalman_filter.hpp>
#include <stt/filters/information_kalman_filter.hpp>
#include <stt/filters/schmidt_kalman_filter.hpp>
#include <stt/filters/sqrt_kalman_filter.hpp>
#include <stt/filters/sqrt_ekf.hpp>
#include <stt/filters/sqrt_ukf.hpp>
#include <stt/filters/particle_filter.hpp>
#include <stt/filters/bernoulli_particle_filter.hpp>
#include <stt/filters/particle_flow_filter.hpp>
#include <stt/filters/pdaf.hpp>
#include <stt/filters/oosm.hpp>

// Smoothers
#include <stt/smoothers/kalman_smoother.hpp>
#include <stt/smoothers/extended_kalman_smoother.hpp>
#include <stt/smoothers/unscented_kalman_smoother.hpp>
#include <stt/smoothers/track_history.hpp>

// Motion Models
#include <stt/models/motion/constant_velocity.hpp>
#include <stt/models/motion/constant_acceleration.hpp>
#include <stt/models/motion/constant_turn_rate.hpp>
#include <stt/models/motion/singer_acceleration.hpp>
#include <stt/models/motion/ornstein_uhlenbeck.hpp>
#include <stt/models/motion/imm.hpp>
#include <stt/models/motion/angle_space_state.hpp>
#include <stt/models/motion/state_traits.hpp>

// Measurement Models
#include <stt/models/measurement/azimuth.hpp>
#include <stt/models/measurement/elevation.hpp>
#include <stt/models/measurement/range.hpp>
#include <stt/models/measurement/range_rate.hpp>
#include <stt/models/measurement/azimuth_elevation.hpp>
#include <stt/models/measurement/azimuth_range.hpp>
#include <stt/models/measurement/azimuth_range_rate.hpp>
#include <stt/models/measurement/elevation_range.hpp>
#include <stt/models/measurement/elevation_range_rate.hpp>
#include <stt/models/measurement/range_range_rate.hpp>
#include <stt/models/measurement/azimuth_elevation_range.hpp>
#include <stt/models/measurement/azimuth_elevation_range_rate.hpp>
#include <stt/models/measurement/azimuth_range_range_rate.hpp>
#include <stt/models/measurement/elevation_range_range_rate.hpp>
#include <stt/models/measurement/azimuth_elevation_range_range_rate.hpp>
#include <stt/models/measurement/cartesian_position.hpp>
#include <stt/models/measurement/variable_measurement.hpp>

// Frames
#include <stt/frames/ecef.hpp>
#include <stt/frames/ned.hpp>
#include <stt/frames/enu.hpp>
#include <stt/frames/fsd.hpp>
#include <stt/frames/sensor.hpp>
#include <stt/frames/transforms.hpp>

// Platform
#include <stt/platform/truth_platform.hpp>
#include <stt/platform/covariance_platform.hpp>
#include <stt/platform/augmented_state.hpp>
#include <stt/platform/considered_state.hpp>
#include <stt/platform/none_platform.hpp>

// Utilities
#include <stt/utils/angle_wrap.hpp>
#include <stt/utils/covariance_intersection.hpp>

// Benchmark
#include <stt/benchmark/metrics.hpp>
#include <stt/benchmark/monte_carlo.hpp>

#endif  // STT_STT_HPP

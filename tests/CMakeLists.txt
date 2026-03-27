CPMAddPackage(
    NAME googletest
    GITHUB_REPOSITORY google/googletest
    GIT_TAG v1.14.0
    OPTIONS
        "INSTALL_GTEST OFF"
        "gtest_force_shared_crt ON"
)

# Helper function to add a test
function(stt_add_test TEST_NAME TEST_SOURCE)
    add_executable(${TEST_NAME} ${TEST_SOURCE})
    target_link_libraries(${TEST_NAME} PRIVATE stt GTest::gtest_main)
    add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
    # Sanitizer runtime options for Linux — enable symbolization, stack traces,
    # and halt-on-error so failures are caught immediately in CI and locally.
    set_tests_properties(${TEST_NAME} PROPERTIES ENVIRONMENT
        "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:symbolize=1:print_stacktrace=1;\
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1;\
LSAN_OPTIONS=suppressions=${CMAKE_SOURCE_DIR}/lsan_suppressions.txt"
    )
endfunction()

stt_add_test(test_angle_wrap unit/test_angle_wrap.cpp)
stt_add_test(test_transforms unit/test_transforms.cpp)
stt_add_test(test_motion_models unit/test_motion_models.cpp)
stt_add_test(test_measurement_models unit/test_measurement_models.cpp)
stt_add_test(test_kalman_filter unit/test_kalman_filter.cpp)
stt_add_test(test_ekf unit/test_ekf.cpp)
stt_add_test(test_iekf unit/test_iekf.cpp)
stt_add_test(test_ckf unit/test_ckf.cpp)
stt_add_test(test_ukf unit/test_ukf.cpp)
stt_add_test(test_schmidt_kf unit/test_schmidt_kf.cpp)
stt_add_test(test_sqrt_filters unit/test_sqrt_filters.cpp)
stt_add_test(test_information_filter unit/test_information_filter.cpp)
stt_add_test(test_ekf_cv_azelr_ned integration/test_ekf_cv_azelr_ned.cpp)
stt_add_test(test_platform_covariance integration/test_platform_covariance.cpp)
stt_add_test(test_particle_filter unit/test_particle_filter.cpp)
stt_add_test(test_bernoulli_pf unit/test_bernoulli_pf.cpp)
stt_add_test(test_particle_flow unit/test_particle_flow.cpp)
stt_add_test(test_pdaf unit/test_pdaf.cpp)
stt_add_test(test_pdaf_clutter integration/test_pdaf_clutter.cpp)
stt_add_test(test_oosm unit/test_oosm.cpp)
stt_add_test(test_oosm_delayed integration/test_oosm_delayed.cpp)
stt_add_test(test_ukf_imm_azel_ecef integration/test_ukf_imm_azel_ecef.cpp)
stt_add_test(test_smoothers unit/test_smoothers.cpp)
stt_add_test(test_smoother_rts integration/test_smoother_rts.cpp)
stt_add_test(test_covariance_intersection unit/test_covariance_intersection.cpp)
stt_add_test(test_benchmark unit/test_benchmark.cpp)
stt_add_test(test_e2e_linear e2e/test_e2e_linear.cpp)
stt_add_test(test_e2e_maneuvering e2e/test_e2e_maneuvering.cpp)
stt_add_test(test_e2e_sensor_uncertainty e2e/test_e2e_sensor_uncertainty.cpp)
stt_add_test(test_e2e_all_frames e2e/test_e2e_all_frames.cpp)
stt_add_test(test_types unit/test_types.cpp)

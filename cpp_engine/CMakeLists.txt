cmake_minimum_required(VERSION 3.20)
project(endoscope_rt_engine_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/utf-8 /WX)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# A localized /showIncludes mismatch can leave existing Ninja objects with zero
# dependencies. Never link callers and callees with different by-value layouts.
if(MSVC AND CMAKE_GENERATOR MATCHES "^Ninja")
    set_property(SOURCE src/embedded_ws_server.cpp src/main_cli.cpp tests/test_cpp_core.cpp
        tests/test_av5_health.cpp tests/test_av10_http.cpp tests/test_av11_http.cpp
        APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/embedded_ws_server.hpp")
    set_property(SOURCE src/optical_flow_tracker.cpp src/c_api.cpp src/pipeline_engine.cpp
        src/tracker_replay.cpp tests/test_cpp_core.cpp tests/test_av14_flow.cpp
        tests/test_av16_motion.cpp tests/test_av16_vision.cpp
        APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/optical_flow_tracker.hpp")
endif()

set(THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party")
set(OpenCV_DIR "${THIRD_PARTY_DIR}/opencv/build" CACHE PATH "OpenCV config directory")
set(ONNXRUNTIME_ROOT "${THIRD_PARTY_DIR}/onnxruntime" CACHE PATH "ONNX Runtime root")
set(FFmpeg_ROOT "${THIRD_PARTY_DIR}/ffmpeg" CACHE PATH "FFmpeg shared SDK root")
find_path(FFmpeg_INCLUDE_DIR NAMES libavformat/avformat.h
    PATHS "${FFmpeg_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
set(FFmpeg_LIBRARIES)
foreach(component IN ITEMS avformat avcodec avutil swscale)
    find_library(FFmpeg_${component}_LIBRARY NAMES ${component}
        PATHS "${FFmpeg_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
    list(APPEND FFmpeg_LIBRARIES "${FFmpeg_${component}_LIBRARY}")
endforeach()

set(OpenCV_ARCH x64)
set(OpenCV_RUNTIME vc16)
find_package(OpenCV 4.10 CONFIG REQUIRED)
find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATHS "${ONNXRUNTIME_ROOT}/include"
    NO_DEFAULT_PATH
)
find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    PATHS "${ONNXRUNTIME_ROOT}/lib"
    NO_DEFAULT_PATH
)

if(NOT ONNXRUNTIME_INCLUDE_DIR)
    message(FATAL_ERROR "onnxruntime_cxx_api.h not found under ${ONNXRUNTIME_ROOT}/include")
endif()
if(NOT ONNXRUNTIME_LIBRARY)
    message(FATAL_ERROR "onnxruntime.lib not found under ${ONNXRUNTIME_ROOT}/lib")
endif()

set(OPENCV_RUNTIME_DIR "${THIRD_PARTY_DIR}/opencv/build/x64/vc16/bin")
set(ONNXRUNTIME_RUNTIME_DIR "${ONNXRUNTIME_ROOT}/lib")
set(RUNTIME_DLLS
    "${OPENCV_RUNTIME_DIR}/opencv_world4100.dll"
    "${OPENCV_RUNTIME_DIR}/opencv_videoio_ffmpeg4100_64.dll"
    "${OPENCV_RUNTIME_DIR}/opencv_videoio_msmf4100_64.dll"
    "${ONNXRUNTIME_RUNTIME_DIR}/onnxruntime.dll"
    "${ONNXRUNTIME_RUNTIME_DIR}/onnxruntime_providers_shared.dll"
)
if(WIN32)
    file(GLOB FFmpeg_RUNTIME_DLLS CONFIGURE_DEPENDS "${FFmpeg_ROOT}/bin/*.dll")
    if(NOT FFmpeg_RUNTIME_DLLS)
        message(FATAL_ERROR "FFmpeg shared runtime DLLs not found under ${FFmpeg_ROOT}/bin")
    endif()
    list(APPEND RUNTIME_DLLS ${FFmpeg_RUNTIME_DLLS})
endif()

# DML is normally built into ORT; OpenVINO also ships plugin dependencies.
file(GLOB OPTIONAL_EP_RUNTIME CONFIGURE_DEPENDS
    "${ONNXRUNTIME_RUNTIME_DIR}/openvino*.dll" "${ONNXRUNTIME_RUNTIME_DIR}/tbb*.dll")
set(OPTIONAL_EP_DLLS
    ${OPTIONAL_EP_RUNTIME}
    "${ONNXRUNTIME_RUNTIME_DIR}/DirectML.dll"
    "${ONNXRUNTIME_RUNTIME_DIR}/onnxruntime_providers_openvino.dll"
    "${ONNXRUNTIME_RUNTIME_DIR}/onnxruntime_providers_dml.dll"
)
foreach(ep_dll IN LISTS OPTIONAL_EP_DLLS)
    if(EXISTS "${ep_dll}")
        list(APPEND RUNTIME_DLLS "${ep_dll}")
    endif()
endforeach()

foreach(dll IN LISTS RUNTIME_DLLS)
    if(NOT EXISTS "${dll}")
        message(FATAL_ERROR "Required runtime DLL not found: ${dll}")
    endif()
endforeach()

add_library(rt_media STATIC src/multi_lesion_tracker.cpp src/lumen_odometry.cpp src/clinical_bundle.cpp src/flight_recorder.cpp
    src/boundary_uncertainty.cpp src/specular_restorer.cpp src/specular_avx2.cpp src/lumen_mosaic.cpp src/instrument_guard.cpp src/workflow_phase.cpp src/lumen_optics.cpp src/vesselness_analyzer.cpp src/vesselness_avx2.cpp src/frame_arena.cpp src/clinical_watchdog.cpp src/flight_blackbox.cpp
    src/ffmpeg_media_io.cpp src/h264_sei_codec.cpp src/rtp_h264_packetizer.cpp
    src/av_sync_controller.cpp src/audio_engine.cpp src/osd_compositor.cpp src/spatial_hud.cpp src/dicom_writer.cpp
    src/clinical_interop.cpp src/audit_ledger.cpp
    src/rtp_udp_streamer.cpp src/media_output_worker.cpp src/osd_avx2.cpp
    src/rtsp_server.cpp src/shm_video_sink.cpp src/runtime_diag.cpp src/simd_color.cpp src/simd_color_avx2.cpp
    src/aux_video_source.cpp src/rtp_aac_packetizer.cpp src/event_clip_recorder.cpp
    src/cmaf_hls_muxer.cpp src/mucosal_enhancer.cpp src/srtp_cipher.cpp src/clip_sei_reader.cpp)
set_target_properties(rt_media PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(rt_media PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" ${OpenCV_INCLUDE_DIRS})
target_include_directories(rt_media SYSTEM PRIVATE "${FFmpeg_INCLUDE_DIR}")
target_link_libraries(rt_media PUBLIC ${OpenCV_LIBS} PRIVATE ${FFmpeg_LIBRARIES})

add_executable(media_io_probe src/media_io_probe.cpp src/phi_masker.cpp)
target_link_libraries(media_io_probe PRIVATE rt_media)

add_executable(av2_probe src/av2_probe.cpp src/jpeg_encoder.cpp)
target_include_directories(av2_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(av2_probe SYSTEM PRIVATE "${FFmpeg_INCLUDE_DIR}")
target_link_libraries(av2_probe PRIVATE rt_core rt_media ${FFmpeg_LIBRARIES})
if(WIN32)
    target_link_libraries(av2_probe PRIVATE windowscodecs ole32)
endif()

add_executable(av5_probe src/av5_probe.cpp)
target_link_libraries(av5_probe PRIVATE rt_media)

add_executable(av6_probe src/av6_probe.cpp)
target_link_libraries(av6_probe PRIVATE rt_media)

add_executable(av11_probe src/av11_probe.cpp)
target_link_libraries(av11_probe PRIVATE rt_media)

add_executable(av12_probe src/av12_probe.cpp src/preprocessor.cpp src/d3d11_preprocessor.cpp)
target_link_libraries(av12_probe PRIVATE rt_media)

add_executable(av16_probe src/av16_probe.cpp)
target_link_libraries(av16_probe PRIVATE rt_media)

add_executable(av31_probe src/av31_probe.cpp)
target_link_libraries(av31_probe PRIVATE rt_media)

add_executable(av18_probe src/av18_probe.cpp)
target_link_libraries(av18_probe PRIVATE rt_media)

add_executable(av14_probe src/av14_probe.cpp)
target_link_libraries(av14_probe PRIVATE rt_media)

add_executable(av13_probe src/av13_probe.cpp src/preprocessor.cpp src/d3d11_preprocessor.cpp)
target_link_libraries(av13_probe PRIVATE rt_media)

add_executable(av9_probe src/av9_probe.cpp)
target_link_libraries(av9_probe PRIVATE rt_media)

add_executable(av7_probe src/av7_probe.cpp)
target_include_directories(av7_probe SYSTEM PRIVATE "${FFmpeg_INCLUDE_DIR}")
target_link_libraries(av7_probe PRIVATE rt_media ${FFmpeg_LIBRARIES})

add_executable(av3_probe src/av3_probe.cpp)
target_include_directories(av3_probe SYSTEM PRIVATE "${FFmpeg_INCLUDE_DIR}")
target_link_libraries(av3_probe PRIVATE rt_media ${FFmpeg_LIBRARIES})

add_executable(smoke_infer src/smoke_infer.cpp)
target_include_directories(smoke_infer PRIVATE ${OpenCV_INCLUDE_DIRS} "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(smoke_infer PRIVATE ${OpenCV_LIBS} "${ONNXRUNTIME_LIBRARY}")

add_executable(rt_engine_cli
    src/main_cli.cpp
    src/embedded_ws_server.cpp
    src/c_api.cpp
    src/execution_profiler.cpp
    src/jpeg_encoder.cpp
    src/optical_modality.cpp
    src/execution_provider.cpp
    src/async_roi_refiner.cpp
    src/scale_calibrator.cpp
    src/pipeline_engine.cpp
    src/preprocessor.cpp
    src/detection_decoder.cpp
    src/optical_flow_tracker.cpp
)
target_include_directories(rt_engine_cli PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    ${OpenCV_INCLUDE_DIRS}
    "${ONNXRUNTIME_INCLUDE_DIR}"
)
target_compile_definitions(rt_engine_cli PRIVATE RT_CORE_BUILD)
target_link_libraries(rt_engine_cli PRIVATE ${OpenCV_LIBS} "${ONNXRUNTIME_LIBRARY}" ${FFmpeg_LIBRARIES})
target_include_directories(rt_engine_cli SYSTEM PRIVATE "${FFmpeg_INCLUDE_DIR}")

add_executable(av23_audit_probe tests/av23_audit_probe.cpp src/audit_ledger.cpp)
target_include_directories(av23_audit_probe PRIVATE include)
target_compile_features(av23_audit_probe PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(av23_audit_probe PRIVATE /W4 /permissive-)
endif()

add_executable(av34_probe src/av34_probe.cpp)
target_include_directories(av34_probe PRIVATE include)
target_link_libraries(av34_probe PRIVATE rt_media)

add_executable(test_cpp_core
    tests/test_cpp_core.cpp
    tests/test_av3_audio.cpp
    tests/test_av4_core.cpp
    tests/test_av4_imaging.cpp
    tests/test_av4_network.cpp
    tests/test_av5_osd.cpp
    tests/test_av5_rtp.cpp
    tests/test_av5_audio.cpp
    tests/test_av5_health.cpp
    tests/test_av6_osd.cpp
    tests/test_av6_rtcp.cpp
    tests/test_av6_media_worker.cpp
    tests/test_av7_rtsp.cpp
    tests/test_av7_imaging.cpp
    tests/test_av7_diag.cpp
    tests/test_av8_rtsp.cpp
    tests/test_av8_aac.cpp
    tests/test_av8_clip.cpp
    tests/test_av8_control.cpp
    tests/test_av9_codec.cpp
    tests/test_av9_rtsp.cpp
    tests/test_av9_shm.cpp
    tests/test_av10_hls.cpp
    tests/test_av10_enhancer.cpp
    tests/test_av10_http.cpp
    tests/test_av11_srtp.cpp
    tests/test_av11_hls.cpp
    tests/test_av11_http.cpp
    tests/test_av11_p18.cpp
    tests/test_av12_srtcp.cpp
    tests/test_av12_gpu.cpp
    tests/test_av12_eqi.cpp
    tests/test_av13_gpu.cpp
    tests/test_av13_cases.cpp
    tests/test_av13_p20.cpp
    tests/test_av14_yuv.cpp
    tests/test_av14_flow.cpp
    tests/test_av14_schedule.cpp
    tests/test_av16_motion.cpp
    tests/test_av16_vision.cpp
    tests/test_av16_network.cpp
    tests/test_av18_osd.cpp
    tests/test_av19_hud.cpp
    tests/test_av22.cpp
    tests/test_av23.cpp
    tests/test_av24.cpp
    tests/test_av25.cpp
    tests/test_av26.cpp
    tests/test_av27.cpp
    tests/test_av28.cpp
    tests/test_av29.cpp
    tests/test_av30.cpp
    tests/test_av31.cpp
    tests/test_av32.cpp
    tests/test_av33.cpp
    tests/test_av34.cpp
    src/clinical_interop.cpp src/audit_ledger.cpp
    src/detection_decoder.cpp
    src/embedded_ws_server.cpp
    src/execution_profiler.cpp
    src/jpeg_encoder.cpp
    src/optical_modality.cpp
    src/execution_provider.cpp
    src/async_roi_refiner.cpp
    src/scale_calibrator.cpp
    src/preprocessor.cpp
    src/optical_flow_tracker.cpp
)
target_include_directories(test_cpp_core PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    ${OpenCV_INCLUDE_DIRS}
    "${ONNXRUNTIME_INCLUDE_DIR}"
)
target_include_directories(test_cpp_core SYSTEM PRIVATE "${FFmpeg_INCLUDE_DIR}")
target_link_libraries(test_cpp_core PRIVATE ${FFmpeg_LIBRARIES})

add_library(rt_core SHARED
    src/c_api.cpp
    src/execution_profiler.cpp
    src/jpeg_encoder.cpp
    src/optical_modality.cpp
    src/execution_provider.cpp
    src/async_roi_refiner.cpp
    src/scale_calibrator.cpp
    src/preprocessor.cpp
    src/detection_decoder.cpp
    src/optical_flow_tracker.cpp
)
target_compile_definitions(rt_core PRIVATE RT_CORE_BUILD)
target_include_directories(rt_core PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    ${OpenCV_INCLUDE_DIRS}
    "${ONNXRUNTIME_INCLUDE_DIR}"
)
target_link_libraries(rt_core PRIVATE ${OpenCV_LIBS} "${ONNXRUNTIME_LIBRARY}")
target_link_libraries(test_cpp_core PRIVATE rt_core ${OpenCV_LIBS} "${ONNXRUNTIME_LIBRARY}")
foreach(target IN ITEMS rt_engine_cli test_cpp_core rt_core)
    target_link_libraries(${target} PRIVATE rt_media)
endforeach()
foreach(target IN ITEMS rt_engine_cli test_cpp_core rt_core)
    target_sources(${target} PRIVATE src/phi_masker.cpp src/hard_example_miner.cpp src/d3d11_preprocessor.cpp)
endforeach()
target_sources(rt_media PRIVATE src/openigtl_server.cpp src/quality_scorer.cpp src/polyp_memory_tracker.cpp src/case_session_store.cpp
    src/artifact_detector.cpp src/rtp_fec.cpp)
foreach(target IN ITEMS rt_engine_cli rt_core)
    target_sources(${target} PRIVATE src/cases_api.cpp src/dml_binding.cpp)
endforeach()
target_sources(test_cpp_core PRIVATE src/dml_binding.cpp)
if(WIN32)
    foreach(target IN ITEMS rt_engine_cli test_cpp_core rt_core av12_probe av13_probe)
        target_link_libraries(${target} PRIVATE d3d11 dxgi d3dcompiler)
    endforeach()
    target_link_libraries(rt_media PRIVATE ole32 winmm uuid ws2_32 dbghelp bcrypt)
    target_link_libraries(av16_probe PRIVATE ws2_32)
    foreach(target IN ITEMS rt_engine_cli test_cpp_core rt_core)
        target_link_libraries(${target} PRIVATE windowscodecs ole32 psapi d3d12)
    endforeach()
    target_link_libraries(rt_engine_cli PRIVATE ws2_32)
    target_link_libraries(test_cpp_core PRIVATE ws2_32)
endif()
set_target_properties(rt_core PROPERTIES
    PREFIX ""
    OUTPUT_NAME "rt_core"
)

add_executable(segmentation_replay src/segmentation_replay.cpp src/async_roi_refiner.cpp
    src/execution_profiler.cpp src/optical_modality.cpp)
target_include_directories(segmentation_replay PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
    ${OpenCV_INCLUDE_DIRS} "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(segmentation_replay PRIVATE ${OpenCV_LIBS} "${ONNXRUNTIME_LIBRARY}")

add_executable(tracker_replay src/tracker_replay.cpp src/execution_profiler.cpp src/optical_modality.cpp src/preprocessor.cpp src/optical_flow_tracker.cpp)
target_include_directories(tracker_replay PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" ${OpenCV_INCLUDE_DIRS} "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(tracker_replay PRIVATE rt_media ${OpenCV_LIBS} "${ONNXRUNTIME_LIBRARY}")
foreach(target IN ITEMS rt_engine_cli test_cpp_core rt_core tracker_replay)
    target_sources(${target} PRIVATE src/relative_depth.cpp src/tracker.cpp)
endforeach()

if(MSVC)
    target_compile_options(rt_media PRIVATE /W4 /permissive-)
    set_source_files_properties(src/osd_avx2.cpp src/simd_color_avx2.cpp src/artifact_detector.cpp src/vesselness_avx2.cpp src/specular_avx2.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
    target_compile_options(av16_probe PRIVATE /W4 /permissive-)
    target_compile_options(av18_probe PRIVATE /W4 /permissive-)
    target_compile_options(av34_probe PRIVATE /W4 /permissive-)
    target_compile_options(av31_probe PRIVATE /W4 /permissive-)
    target_compile_options(media_io_probe PRIVATE /W4 /permissive- /arch:AVX2)
    target_compile_options(av2_probe PRIVATE /W4 /permissive- /arch:AVX2)
    target_compile_options(av3_probe PRIVATE /W4 /permissive- /arch:AVX2)
    target_compile_options(av5_probe PRIVATE /W4 /permissive- /arch:AVX2)
    target_compile_options(av6_probe PRIVATE /W4 /permissive-)
    target_compile_options(av7_probe PRIVATE /W4 /permissive-)
    target_compile_options(av9_probe PRIVATE /W4 /permissive-)
    target_compile_options(av11_probe PRIVATE /W4 /permissive-)
    target_compile_options(av12_probe PRIVATE /W4 /permissive- /arch:AVX2)
    target_compile_options(av13_probe PRIVATE /W4 /permissive- /arch:AVX2)
    target_compile_options(av14_probe PRIVATE /W4 /permissive-)
    target_compile_options(segmentation_replay PRIVATE /W4 /permissive- /arch:AVX2)
    target_compile_options(tracker_replay PRIVATE /W4 /permissive- /arch:AVX2)
    target_compile_options(smoke_infer PRIVATE /W4 /permissive- /arch:AVX2)
    target_compile_options(rt_engine_cli PRIVATE /W4 /permissive- /arch:AVX2)
    target_compile_options(test_cpp_core PRIVATE /W4 /permissive- /arch:AVX2)
    target_compile_options(rt_core PRIVATE /W4 /permissive- /arch:AVX2)
endif()

if(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i.86")
    set_source_files_properties(src/osd_avx2.cpp src/simd_color_avx2.cpp src/artifact_detector.cpp src/vesselness_avx2.cpp src/specular_avx2.cpp PROPERTIES COMPILE_OPTIONS -mavx2)
endif()

foreach(target IN ITEMS smoke_infer rt_engine_cli tracker_replay segmentation_replay test_cpp_core rt_core media_io_probe av2_probe av3_probe av5_probe av6_probe av7_probe av9_probe av11_probe av12_probe av13_probe av14_probe av16_probe av18_probe av31_probe)
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${RUNTIME_DLLS} "$<TARGET_FILE_DIR:${target}>"
        COMMENT "Copying runtime DLLs next to ${target}"
    )
endforeach()

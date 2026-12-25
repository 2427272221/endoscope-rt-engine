cmake_minimum_required(VERSION 3.20)
project(endoscope_rt_engine_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party")
set(OpenCV_DIR "${THIRD_PARTY_DIR}/opencv/build" CACHE PATH "OpenCV config directory")
set(ONNXRUNTIME_ROOT "${THIRD_PARTY_DIR}/onnxruntime" CACHE PATH "ONNX Runtime root")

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

foreach(dll IN LISTS RUNTIME_DLLS)
    if(NOT EXISTS "${dll}")
        message(FATAL_ERROR "Required runtime DLL not found: ${dll}")
    endif()
endforeach()

add_executable(smoke_infer src/smoke_infer.cpp)
target_include_directories(smoke_infer PRIVATE ${OpenCV_INCLUDE_DIRS} "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(smoke_infer PRIVATE ${OpenCV_LIBS} "${ONNXRUNTIME_LIBRARY}")

if(MSVC)
    target_compile_options(smoke_infer PRIVATE /W4 /permissive- /arch:AVX2)
endif()

add_custom_command(TARGET smoke_infer POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${RUNTIME_DLLS} "$<TARGET_FILE_DIR:smoke_infer>"
    COMMENT "Copying runtime DLLs next to smoke_infer.exe"
)

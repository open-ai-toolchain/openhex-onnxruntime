# Locate ONNX Runtime headers and libraries (host or Android arm64 build).
# Expected env/cache: ORT_ROOT (a dir containing include/ and lib/libonnxruntime.so)
set(_ort "${ORT_ROOT}")
if(NOT _ort)
  set(_ort "$ENV{ORT_ROOT}")
endif()

find_path(ONNXRUNTIME_INCLUDE_DIR
  NAMES onnxruntime_cxx_api.h onnxruntime_c_api.h
  PATHS "${_ort}/include" "${_ort}/include/onnxruntime/core/session" "${_ort}"
  NO_DEFAULT_PATH CMAKE_FIND_ROOT_PATH_BOTH
)
find_library(ONNXRUNTIME_LIBRARY
  NAMES onnxruntime
  PATHS "${_ort}/lib" "${_ort}/lib64"
  NO_DEFAULT_PATH CMAKE_FIND_ROOT_PATH_BOTH
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(ONNXRuntime
  REQUIRED_VARS ONNXRUNTIME_INCLUDE_DIR ONNXRUNTIME_LIBRARY
)
if(ONNXRuntime_FOUND AND NOT TARGET ONNXRuntime::ONNXRuntime)
  add_library(ONNXRuntime::ONNXRuntime UNKNOWN IMPORTED)
  set_target_properties(ONNXRuntime::ONNXRuntime PROPERTIES
    IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}"
  )
endif()

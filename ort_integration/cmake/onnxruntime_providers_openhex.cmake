# OpenHex ONNX Runtime EP integration (direct Hexagon NPU, no QNN dependency).
# Integrated by scripts/build/integrate_ort.sh into an ORT v1.20.1 source tree.

  add_compile_definitions(USE_OPENHEX=1 OPENHEX_WITH_ORT_INTERNAL=1)

  file(GLOB_RECURSE
    onnxruntime_providers_openhex_cc_srcs CONFIGURE_DEPENDS
    "${ONNXRUNTIME_ROOT}/core/providers/openhex/*.h"
    "${ONNXRUNTIME_ROOT}/core/providers/openhex/*.cc"
  )

  # Use the user-supplied Hexagon SDK for direct fastrpc/rpcmem access on Android.
  set(OPENHEX_HEXAGON_SDK_ROOT "${HEXAGON_SDK_ROOT}")
  if(NOT OPENHEX_HEXAGON_SDK_ROOT)
    set(OPENHEX_HEXAGON_SDK_ROOT "$ENV{HEXAGON_SDK_ROOT}")
  endif()
  if(ANDROID AND OPENHEX_HEXAGON_SDK_ROOT)
    list(APPEND onnxruntime_providers_openhex_cc_srcs
      "${ONNXRUNTIME_ROOT}/core/providers/openhex/openhex_ep/htp/openhex_htp_stub.c")
  endif()

  onnxruntime_add_static_library(onnxruntime_providers_openhex ${onnxruntime_providers_openhex_cc_srcs})
  onnxruntime_add_include_to_target(onnxruntime_providers_openhex
    onnxruntime_common onnxruntime_framework onnx onnx_proto protobuf::libprotobuf-lite
    Boost::mp11 flatbuffers::flatbuffers)
  add_dependencies(onnxruntime_providers_openhex onnx ${onnxruntime_EXTERNAL_DEPENDENCIES})
  target_include_directories(onnxruntime_providers_openhex PRIVATE
    ${ONNXRUNTIME_ROOT}
    ${ONNXRUNTIME_ROOT}/core/providers/openhex)
  if(ANDROID AND OPENHEX_HEXAGON_SDK_ROOT)
    target_compile_definitions(onnxruntime_providers_openhex PRIVATE OPENHEX_ENABLE_HTP=1)
    target_include_directories(onnxruntime_providers_openhex PRIVATE
      "${OPENHEX_HEXAGON_SDK_ROOT}/incs"
      "${OPENHEX_HEXAGON_SDK_ROOT}/incs/stddef"
      "${OPENHEX_HEXAGON_SDK_ROOT}/ipc/fastrpc/incs")
    if(EXISTS "${OPENHEX_HEXAGON_SDK_ROOT}/ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so")
      target_link_libraries(onnxruntime_providers_openhex PRIVATE
        "${OPENHEX_HEXAGON_SDK_ROOT}/ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so"
        log dl)
    endif()
  endif()
  set_target_properties(onnxruntime_providers_openhex PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    FOLDER "ONNXRuntime"
    LINKER_LANGUAGE CXX)

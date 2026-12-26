# Locate a user-provided Qualcomm Hexagon SDK (never vendored in this repo).
# Recommended source: snapdragon-toolchain/hexagon-sdk v6.7.0.0 (no Qualcomm login).
# Expected env/cache: HEXAGON_SDK_ROOT, optional HEXAGON_TOOLS_ROOT.
set(_hsd "${HEXAGON_SDK_ROOT}")
if(NOT _hsd)
  set(_hsd "$ENV{HEXAGON_SDK_ROOT}")
endif()
set(_htools "${HEXAGON_TOOLS_ROOT}")
if(NOT _htools)
  set(_htools "$ENV{HEXAGON_TOOLS_ROOT}")
endif()
if(NOT _htools AND _hsd)
  set(_htools "${_hsd}/tools/HEXAGON_Tools/21.0.04")
endif()

# Hexagon SDK 6.7.0.0 layout (verified against snapdragon-toolchain/hexagon-sdk):
#   incs/                         -> HAP_farf.h, HAP_perf.h, rpcmem.h, dspqueue.h, ...
#   ipc/fastrpc/incs/             -> mmdefs.h, ...
#   ipc/fastrpc/remote/ship/android_aarch64/ -> libcdsprpc.so, libadsprpc.so
find_path(HEXAGON_SDK_INCLUDE_DIR
  NAMES HAP_farf.h rpcmem.h
  PATHS
    "${_hsd}/incs"
    "${_hsd}/rtos/q6/core/inc"
  NO_DEFAULT_PATH CMAKE_FIND_ROOT_PATH_BOTH
)
find_path(HEXAGON_FASTRPC_INCLUDE_DIR
  NAMES mmdefs.h
  PATHS "${_hsd}/ipc/fastrpc/incs" "${_hsd}/incs"
  NO_DEFAULT_PATH CMAKE_FIND_ROOT_PATH_BOTH
)
find_library(HEXAGON_SDK_FASTRPC_LIB
  NAMES cdsprpc adsprpc
  PATHS
    "${_hsd}/ipc/fastrpc/remote/ship/android_aarch64"
    "${_hsd}/ipc/fastrpc/remote/ship/android"
    "${_hsd}/ipc/fastrpc/remote"
    "${_hsd}/ipc/fastrpc/lib"
  NO_DEFAULT_PATH CMAKE_FIND_ROOT_PATH_BOTH
)
if(HEXAGON_TOOLS_ROOT AND NOT HEXAGON_TOOLS_CMAKE)
  set(HEXAGON_TOOLS_CMAKE "${HEXAGON_TOOLS_ROOT}/Tools/cmake")
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(HexagonSDK
  REQUIRED_VARS HEXAGON_SDK_INCLUDE_DIR
)
if(HexagonSDK_FOUND AND NOT TARGET OpenHex::HexagonSDK)
  add_library(OpenHex::HexagonSDK INTERFACE IMPORTED)
  set_target_properties(OpenHex::HexagonSDK PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${HEXAGON_SDK_INCLUDE_DIR};${HEXAGON_FASTRPC_INCLUDE_DIR}"
  )
  if(HEXAGON_SDK_FASTRPC_LIB)
    set_property(TARGET OpenHex::HexagonSDK APPEND PROPERTY
      INTERFACE_LINK_LIBRARIES "${HEXAGON_SDK_FASTRPC_LIB}")
  endif()
endif()

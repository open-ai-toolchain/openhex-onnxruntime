# Locate a user-provided Qualcomm Hexagon SDK (never vendored in this repo).
# Expected env/cache: HEXAGON_SDK_ROOT
set(_hsd "${HEXAGON_SDK_ROOT}")
if(NOT _hsd)
  set(_hsd "$ENV{HEXAGON_SDK_ROOT}")
endif()

find_path(HEXAGON_SDK_INCLUDE_DIR
  NAMES HAP_internal.h rpcmem.h
  PATHS "${_hsd}/rtos/q6/core/inc" "${_hsd}/incs" "${_hsd}/utils"
  NO_DEFAULT_PATH
)
find_library(HEXAGON_SDK_FASTRPC_LIB
  NAMES fastrpc
  PATHS "${_hsd}/libs/fastrpc/remote" "${_hsd}/libs/fastrpc"
  NO_DEFAULT_PATH
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(HexagonSDK
  REQUIRED_VARS HEXAGON_SDK_INCLUDE_DIR HEXAGON_SDK_FASTRPC_LIB
)
if(HexagonSDK_FOUND AND NOT TARGET OpenHex::HexagonSDK)
  add_library(OpenHex::HexagonSDK UNKNOWN IMPORTED)
  set_target_properties(OpenHex::HexagonSDK PROPERTIES
    IMPORTED_LOCATION "${HEXAGON_SDK_FASTRPC_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${HEXAGON_SDK_INCLUDE_DIR}"
  )
endif()

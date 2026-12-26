cmake_minimum_required(VERSION 3.20)
project(OpenHex VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(OPENHEX_BUILD_RUNNER "Build openhex_run/openhex_bench" ON)
option(OPENHEX_BUILD_TESTS "Build host unit tests" OFF)
option(OPENHEX_ENABLE_PROFILING "Enable per-op/H2D/D2H profiling" ON)
option(OPENHEX_ENABLE_LOGGING "Enable runtime logging" ON)
# Reserved for future concurrent scheduler; default OFF in v0.1 (no arbiter runtime).
option(OPENHEX_ENABLE_ARBITER_HOOKS "Expose future priority/preempt hook points" OFF)
option(OPENHEX_WITH_ORT_INTERNAL "Compile real ORT IExecutionProvider against ORT internal headers" OFF)

set(HEXAGON_SDK_ROOT "" CACHE PATH "Path to local Qualcomm Hexagon SDK")
set(ORT_ROOT "" CACHE PATH "Path to ONNX Runtime install/build (headers + libs)")
set(ANDROID_API_LEVEL 31 CACHE STRING "Android API level")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

find_package(Threads REQUIRED)
find_package(ONNXRuntime QUIET)
if(NOT ONNXRuntime_FOUND)
  message(STATUS "ONNXRuntime package not found; building OpenHex EP standalone (ORT headers optional). Set ORT_ROOT for full build.")
endif()

if(ANDROID)
  find_package(HexagonSDK REQUIRED)
endif()

add_library(openhex_ep STATIC
  src/openhex_ep/openhex_execution_provider.cc
  src/openhex_ep/openhex_ep_factory.cc
  src/openhex_ep/graph/capability.cc
  src/openhex_ep/graph/partitioner.cc
  src/openhex_ep/graph/plan_builder.cc
  src/openhex_ep/runtime/hexagon_device.cc
  src/openhex_ep/runtime/hexagon_buffer.cc
  src/openhex_ep/runtime/hexagon_queue.cc
  src/openhex_ep/runtime/profiler.cc
  src/openhex_ep/kernels/kernel_registry.cc
  src/openhex_ep/kernels/elementwise.cc
  src/openhex_ep/kernels/conv.cc
  src/openhex_ep/kernels/matmul.cc
  src/openhex_ep/kernels/pool.cc
  src/openhex_ep/kernels/softmax.cc
  src/openhex_ep/kernels/reshape_transpose_concat.cc
  src/openhex_ep/kernels/resize.cc
  src/openhex_ep/utils/logging.cc
  src/openhex_ep/utils/tensor_layout.cc
)
target_include_directories(openhex_ep PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_CURRENT_SOURCE_DIR}/htp"
)
if(ONNXRUNTIME_INCLUDE_DIR)
  target_include_directories(openhex_ep PUBLIC "${ONNXRUNTIME_INCLUDE_DIR}")
endif()
target_link_libraries(openhex_ep PUBLIC Threads::Threads)
if(TARGET ONNXRuntime::ONNXRuntime)
  target_link_libraries(openhex_ep PUBLIC ONNXRuntime::ONNXRuntime)
endif()
if(ANDROID)
  target_link_libraries(openhex_ep PUBLIC OpenHex::HexagonSDK)
endif()
target_compile_definitions(openhex_ep PUBLIC
  $<$<BOOL:${OPENHEX_ENABLE_PROFILING}>:OPENHEX_ENABLE_PROFILING>
  $<$<BOOL:${OPENHEX_ENABLE_LOGGING}>:OPENHEX_ENABLE_LOGGING>
  $<$<BOOL:${OPENHEX_ENABLE_ARBITER_HOOKS}>:OPENHEX_ENABLE_ARBITER_HOOKS>
  $<$<BOOL:${OPENHEX_WITH_ORT_INTERNAL}>:OPENHEX_WITH_ORT_INTERNAL>
)
if(OPENHEX_WITH_ORT_INTERNAL)
  if(ORT_ROOT)
    target_include_directories(openhex_ep PUBLIC "${ORT_ROOT}/include/onnxruntime" "${ORT_ROOT}/include")
  endif()
  if(NOT ONNXRuntime_FOUND)
    message(FATAL_ERROR "OPENHEX_WITH_ORT_INTERNAL=ON requires ONNXRuntime/ORT headers (set ORT_ROOT).")
  endif()
endif()

if(OPENHEX_BUILD_RUNNER)
  if(TARGET ONNXRuntime::ONNXRuntime)
    add_executable(openhex_run src/runner/openhex_run.cc src/runner/common.cc)
    target_link_libraries(openhex_run PRIVATE openhex_ep ONNXRuntime::ONNXRuntime)
    add_executable(openhex_bench src/runner/openhex_bench.cc src/runner/common.cc)
    target_link_libraries(openhex_bench PRIVATE openhex_ep ONNXRuntime::ONNXRuntime)
  else()
    message(STATUS "ORT not found; skipping openhex_run/openhex_bench (set ORT_ROOT to build runners)")
  endif()
endif()

if(OPENHEX_BUILD_TESTS)
  enable_testing()
  add_executable(test_ep_load tests/cpp/test_ep_load.cc)
  target_link_libraries(test_ep_load PRIVATE openhex_ep)
  add_test(NAME ep_load COMMAND test_ep_load)
endif()

install(TARGETS openhex_ep ARCHIVE DESTINATION lib LIBRARY DESTINATION lib)
if(OPENHEX_BUILD_RUNNER AND TARGET openhex_run)
  install(TARGETS openhex_run openhex_bench RUNTIME DESTINATION bin)
endif()

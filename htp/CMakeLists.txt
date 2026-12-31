cmake_minimum_required(VERSION 3.22.2)
project(openhex-htp C)

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)

include_directories(
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${HEXAGON_SDK_ROOT}/ipc/fastrpc/incs
    ${HEXAGON_SDK_ROOT}/rtos/qurt/computev73/include
    ${HEXAGON_SDK_ROOT}/rtos/qurt/computev73/include/qurt
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/llama
    ${CMAKE_CURRENT_BINARY_DIR})

set(HTP_LIB openhex-htp-${DSP_VERSION})

add_library(${HTP_LIB} SHARED
    main.c
    hmx_f16_core.c
    hmx_qdq_core.c
    llama/work-queue.c
    openhex_htp_skel.c)

build_idl(openhex_htp.idl ${HTP_LIB})

if (NOT Python3_EXECUTABLE)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
endif()

add_custom_command(TARGET ${HTP_LIB} POST_BUILD
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/htp-swiv.py -i $<TARGET_FILE:${HTP_LIB}> -o $<TARGET_FILE:${HTP_LIB}>
    VERBATIM)

install(TARGETS ${HTP_LIB})

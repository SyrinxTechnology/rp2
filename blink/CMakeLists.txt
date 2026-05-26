cmake_minimum_required(VERSION 3.13)

# picotool: $PICOTOOL_DIR 환경변수 우선, 없으면 ~/opt 기본 경로 사용
if(DEFINED ENV{PICOTOOL_DIR})
    set(picotool_DIR $ENV{PICOTOOL_DIR})
else()
    set(picotool_DIR "$ENV{HOME}/opt/picotool/lib/cmake/picotool")
endif()

include($ENV{PICO_SDK_PATH}/external/pico_sdk_import.cmake)

project(blink C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

pico_sdk_init()

add_executable(blink
    main.cpp
)

pico_generate_pio_header(blink ${CMAKE_CURRENT_LIST_DIR}/ws2812.pio)

target_link_libraries(blink
    pico_stdlib
    hardware_pio
)

pico_add_extra_outputs(blink)

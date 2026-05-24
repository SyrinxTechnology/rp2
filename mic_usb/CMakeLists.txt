cmake_minimum_required(VERSION 3.13)

if(DEFINED ENV{PICOTOOL_DIR})
    set(picotool_DIR $ENV{PICOTOOL_DIR})
else()
    set(picotool_DIR "$ENV{HOME}/opt/picotool/lib/cmake/picotool")
endif()

include($ENV{PICO_SDK_PATH}/external/pico_sdk_import.cmake)

project(mic_usb C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

pico_sdk_init()

add_executable(mic_usb
    main.c
    usb_descriptors.c
    iso_vendor.c
)

pico_generate_pio_header(mic_usb ${CMAKE_CURRENT_LIST_DIR}/i2s_rx.pio)

target_include_directories(mic_usb PRIVATE ${CMAKE_CURRENT_LIST_DIR})

target_link_libraries(mic_usb
    pico_stdlib
    tinyusb_device
    tinyusb_board
    hardware_pio
    hardware_dma
    hardware_clocks
)

pico_enable_stdio_usb(mic_usb 0)
pico_enable_stdio_uart(mic_usb 0)

pico_add_extra_outputs(mic_usb)

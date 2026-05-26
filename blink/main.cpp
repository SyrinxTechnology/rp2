#include <stdio.h>
#include "pico/stdlib.h"
#include "hardware/pio.h"
#include "ws2812.pio.h"

#define WS2812_PIN   16
#define WS2812_FREQ  800000  // 800kHz

// Pack GRB color into 24-bit value (MSB first, left-justified for PIO)
static inline uint32_t grb(uint8_t r, uint8_t g, uint8_t b) {
    return ((uint32_t)g << 24) | ((uint32_t)r << 16) | ((uint32_t)b << 8);
}

static inline void put_pixel(PIO pio, uint sm, uint32_t pixel_grb) {
    pio_sm_put_blocking(pio, sm, pixel_grb);
}

int main() {
    stdio_init_all();

    PIO pio = pio0;
    uint sm = 0;
    uint offset = pio_add_program(pio, &ws2812_program);
    ws2812_program_init(pio, sm, offset, WS2812_PIN, WS2812_FREQ);

    while (true) {
        put_pixel(pio, sm, grb(128, 0, 0));  // 빨간색 켜기
        sleep_ms(500);
        put_pixel(pio, sm, grb(0, 0, 0));    // 끄기
        sleep_ms(500);
    }
}

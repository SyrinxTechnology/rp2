#include "bsp/board_api.h"
#include "tusb.h"
#include "hardware/pio.h"
#include "hardware/dma.h"
#include "hardware/clocks.h"
#include "i2s_rx.pio.h"

#define SAMPLE_RATE   48000
#define PIN_SCK       2       // GP2=SCK, GP3=WS (side-set)
#define PIN_SD        4       // GP4=SD (both mics share, L/R pin selects channel)

// Stereo DMA buffer: 256 Left + 256 Right words (interleaved by PIO: L0,R0,L1,R1,...)
#define BUF_SAMPLES   256
static uint32_t i2s_buf[BUF_SAMPLES * 2];
static int16_t  pcm_buf[BUF_SAMPLES * 2];   // interleaved int16: [L0,R0,L1,R1,...]
static int dma_chan;

static void dma_start(void) {
    dma_channel_config c = dma_channel_get_default_config(dma_chan);
    channel_config_set_transfer_data_size(&c, DMA_SIZE_32);
    channel_config_set_read_increment(&c, false);
    channel_config_set_write_increment(&c, true);
    channel_config_set_dreq(&c, pio_get_dreq(pio0, 0, false));
    dma_channel_configure(dma_chan, &c,
        i2s_buf,
        &pio0->rxf[0],
        BUF_SAMPLES * 2,   // 256 Left + 256 Right words
        true);
}

int main(void) {
    board_init();

    // I2S PIO 초기화
    PIO pio = pio0;
    uint sm = 0;
    uint offset = pio_add_program(pio, &i2s_rx_program);
    i2s_rx_program_init(pio, sm, offset, PIN_SCK, PIN_SD, SAMPLE_RATE);

    // DMA 초기화
    dma_chan = dma_claim_unused_channel(true);
    dma_start();

    // USB 초기화
    tusb_rhport_init_t dev_init = { .role = TUSB_ROLE_DEVICE, .speed = TUSB_SPEED_AUTO };
    tusb_init(BOARD_TUD_RHPORT, &dev_init);
    if (board_init_after_tusb) board_init_after_tusb();

    while (1) {
        tud_task();

        if (!dma_channel_is_busy(dma_chan)) {
            // INMP441 I2S 32-bit word format:
            //   bit31        = delay bit (always 0)
            //   bits[30:7]   = 24-bit audio, MSB first
            //   bits[6:0]    = 0 (padding)
            //   >> 15: maps bits[30:15] into int16
            //
            // i2s_buf layout (PIO FIFO push order): L0, R0, L1, R1, ...
            for (int i = 0; i < BUF_SAMPLES; i++) {
                pcm_buf[2 * i]     = (int16_t)(i2s_buf[2 * i]     >> 15);  // Left  (Mic A)
                pcm_buf[2 * i + 1] = (int16_t)(i2s_buf[2 * i + 1] >> 15);  // Right (Mic B)
            }

            if (tud_vendor_mounted()) {
                // Send 256 stereo pairs = 1024 bytes
                tud_vendor_write((uint8_t *)pcm_buf, BUF_SAMPLES * 2 * sizeof(int16_t));
                tud_vendor_write_flush();
            }

            dma_start();
        }
    }
}

void tud_mount_cb(void)   {}
void tud_umount_cb(void)  {}
void tud_suspend_cb(bool r) { (void)r; }
void tud_resume_cb(void)  {}

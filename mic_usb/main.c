#include "bsp/board_api.h"
#include "tusb.h"
#include "hardware/pio.h"
#include "hardware/dma.h"
#include "hardware/clocks.h"
#include "i2s_rx.pio.h"

#define SAMPLE_RATE   48000
#define PIN_SCK       1       // GP1=SCK, GP2=WS (side-set)
#define PIN_SD        3       // GP3=SD

// DMA가 채울 32-bit I2S 버퍼 (256 샘플 = 5.3ms @ 48kHz)
#define BUF_SAMPLES   256
static uint32_t i2s_buf[BUF_SAMPLES];
static int16_t  pcm_buf[BUF_SAMPLES];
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
        BUF_SAMPLES,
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

        // DMA 완료 시 PCM 변환 후 bulk 전송
        if (!dma_channel_is_busy(dma_chan)) {
            // INMP441: 표준 I2S, 24-bit 2's complement, 1-bit delay
            // bit31 = I2S delay dummy (항상 0)
            // bits[30:7] = 24-bit audio (sign bit at bit30)
            // >> 15: bits[30:15]를 int16 sign bit로 맞춤
            for (int i = 0; i < BUF_SAMPLES; i++)
                pcm_buf[i] = (int16_t)(i2s_buf[i] >> 15);

            if (tud_vendor_mounted()) {
                tud_vendor_write((uint8_t *)pcm_buf, BUF_SAMPLES * 2);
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

#include "bsp/board_api.h"
#include "tusb.h"
#include "hardware/pio.h"
#include "hardware/dma.h"
#include "hardware/clocks.h"
#include "hardware/irq.h"
#include "i2s_rx.pio.h"
#include "iso_vendor.h"

#define SAMPLE_RATE   48000
#define PIN_SCK       2       // GP2=SCK, GP3=WS (side-set)
#define PIN_SD        4       // GP4=SD (both mics share, L/R pin selects channel)

// 48 stereo pairs = 1 ms at 48 kHz → exactly one 192-byte ISO packet per DMA IRQ
#define BUF_SAMPLES   48
#define ISO_BYTES     (BUF_SAMPLES * 2 * sizeof(int16_t))   // 192

static uint32_t i2s_buf[2][BUF_SAMPLES * 2];
static int16_t  pcm_buf[BUF_SAMPLES * 2];   // interleaved int16: [L0,R0,L1,R1,...]

static int dma_chan;
static volatile int active_buf = 0;
static volatile int buf_ready  = -1;

static void dma_irq_handler(void) {
    dma_hw->ints0 = 1u << dma_chan;

    buf_ready  = active_buf;
    active_buf ^= 1;
    dma_channel_set_write_addr(dma_chan, i2s_buf[active_buf], true);
}

static void dma_start(void) {
    dma_channel_config c = dma_channel_get_default_config(dma_chan);
    channel_config_set_transfer_data_size(&c, DMA_SIZE_32);
    channel_config_set_read_increment(&c, false);
    channel_config_set_write_increment(&c, true);
    channel_config_set_dreq(&c, pio_get_dreq(pio0, 0, false));
    dma_channel_configure(dma_chan, &c,
        i2s_buf[active_buf],
        &pio0->rxf[0],
        BUF_SAMPLES * 2,
        true);
}

int main(void) {
    board_init();

    // I2S PIO 초기화
    PIO pio = pio0;
    uint sm = 0;
    uint offset = pio_add_program(pio, &i2s_rx_program);
    i2s_rx_program_init(pio, sm, offset, PIN_SCK, PIN_SD, SAMPLE_RATE);

    // DMA 초기화 + 인터럽트 등록
    dma_chan = dma_claim_unused_channel(true);
    dma_channel_set_irq0_enabled(dma_chan, true);
    irq_set_exclusive_handler(DMA_IRQ_0, dma_irq_handler);
    irq_set_enabled(DMA_IRQ_0, true);
    dma_start();

    // USB 초기화
    tusb_rhport_init_t dev_init = { .role = TUSB_ROLE_DEVICE, .speed = TUSB_SPEED_AUTO };
    tusb_init(BOARD_TUD_RHPORT, &dev_init);
    if (board_init_after_tusb) board_init_after_tusb();

    while (1) {
        tud_task();

        int ready = buf_ready;
        if (ready < 0) continue;
        buf_ready = -1;

        // INMP441 32-bit word:  bit31=0 (delay), bits[30:7]=24-bit audio, bits[6:0]=0
        // (int32_t)word >> 15 maps bits[30:15] → int16
        for (int i = 0; i < BUF_SAMPLES; i++) {
            pcm_buf[2 * i]     = (int16_t)((int32_t)i2s_buf[ready][2 * i]     >> 15);
            pcm_buf[2 * i + 1] = (int16_t)((int32_t)i2s_buf[ready][2 * i + 1] >> 15);
        }

        if (iso_vendor_mounted()) {
            iso_vendor_write((uint8_t *)pcm_buf, ISO_BYTES);
        }
    }
}

void tud_mount_cb(void)   {}
void tud_umount_cb(void)  {}
void tud_suspend_cb(bool r) { (void)r; }
void tud_resume_cb(void)  {}

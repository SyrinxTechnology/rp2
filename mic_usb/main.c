#include "bsp/board_api.h"
#include "tusb.h"
#include "hardware/pio.h"
#include "hardware/dma.h"
#include "hardware/clocks.h"
#include "hardware/irq.h"
#include "i2s_rx.pio.h"
#include "iso_vendor.h"

#define SAMPLE_RATE   16000
#define PIN_SCK       2       // GP2=SCK, GP3=WS (side-set, SM0 drives)
#define PIN_SD_A      4       // GP4=SD_A  Group A: Mic1(Left) + Mic2(Right)
#define PIN_SD_B      5       // GP5=SD_B  Group B: Mic3(Left) + Mic4(Right)
#define PIN_SD_C      6       // GP6=SD_C  Group C: Mic5(Left only)

// 16 stereo pairs per group, 5 channels total → 160-byte ISO packet per 1 ms
#define BUF_SAMPLES   16
#define N_CH          5
#define ISO_BYTES     (BUF_SAMPLES * N_CH * sizeof(int16_t))   // 160

static uint32_t i2s_buf_a[2][BUF_SAMPLES * 2];   // Group A double-buffer (SM0)
static uint32_t i2s_buf_b[2][BUF_SAMPLES * 2];   // Group B double-buffer (SM1)
static uint32_t i2s_buf_c[2][BUF_SAMPLES * 2];   // Group C double-buffer (SM2)
// 5-ch interleaved: [Mic1, Mic2, Mic3, Mic4, Mic5, Mic1, Mic2, ...]
static int16_t  pcm_buf[BUF_SAMPLES * N_CH];

static int dma_chan_a, dma_chan_b, dma_chan_c;
static volatile int active_buf = 0;
static volatile int buf_ready  = -1;

static void dma_irq_handler(void) {
    if (!(dma_hw->ints0 & (1u << dma_chan_a))) return;
    dma_hw->ints0 = 1u << dma_chan_a;

    buf_ready  = active_buf;
    active_buf ^= 1;
    // Restart all three channels for the next buffer
    dma_channel_set_write_addr(dma_chan_a, i2s_buf_a[active_buf], true);
    dma_channel_set_write_addr(dma_chan_b, i2s_buf_b[active_buf], true);
    dma_channel_set_write_addr(dma_chan_c, i2s_buf_c[active_buf], true);
}

static void dma_start(void) {
    // Channel A: SM0 (pio0->rxf[0]) → i2s_buf_a
    dma_channel_config ca = dma_channel_get_default_config(dma_chan_a);
    channel_config_set_transfer_data_size(&ca, DMA_SIZE_32);
    channel_config_set_read_increment(&ca, false);
    channel_config_set_write_increment(&ca, true);
    channel_config_set_dreq(&ca, pio_get_dreq(pio0, 0, false));
    dma_channel_configure(dma_chan_a, &ca,
        i2s_buf_a[active_buf], &pio0->rxf[0], BUF_SAMPLES * 2, false);

    // Channel B: SM1 (pio0->rxf[1]) → i2s_buf_b
    dma_channel_config cb = dma_channel_get_default_config(dma_chan_b);
    channel_config_set_transfer_data_size(&cb, DMA_SIZE_32);
    channel_config_set_read_increment(&cb, false);
    channel_config_set_write_increment(&cb, true);
    channel_config_set_dreq(&cb, pio_get_dreq(pio0, 1, false));
    dma_channel_configure(dma_chan_b, &cb,
        i2s_buf_b[active_buf], &pio0->rxf[1], BUF_SAMPLES * 2, false);

    // Channel C: SM2 (pio0->rxf[2]) → i2s_buf_c
    dma_channel_config cc = dma_channel_get_default_config(dma_chan_c);
    channel_config_set_transfer_data_size(&cc, DMA_SIZE_32);
    channel_config_set_read_increment(&cc, false);
    channel_config_set_write_increment(&cc, true);
    channel_config_set_dreq(&cc, pio_get_dreq(pio0, 2, false));
    dma_channel_configure(dma_chan_c, &cc,
        i2s_buf_c[active_buf], &pio0->rxf[2], BUF_SAMPLES * 2, false);

    // Start all three simultaneously
    dma_start_channel_mask((1u << dma_chan_a) | (1u << dma_chan_b) | (1u << dma_chan_c));
}

int main(void) {
    board_init();

    PIO pio = pio0;
    uint offset = pio_add_program(pio, &i2s_rx_program);

    // SM0: Group A — drives SCK/WS (GP2/GP3) + reads SD_A (GP4)
    i2s_rx_program_init(pio, 0, offset, PIN_SCK, PIN_SD_A, SAMPLE_RATE);
    // i2s_rx_program_init() briefly enables SM0 then we stop it.
    // The PC has advanced past offset, so we must reset it explicitly
    // before the lockstep start — otherwise SM0/SM1 start at different
    // program positions and L/R framing is misaligned.
    pio_sm_set_enabled(pio, 0, false);
    pio_sm_clear_fifos(pio, 0);
    pio_sm_restart(pio, 0);
    pio_sm_exec(pio, 0, pio_encode_jmp(offset));   // PC ← program start

    // SM1: Group B — reads SD_B (GP5) only; SCK/WS remain driven by SM0
    i2s_rx_slave_init(pio, 1, offset, PIN_SCK, PIN_SD_B, SAMPLE_RATE);

    // SM2: Group C — reads SD_C (GP6) only; Mic5 Left channel
    i2s_rx_slave_init(pio, 2, offset, PIN_SCK, PIN_SD_C, SAMPLE_RATE);

    // Start SM0, SM1, SM2 in lockstep so they sample on the same SCK edges
    pio_enable_sm_mask_in_sync(pio, (1u << 0) | (1u << 1) | (1u << 2));

    // DMA: only channel A fires IRQ; handler restarts all three
    dma_chan_a = dma_claim_unused_channel(true);
    dma_chan_b = dma_claim_unused_channel(true);
    dma_chan_c = dma_claim_unused_channel(true);
    dma_channel_set_irq0_enabled(dma_chan_a, true);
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

        // INMP441 32-bit word: (int32_t)word >> 15 → int16
        // 5-ch interleave: [Mic1, Mic2, Mic3, Mic4, Mic5, ...]
        for (int i = 0; i < BUF_SAMPLES; i++) {
            pcm_buf[5*i]   = (int16_t)((int32_t)i2s_buf_a[ready][2*i]   >> 15); // Mic1 (A-L)
            pcm_buf[5*i+1] = (int16_t)((int32_t)i2s_buf_a[ready][2*i+1] >> 15); // Mic2 (A-R)
            pcm_buf[5*i+2] = (int16_t)((int32_t)i2s_buf_b[ready][2*i]   >> 15); // Mic3 (B-L)
            pcm_buf[5*i+3] = (int16_t)((int32_t)i2s_buf_b[ready][2*i+1] >> 15); // Mic4 (B-R)
            pcm_buf[5*i+4] = (int16_t)((int32_t)i2s_buf_c[ready][2*i]   >> 15); // Mic5 (C-L)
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

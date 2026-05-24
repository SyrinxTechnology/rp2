#include "tusb.h"
#include "device/usbd_pvt.h"
#include "iso_vendor.h"

// Interface matching: Class=0xFF, SubClass=0x02, Protocol=0x00
// (distinct from picotool reset: SubClass=0x00, Protocol=0x01)
#define ISO_VENDOR_SUBCLASS  0x02
#define ISO_VENDOR_PROTOCOL  0x00

// 48kHz × 2ch × 2 bytes / 1000 frames = 192 bytes per USB SOF frame
#define ISO_PACKET_SIZE  192

static uint8_t _ep_in;
static bool    _mounted;

// Must remain valid until xfer_cb fires; placed in USB-accessible memory
CFG_TUD_MEM_SECTION CFG_TUSB_MEM_ALIGN
static uint8_t _ep_buf[ISO_PACKET_SIZE];

// ── class driver callbacks ───────────────────────────────────────────────────

static void isovendord_init(void) {
    _mounted = false;
    _ep_in   = 0;
}

static void isovendord_reset(uint8_t rhport) {
    (void)rhport;
    _mounted = false;
}

static uint16_t isovendord_open(uint8_t rhport,
                                 tusb_desc_interface_t const *itf_desc,
                                 uint16_t max_len)
{
    TU_VERIFY(TUSB_CLASS_VENDOR_SPECIFIC == itf_desc->bInterfaceClass &&
              ISO_VENDOR_SUBCLASS        == itf_desc->bInterfaceSubClass &&
              ISO_VENDOR_PROTOCOL        == itf_desc->bInterfaceProtocol, 0);

    uint16_t drv_len = tu_desc_len(itf_desc);
    TU_VERIFY(max_len >= drv_len + sizeof(tusb_desc_endpoint_t), 0);

    tusb_desc_endpoint_t const *ep_desc =
        (tusb_desc_endpoint_t const *)tu_desc_next(itf_desc);
    TU_VERIFY(TUSB_DESC_ENDPOINT == ep_desc->bDescriptorType, 0);
    TU_VERIFY(tu_edpt_dir(ep_desc->bEndpointAddress) == TUSB_DIR_IN, 0);

    _ep_in = ep_desc->bEndpointAddress;

    // ISO endpoint requires two-step open (RP2040 rejects ISO in usbd_edpt_open)
    TU_ASSERT(usbd_edpt_iso_alloc(rhport, _ep_in, ep_desc->wMaxPacketSize), 0);
    TU_ASSERT(usbd_edpt_iso_activate(rhport, ep_desc), 0);

    _mounted = true;
    drv_len += (uint16_t)tu_desc_len(ep_desc);
    return drv_len;
}

static bool isovendord_control_xfer_cb(uint8_t rhport, uint8_t stage,
                                        tusb_control_request_t const *request)
{
    (void)rhport; (void)stage; (void)request;
    return false;
}

static bool isovendord_xfer_cb(uint8_t rhport, uint8_t ep_addr,
                                xfer_result_t result, uint32_t xferred_bytes)
{
    (void)rhport; (void)ep_addr; (void)result; (void)xferred_bytes;
    return true;
}

static usbd_class_driver_t const _driver = {
#if CFG_TUSB_DEBUG >= 2
    .name            = "ISO_VENDOR",
#endif
    .init            = isovendord_init,
    .reset           = isovendord_reset,
    .open            = isovendord_open,
    .control_xfer_cb = isovendord_control_xfer_cb,
    .xfer_cb         = isovendord_xfer_cb,
    .sof             = NULL,
};

usbd_class_driver_t const *usbd_app_driver_get_cb(uint8_t *driver_count) {
    *driver_count = 1;
    return &_driver;
}

// ── public API ───────────────────────────────────────────────────────────────

bool iso_vendor_mounted(void) {
    return _mounted;
}

bool iso_vendor_write(const uint8_t *data, uint16_t len) {
    if (!_mounted) return false;
    if (usbd_edpt_busy(0, _ep_in)) return false;   // previous xfer still in flight
    memcpy(_ep_buf, data, len);
    return usbd_edpt_xfer(0, _ep_in, _ep_buf, len);
}

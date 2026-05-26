#include "tusb.h"

tusb_desc_device_t const desc_device = {
    .bLength            = sizeof(tusb_desc_device_t),
    .bDescriptorType    = TUSB_DESC_DEVICE,
    .bcdUSB             = 0x0200,
    .bDeviceClass       = 0x00,
    .bDeviceSubClass    = 0x00,
    .bDeviceProtocol    = 0x00,
    .bMaxPacketSize0    = CFG_TUD_ENDPOINT0_SIZE,
    .idVendor           = 0xCafe,
    .idProduct          = 0x4020,
    .bcdDevice          = 0x0101,   // bump version: ISO variant
    .iManufacturer      = 0x01,
    .iProduct           = 0x02,
    .iSerialNumber      = 0x03,
    .bNumConfigurations = 0x01,
};

uint8_t const *tud_descriptor_device_cb(void) {
    return (uint8_t const *)&desc_device;
}

// ── Configuration descriptor ─────────────────────────────────────────────────
//
// Interface 0: Vendor Specific (Class=0xFF, SubClass=0x02, Protocol=0x00)
//   EP 0x81: ISO IN, wMaxPacketSize=128, bInterval=1
//            128 = 16000 Hz × 4 ch × 2 bytes / 1000 frames/s
//
#define EPNUM_ISO_IN   0x81

#define CONFIG_TOTAL_LEN  (TUD_CONFIG_DESC_LEN \
                         + sizeof(tusb_desc_interface_t) \
                         + sizeof(tusb_desc_endpoint_t))

uint8_t const desc_configuration[] = {
    // Configuration descriptor
    TUD_CONFIG_DESCRIPTOR(1, 1, 0, CONFIG_TOTAL_LEN, 0x00, 100),

    // Interface 0: Vendor Specific ISO IN
    9,                              // bLength
    TUSB_DESC_INTERFACE,            // bDescriptorType
    0,                              // bInterfaceNumber
    0,                              // bAlternateSetting
    1,                              // bNumEndpoints
    TUSB_CLASS_VENDOR_SPECIFIC,     // bInterfaceClass    = 0xFF
    0x02,                           // bInterfaceSubClass = 0x02
    0x00,                           // bInterfaceProtocol = 0x00
    0,                              // iInterface

    // Endpoint 0x81: ISO IN
    7,                              // bLength
    TUSB_DESC_ENDPOINT,             // bDescriptorType
    EPNUM_ISO_IN,                   // bEndpointAddress   = 0x81
    0x01,                           // bmAttributes: ISO, No Sync, Data
    U16_TO_U8S_LE(128),             // wMaxPacketSize = 128 (4ch × 16 × 2)
    1,                              // bInterval: every 1 frame (1 ms, Full Speed)
};

uint8_t const *tud_descriptor_configuration_cb(uint8_t index) {
    (void)index;
    return desc_configuration;
}

// ── String descriptors ───────────────────────────────────────────────────────

static char const *string_desc_arr[] = {
    (const char[]){ 0x09, 0x04 },
    "RP2040",
    "IsoMic",
    "0001",
};

static uint16_t _desc_str[32 + 1];

uint16_t const *tud_descriptor_string_cb(uint8_t index, uint16_t langid) {
    (void)langid;
    size_t chr_count;

    if (index == 0) {
        memcpy(&_desc_str[1], string_desc_arr[0], 2);
        chr_count = 1;
    } else {
        if (index >= sizeof(string_desc_arr) / sizeof(string_desc_arr[0])) return NULL;
        const char *str = string_desc_arr[index];
        chr_count = strlen(str);
        if (chr_count > 32) chr_count = 32;
        for (size_t i = 0; i < chr_count; i++) _desc_str[1 + i] = str[i];
    }
    _desc_str[0] = (uint16_t)((TUSB_DESC_STRING << 8) | (2 * chr_count + 2));
    return _desc_str;
}

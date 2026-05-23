/*
 * Picotool-compatible software reset interface.
 *
 * Exposes a vendor-specific USB interface that picotool uses to reboot the
 * device into BOOTSEL (USB bootloader) mode without pressing the physical
 * button:
 *
 *   picotool reboot -f          ← reboot to flash (normal run)
 *   picotool reboot -u          ← reboot to BOOTSEL / UF2 mode
 *
 * Protocol matches pico-sdk's pico_stdio_usb reset_interface implementation:
 *   Class    = 0xFF  VENDOR_SPECIFIC
 *   SubClass = 0x00  RESET_INTERFACE_SUBCLASS
 *   Protocol = 0x01  RESET_INTERFACE_PROTOCOL
 *   bRequest = 0x01  RESET_REQUEST_BOOTSEL
 *   bRequest = 0x02  RESET_REQUEST_FLASH
 */

#include "tusb.h"
#include "device/usbd_pvt.h"
#include "pico/bootrom.h"
#include "hardware/watchdog.h"

// Reset request codes (from pico/usb_reset_interface.h)
#define RESET_INTERFACE_SUBCLASS  0x00
#define RESET_INTERFACE_PROTOCOL  0x01
#define RESET_REQUEST_BOOTSEL     0x01
#define RESET_REQUEST_FLASH       0x02

// Delay before watchdog reboots to flash (ms)
#define RESET_FLASH_DELAY_MS      100

static uint8_t itf_num;

static void resetd_init(void) {}

static void resetd_reset(uint8_t __unused rhport) {
    itf_num = 0;
}

static uint16_t resetd_open(uint8_t __unused rhport,
                             tusb_desc_interface_t const *itf_desc,
                             uint16_t max_len)
{
    // Only claim this interface if it matches the reset interface signature
    TU_VERIFY(TUSB_CLASS_VENDOR_SPECIFIC == itf_desc->bInterfaceClass &&
              RESET_INTERFACE_SUBCLASS   == itf_desc->bInterfaceSubClass &&
              RESET_INTERFACE_PROTOCOL   == itf_desc->bInterfaceProtocol, 0);

    uint16_t const drv_len = sizeof(tusb_desc_interface_t);
    TU_VERIFY(max_len >= drv_len, 0);

    itf_num = itf_desc->bInterfaceNumber;
    return drv_len;
}

static bool resetd_control_xfer_cb(uint8_t __unused rhport, uint8_t stage,
                                    tusb_control_request_t const *request)
{
    if (stage != CONTROL_STAGE_SETUP) return true;   // ignore DATA / ACK stages
    if (request->wIndex != itf_num)   return false;

    if (request->bRequest == RESET_REQUEST_BOOTSEL) {
        // Acknowledge, then reboot into BOOTSEL / UF2 mode
        tud_control_status(rhport, request);
        tud_task();
        reset_usb_boot(0, 0);
        // reset_usb_boot() never returns
    }

    if (request->bRequest == RESET_REQUEST_FLASH) {
        // Acknowledge, then watchdog-reboot back to flash
        tud_control_status(rhport, request);
        watchdog_reboot(0, 0, RESET_FLASH_DELAY_MS);
        return true;
    }

    return false;
}

static bool resetd_xfer_cb(uint8_t __unused rhport,
                            uint8_t __unused ep_addr,
                            xfer_result_t __unused result,
                            uint32_t __unused xferred_bytes)
{
    return true;
}

static usbd_class_driver_t const _resetd_driver = {
#if CFG_TUSB_DEBUG >= 2
    .name             = "RESET",
#endif
    .init             = resetd_init,
    .reset            = resetd_reset,
    .open             = resetd_open,
    .control_xfer_cb  = resetd_control_xfer_cb,
    .xfer_cb          = resetd_xfer_cb,
    .sof              = NULL,
};

// TinyUSB calls this to discover application-defined extra class drivers
usbd_class_driver_t const *usbd_app_driver_get_cb(uint8_t *driver_count) {
    *driver_count = 1;
    return &_resetd_driver;
}

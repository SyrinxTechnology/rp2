#pragma once
#include <stdint.h>
#include <stdbool.h>

// Custom ISO IN vendor class driver.
// Appears to the OS as Vendor Specific (Class=0xFF) — no OS audio driver binding.
// Uses RP2040's ISO endpoint path: usbd_edpt_iso_alloc + usbd_edpt_iso_activate.

bool iso_vendor_mounted(void);

// Queue one ISO IN packet (up to 192 bytes for 48kHz stereo 16-bit).
// Returns false if not mounted or previous transfer still in flight (dropped packet).
bool iso_vendor_write(const uint8_t *data, uint16_t len);

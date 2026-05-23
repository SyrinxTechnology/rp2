import usb.core, usb.util
import numpy as np
import sys

SAMPLE_RATE = 48000
BAR_MAX = 50

dev = usb.core.find(idVendor=0xCafe, idProduct=0x4020)
if dev is None:
    print("장치 없음"); sys.exit(1)
dev.set_configuration()

ep = None
for cfg in dev:
    for intf in cfg:
        for e in intf:
            if usb.util.endpoint_direction(e.bEndpointAddress) == usb.util.ENDPOINT_IN:
                ep = e; break

print(f"EP {hex(ep.bEndpointAddress)} 연결됨  (Ctrl+C로 종료)")
print(f"{'RMS':>6}  {'PEAK':>6}  바  (소리 내보세요)")
print("-" * 60)

# DC offset 측정 (첫 20패킷)
dc = 0.0
for _ in range(20):
    raw = bytes(ep.read(128, timeout=1000))
    s = np.frombuffer(raw, dtype=np.int16)
    if len(s): dc += float(s.mean())
dc /= 20

try:
    while True:
        raw = bytes(ep.read(512, timeout=1000))
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) - dc
        if len(samples) == 0:
            continue

        rms  = float(np.sqrt(np.mean(samples ** 2)))
        peak = float(np.max(np.abs(samples)))

        # 로그 스케일 바 (무음=0, 최대음압=50)
        # INMP441 노이즈 플로어 ~30 counts → dBFS 기준
        db = 20 * np.log10(max(rms, 1) / 32768)  # 0 dBFS = 32768
        bar_len = max(0, min(BAR_MAX, int((db + 80) / 80 * BAR_MAX)))
        bar = "█" * bar_len + "░" * (BAR_MAX - bar_len)

        sys.stdout.write(f"\r{rms:6.0f}  {peak:6.0f}  [{bar}] {db:5.1f}dB")
        sys.stdout.flush()

except KeyboardInterrupt:
    print("\n종료")

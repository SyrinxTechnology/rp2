"""
DoA 진단 스크립트 — 실시간 쌍별 TDOA / 각도 출력
==================================================
실행하면 0.5초마다 한 줄씩 출력한다.
소리를 내면서 각 쌍의 TDOA와 추정 각도를 직접 확인한다.

사용법:
  uv run diag_doa.py
  Ctrl-C 로 종료
"""

import math, time
import numpy as np
import usb.core, usb.util

# ── 파라미터 (spectrum.py 와 동일) ─────────────────────────────────────────────
SAMPLE_RATE   = 16000
BUF_SAMPLES   = 16
USB_READ      = BUF_SAMPLES * 5 * 2
PITCH         = 0.00254
MIC_POSITIONS = np.array([[-15,-16],[-15,+16],[0,+16],[+14,+16],[+102,+16]], dtype=float) * PITCH
SRP_PAIRS     = [(1,2),(1,3),(2,3),(1,4),(2,4),(3,4)]
PAIR_NAMES    = ["M2-M3","M2-M4","M3-M4","M2-M5","M3-M5","M4-M5"]
SOUND_SPEED   = 343.0
GCC_WIN       = 512
GCC_FREQ_ABS_MIN = 100.0   # 쌍별 하한 = max(GCC_FREQ_ABS_MIN, c/(8·|Δx|))
ALIASING_MARGIN  = 0.95
UPDATE_PACKETS   = 8   # ~8ms마다 출력

# ── 파생 상수 ──────────────────────────────────────────────────────────────────
N_FFT   = 1 << int(math.ceil(math.log2(2 * GCC_WIN - 1)))
FREQS   = np.fft.rfftfreq(N_FFT, d=1.0 / SAMPLE_RATE)
DX_LIST = [float(MIC_POSITIONS[j,0] - MIC_POSITIONS[i,0]) for i,j in SRP_PAIRS]
TAU_MAX = [dx / SOUND_SPEED * SAMPLE_RATE for dx in DX_LIST]   # samples

# 쌍별 주파수 마스크 — 하한: λ/8 기준, 상한: aliasing 한계
FMASK_LIST = []
F_HI_LIST  = []
F_LO_LIST  = []
for dx in DX_LIST:
    f_lo = max(GCC_FREQ_ABS_MIN, SOUND_SPEED / (8 * abs(dx)))
    f_hi = min(SOUND_SPEED / (2*abs(dx)) * ALIASING_MARGIN, SAMPLE_RATE/2 * ALIASING_MARGIN)
    FMASK_LIST.append((FREQS >= f_lo) & (FREQS <= f_hi))
    F_HI_LIST.append(f_hi)
    F_LO_LIST.append(f_lo)

# ── USB ────────────────────────────────────────────────────────────────────────
dev = usb.core.find(idVendor=0xCafe, idProduct=0x4020)
if dev is None:
    print("USB 장치 없음"); raise SystemExit(1)
for cfg in dev:
    for intf in cfg:
        try: dev.detach_kernel_driver(intf.bInterfaceNumber)
        except Exception: pass
try:
    dev.set_configuration()
except usb.core.USBError:
    pass  # 이미 커널이 구성한 경우 스킵
ep_in = [e for cfg in dev for intf in cfg for e in intf
         if usb.util.endpoint_direction(e.bEndpointAddress) == usb.util.ENDPOINT_IN][0]

# ── 링버퍼 ────────────────────────────────────────────────────────────────────
rings   = [np.zeros(GCC_WIN, dtype=np.float32) for _ in range(5)]
filled  = 0
pkt_ctr = 0

def gcc_peak_tdoa(x1, x2, mask, tau_max):
    """PHAT GCC 피크 TDOA (samples), 쌍별 주파수 마스크 사용."""
    X1 = np.fft.rfft(x1 - x1.mean(), n=N_FFT)
    X2 = np.fft.rfft(x2 - x2.mean(), n=N_FFT)
    G  = X1 * np.conj(X2)
    G_phat = np.zeros_like(G)
    G_phat[mask] = G[mask] / (np.abs(G[mask]) + 1e-8)  # 마스크 밖은 0
    gcc  = np.fft.irfft(G_phat, n=N_FFT)
    lag  = int(math.ceil(tau_max * 1.5))
    trimmed = np.concatenate([gcc[-lag:], gcc[:lag+1]])
    lags    = np.arange(-lag, lag+1)
    return float(lags[np.argmax(trimmed)])

# ── 헤더 ──────────────────────────────────────────────────────────────────────
flo_str = "/".join(f"{fl:.0f}" for fl in F_LO_LIST)
fhi_str = "/".join(f"{fh:.0f}" for fh in F_HI_LIST)
header = (f"{'RMS':>6}  [f_lo={flo_str} f_hi={fhi_str}]  "
          + "  ".join(f"{n}(τ/τmax,°)" for n in PAIR_NAMES))
print(header)
print("-" * len(header))

try:
    while True:
        raw = ep_in.read(USB_READ, timeout=200)
        s   = np.frombuffer(bytes(raw), dtype=np.int16).astype(np.float32)
        n   = len(s) // 5
        for ch in range(5):
            rings[ch] = np.roll(rings[ch], -n)
            rings[ch][-n:] = s[ch::5]
        filled = min(filled + n, GCC_WIN)
        pkt_ctr += 1

        if filled < GCC_WIN or pkt_ctr < UPDATE_PACKETS:
            continue
        pkt_ctr = 0

        rms = float(np.sqrt(np.mean(sum(rings[ch]**2 for ch in range(5))) / 5))

        cols = []
        for k, (i, j) in enumerate(SRP_PAIRS):
            tdoa = gcc_peak_tdoa(rings[i], rings[j], FMASK_LIST[k], TAU_MAX[k])
            ratio = tdoa / TAU_MAX[k]
            sin_v = float(np.clip(ratio, -1.0, 1.0))
            deg   = math.degrees(math.asin(sin_v))
            cols.append(f"  {ratio:+.2f},{deg:+5.1f}°")

        print(f"{rms:6.1f}  {'  '.join(cols)}")

except KeyboardInterrupt:
    print("\n종료")

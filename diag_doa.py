"""
DoA 진단 스크립트 — SRP-PHAT 실시간 각도 출력 (spectrum.py 동일 알고리즘)
==========================================================================
사용법:
  uv run diag_doa.py              # Ctrl-C로 종료
  uv run diag_doa.py 10           # 10초 후 자동 종료
  uv run diag_doa.py 10 out.csv   # 10초 수집 후 CSV 저장
"""

import math, sys, time, os
import numpy as np
import usb.core, usb.util

# ── 커맨드라인 인자 ─────────────────────────────────────────────────────────────
_args    = sys.argv[1:]
DURATION = float(_args[0]) if len(_args) >= 1 else None
OUTFILE  = _args[1]        if len(_args) >= 2 else None

# ── 파라미터 (spectrum.py 와 동일) ─────────────────────────────────────────────
SAMPLE_RATE      = 16000
BUF_SAMPLES      = 16
USB_READ         = BUF_SAMPLES * 5 * 2
PITCH            = 0.00254
MIC_POSITIONS    = np.array([
    [ -14,    0],  # Mic1  (-35.56,   0.00 mm)
    [  -7,    0],  # Mic2  (-17.78,   0.00 mm)
    [   0,    0],  # Mic3  (  0.00,   0.00 mm)  Group B Left  ← 중앙 원점
    [  +7,    0],  # Mic4  (+17.78,   0.00 mm)
    [ +13,    0],  # Mic5  (+33.02,   0.00 mm)
], dtype=float) * PITCH
# SRP 쌍: 모든 인접 쌍 + 일부 해상도 보강용 징검다리 쌍 활용 (공간 앨리어싱이 없도록 구성)
SRP_PAIRS        = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (1, 3), (2, 4)]
SOUND_SPEED      = 343.0
GCC_WIN          = 512
GCC_HOP          = 2
SRP_F_LO         = 300.0   # Hz — 절대 하한
SRP_F_HI         = 4000.0  # Hz — 절대 상한 (짧은 쌍 기준)
HIST_BINS        = 181
ENERGY_GATE      = 6.0
NEEDLE_SNR       = 1.5
UPDATE_PACKETS   = GCC_HOP

# ── SRP 사전 계산 (spectrum.py 와 동일) ────────────────────────────────────────
_N_FFT   = 1 << int(math.ceil(math.log2(2 * GCC_WIN - 1)))
_FREQS   = np.fft.rfftfreq(_N_FFT, d=1.0 / SAMPLE_RATE)
_ANGLES  = np.arange(-90, 91, 1.0)

_FMASK_LIST  = []
_PHASES_LIST = []
_F_HI_LIST   = []

for _pi, _pj in SRP_PAIRS:
    _dx      = float(MIC_POSITIONS[_pj, 0] - MIC_POSITIONS[_pi, 0])
    _f_alias = SOUND_SPEED / (2.0 * abs(_dx))
    _f_hi    = min(_f_alias * 0.95, SRP_F_HI)
    _mask    = (_FREQS >= SRP_F_LO) & (_FREQS <= _f_hi)
    _f_m     = _FREQS[_mask]
    _taus    = (_dx / SOUND_SPEED) * np.sin(np.radians(_ANGLES))
    _FMASK_LIST.append(_mask)
    _PHASES_LIST.append(np.exp(2j * np.pi * _taus[:, np.newaxis] * _f_m[np.newaxis, :]))
    _F_HI_LIST.append(_f_hi)


def srp_phat(mics: list) -> np.ndarray:
    """spectrum.py _srp_joint_scan_multi 와 동일한 SRP-PHAT."""
    srp = np.zeros(HIST_BINS)
    for k, (i, j) in enumerate(SRP_PAIRS):
        x1 = mics[i] - float(np.mean(mics[i]))
        x2 = mics[j] - float(np.mean(mics[j]))
        X1 = np.fft.rfft(x1, n=_N_FFT)
        X2 = np.fft.rfft(x2, n=_N_FFT)
        G  = X1 * np.conj(X2)
        G /= (np.abs(G) + 1e-8)
        G_m = G[_FMASK_LIST[k]]
        srp += np.real(_PHASES_LIST[k] @ G_m)
    return srp


def find_peak(srp: np.ndarray):
    """포물선 보간으로 SRP 피크 각도 반환. (각도, SNR) 튜플."""
    i   = int(np.argmax(srp))
    snr = float(srp[i]) / (float(np.mean(srp)) + 1e-8)
    frac = 0.0
    if 0 < i < len(srp) - 1:
        a, b, c = float(srp[i-1]), float(srp[i]), float(srp[i+1])
        d = a - 2*b + c
        if abs(d) > 1e-10:
            frac = float(max(-0.5, min(0.5, 0.5 * (a - c) / d)))
    deg = (i + frac) - 90.0
    return deg, snr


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
    pass
ep_in = [e for cfg in dev for intf in cfg for e in intf
         if usb.util.endpoint_direction(e.bEndpointAddress) == usb.util.ENDPOINT_IN][0]

# ── 링버퍼 ────────────────────────────────────────────────────────────────────
rings   = [np.zeros(GCC_WIN, dtype=np.float32) for _ in range(5)]
filled  = 0
pkt_ctr = 0

# ── 헤더 ──────────────────────────────────────────────────────────────────────
_fhi_str = "/".join(f"{f:.0f}" for f in _F_HI_LIST)
print(f"SRP-PHAT  f_lo={SRP_F_LO:.0f}Hz  f_hi(쌍별)={_fhi_str}Hz")
print(f"{'RMS':>6}  {'angle':>7}  {'SNR':>5}")
print("-" * 28)

rows = []
t0   = time.time()
if DURATION:
    print(f"[{DURATION:.0f}초 수집 중...]", flush=True)

try:
    while True:
        if DURATION and (time.time() - t0) >= DURATION:
            break

        raw = ep_in.read(USB_READ, timeout=200)
        s   = np.frombuffer(bytes(raw), dtype=np.int16).astype(np.float32)
        n   = len(s) // 5
        if n == 0:
            continue

        for ch in range(5):
            rings[ch] = np.roll(rings[ch], -n)
            rings[ch][-n:] = s[ch::5]
        filled  = min(filled + n, GCC_WIN)
        pkt_ctr += 1

        if filled < GCC_WIN or pkt_ctr < UPDATE_PACKETS:
            continue
        pkt_ctr = 0

        rms = math.sqrt(float(np.mean(sum(rings[ch]**2 for ch in range(5)))) / 5)
        if rms < ENERGY_GATE:
            print(f"{rms:6.1f}  {'(무음)':>7}", flush=True)
            rows.append([f"{time.time()-t0:.3f}", f"{rms:.1f}", "", ""])
            continue

        srp        = srp_phat(rings)
        deg, snr   = find_peak(srp)
        active     = "✓" if snr >= NEEDLE_SNR else "?"
        print(f"{rms:6.1f}  {deg:+6.1f}°  {snr:5.2f} {active}", flush=True)
        rows.append([f"{time.time()-t0:.3f}", f"{rms:.1f}", f"{deg:.2f}", f"{snr:.3f}"])

except KeyboardInterrupt:
    pass

# ── 저장 ──────────────────────────────────────────────────────────────────────
if rows:
    outpath = OUTFILE if OUTFILE else (f"data/diag_{time.strftime('%H%M%S')}.csv" if DURATION else None)
    if outpath:
        os.makedirs(os.path.dirname(os.path.abspath(outpath)), exist_ok=True)
        with open(outpath, "w") as f:
            f.write("time_s,rms,srp_deg,snr\n")
            for r in rows:
                f.write(",".join(r) + "\n")
        print(f"\n저장 완료: {outpath}  ({len(rows)}행)")
    else:
        print("\n종료")

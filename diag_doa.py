"""
DoA 진단 스크립트 — SRP-PHAT 실시간 각도 출력 + 쌍별 TDOA 상세 진단
==========================================================================
사용법:
  uv run diag_doa.py              # Ctrl-C로 종료
  uv run diag_doa.py 10           # 10초 후 자동 종료
  uv run diag_doa.py 10 out.csv   # 10초 수집 후 CSV 저장
  uv run diag_doa.py 10 - -v      # 상세 쌍별 TDOA 진단 모드
"""

import math, sys, time, os
import numpy as np
import usb.core, usb.util

# ── 커맨드라인 인자 ─────────────────────────────────────────────────────────────
_args    = sys.argv[1:]
DURATION = float(_args[0]) if len(_args) >= 1 else None
OUTFILE  = (_args[1] if _args[1] != '-' else None) if len(_args) >= 2 else None
VERBOSE  = '-v' in _args  # 쌍별 TDOA 상세 진단 모드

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
# SRP 쌍: dx ≥ 33mm 쌍만 사용 (spectrum.py 와 동일).
#   짧은 쌍(17.78mm)은 목소리 30°에서 TDOA ≈ 0.42 sample → GCC 피크가 lag=0으로 스냅되어
#   SRP를 0° 방향으로 편향시키는 문제가 있음.
SRP_PAIRS        = [
    (0, 2),  # Mic1-Mic3  dx= 35.56 mm
    (1, 3),  # Mic2-Mic4  dx= 35.56 mm
    (2, 4),  # Mic3-Mic5  dx= 33.02 mm
    (0, 3),  # Mic1-Mic4  dx= 53.34 mm
    (1, 4),  # Mic2-Mic5  dx= 50.80 mm
    (0, 4),  # Mic1-Mic5  dx= 68.58 mm
]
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
_WIN     = np.hanning(GCC_WIN).astype(np.float32)   # spectrum.py 와 동일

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
        x1 = (mics[i] - float(np.mean(mics[i]))) * _WIN
        x2 = (mics[j] - float(np.mean(mics[j]))) * _WIN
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


# ── 기하 사전 계산 ─────────────────────────────────────────────────────────────
_PAIR_DX = [
    float(MIC_POSITIONS[j, 0] - MIC_POSITIONS[i, 0])
    for i, j in SRP_PAIRS
]
_SRP_MAX_DX = max(abs(dx) for dx in _PAIR_DX)


def tdoa_per_pair(mics: list) -> list:
    """각 SRP 쌍에 대해 GCC-PHAT peak lag(샘플) 및 implied 각도를 반환.

    반환: [(pair_label, dx_mm, lag_samp, tau_us, implied_deg), ...]
    """
    max_lag = int(math.ceil(_SRP_MAX_DX / SOUND_SPEED * SAMPLE_RATE)) + 4
    results = []
    for k, (i, j) in enumerate(SRP_PAIRS):
        x1 = (mics[i] - float(np.mean(mics[i]))) * _WIN
        x2 = (mics[j] - float(np.mean(mics[j]))) * _WIN
        X1 = np.fft.rfft(x1, n=_N_FFT)
        X2 = np.fft.rfft(x2, n=_N_FFT)
        G  = X1 * np.conj(X2)
        G /= (np.abs(G) + 1e-8)
        gcc_full = np.fft.irfft(G, n=_N_FFT).real   # (N_FFT,)

        # 양쪽 lag 범위 추출: [-max_lag, ..., +max_lag]
        lags_arr = np.concatenate([gcc_full[-max_lag:], gcc_full[:max_lag + 1]])
        lag_vals = np.arange(-max_lag, max_lag + 1, dtype=float)

        peak_idx  = int(np.argmax(lags_arr))
        peak_lag  = float(lag_vals[peak_idx])
        # 포물선 보간
        if 0 < peak_idx < len(lags_arr) - 1:
            a, b, c = lags_arr[peak_idx - 1], lags_arr[peak_idx], lags_arr[peak_idx + 1]
            d = a - 2 * b + c
            if abs(d) > 1e-10:
                peak_lag += float(max(-0.5, min(0.5, 0.5 * (a - c) / d)))

        dx       = _PAIR_DX[k]
        tau_s    = peak_lag / SAMPLE_RATE
        sin_val  = max(-1.0, min(1.0, tau_s * SOUND_SPEED / dx))
        imp_deg  = math.degrees(math.asin(sin_val))
        label    = f"M{i+1}-M{j+1}"
        results.append((label, dx * 1000.0, peak_lag, tau_s * 1e6, imp_deg))
    return results


def print_reference_table():
    """기준 각도(10°~60°)에서 각 쌍의 예상 TDOA(샘플) 출력."""
    ref_angles = [10, 20, 30, 45, 60]
    header = f"  {'쌍':>6}  {'dx(mm)':>7} │ " + "  ".join(f"{a:+3d}°" for a in ref_angles)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for k, (i, j) in enumerate(SRP_PAIRS):
        dx    = _PAIR_DX[k]
        lags  = [dx / SOUND_SPEED * math.sin(math.radians(a)) * SAMPLE_RATE
                 for a in ref_angles]
        lag_s = "  ".join(f"{l:+6.2f}" for l in lags)
        print(f"  M{i+1}-M{j+1}  {dx*1000:>7.2f} │ {lag_s}")
    print()


def print_pair_tdoa(results: list, srp_deg: float, snr: float):
    """쌍별 TDOA 결과 테이블 출력."""
    print(f"\n  SRP 합산 추정 → {srp_deg:+6.1f}°  (SNR {snr:.2f})")
    print(f"  {'쌍':>6}  {'dx(mm)':>7}  {'lag(smp)':>9}  {'τ(μs)':>7}  {'각도':>7}")
    print("  " + "-" * 50)
    for label, dx_mm, lag, tau_us, deg in results:
        print(f"  {label:>6}  {dx_mm:>7.2f}  {lag:>+9.3f}  {tau_us:>+7.2f}  {deg:>+7.2f}°")
    print()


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
if VERBOSE:
    print("\n[기준 TDOA 표] 각 각도에서 기대되는 lag (샘플) — 실측과 비교하세요")
    print_reference_table()
    print("[실시간 쌍별 TDOA 진단]  (에너지 있는 프레임마다 출력)")
else:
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

        if VERBOSE:
            pair_results = tdoa_per_pair(rings)
            print_pair_tdoa(pair_results, deg, snr)
        else:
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

import sys
import math
import queue
import threading

import numpy as np
import usb.core, usb.util
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout,
                              QHBoxLayout, QWidget)
from PyQt5.QtCore import QTimer, Qt, QPoint, QRect, QThread
from PyQt5.QtGui import (QPainter, QColor, QPen, QFont,
                         QLinearGradient, QBrush, QPolygon, QImage)

# ── 기본 상수 ──────────────────────────────────────────────────────────────────
SAMPLE_RATE  = 16000
FFT_SIZE     = 1024
BUF_SAMPLES  = 16           # ISO 펌웨어 버퍼 크기 (1ms @ 16kHz)
USB_READ     = BUF_SAMPLES * 5 * 2   # 160 bytes (5ch × 2 bytes × 16 samples)

# ── 마이크 배열 기하 ────────────────────────────────────────────────────────────
# 좌표 단위: 빵판 1칸 = 2.54 mm
PITCH         = 0.00254
MIC_POSITIONS = np.array([
    [ -15,  -16],  # Mic1  (-38.10, -40.64 mm)  Group A Left
    [ -15,  +16],  # Mic2  (-38.10, +40.64 mm)  Group A Right
    [   0,  +16],  # Mic3  (  0.00, +40.64 mm)  Group B Left   ← 기판1 중앙 원점
    [ +14,  +16],  # Mic4  (+35.56, +40.64 mm)  Group B Right
    [ +67,  +16],  # Mic5  (+170.18,+40.64 mm)  Group C Left
], dtype=float) * PITCH

# MUSIC으로 전환했으므로 SRP 쌍은 단거리(3쌍)만 유지
# Mic5 위치(+67 홀, 170mm): MUSIC 어퍼처 208mm (Mic2–Mic5)
SRP_PAIRS = [(1, 2), (1, 3), (2, 3), (3, 4)]

SOUND_SPEED = 343.0

# 최대 수평 베이스라인 기준으로 MAX_LAG / ANGLE_LIMIT 계산
_SRP_MAX_DX = max(
    abs(float(MIC_POSITIONS[j, 0] - MIC_POSITIONS[i, 0]))
    for i, j in SRP_PAIRS
)   # Mic2–Mic4 = 73.66 mm
MAX_LAG     = int(math.ceil(_SRP_MAX_DX / SOUND_SPEED * SAMPLE_RATE))  # ≈ 11

# 물리적 탐지각 한계
# τ_max = Δx_max/c × fs  → ±90° 이론 최대
# MAX_LAG - 1 샘플 마진 적용 시의 최대 각도
_TAU_MAX_F  = _SRP_MAX_DX * SAMPLE_RATE / SOUND_SPEED
ANGLE_LIMIT = math.degrees(math.asin(min(1.0, (MAX_LAG - 1) / _TAU_MAX_F)))

GCC_WIN     = 512    # GCC 창 크기 (32 ms @ 16kHz) — 고속 물체 추적용
GCC_HOP     = 2      # 매 2 패킷(2 ms)마다 GCC 계산 → 500 Hz 업데이트
MAX_TRACKS  = 1      # 동시 추적 음원 수

# 주파수 마스크: 절대 하한/상한 + 쌍별 aliasing 상한 적용
# 짧은 쌍(38mm): 300~4000Hz (aliasing 없음)
# Mic5 쌍(224mm): SRP에서는 제외, MUSIC에서만 사용
SRP_F_LO = 300.0   # Hz — 절대 하한
SRP_F_HI = 4000.0  # Hz — 절대 상한 (짧은 쌍 기준)

# ── MUSIC 파라미터 ─────────────────────────────────────────────────────────────
# Mic2, Mic3, Mic4, Mic5 (인덱스 1-4): 모두 Y=+40.64mm, 어퍼처 208mm
# Mic1(인덱스 0)은 Y=-40.64mm로 다른 행이라 수평 1D DoA에서 제외
MUSIC_MICS      = [1, 2, 3, 4]  # Mic2, Mic3, Mic4, Mic5
MUSIC_N_SRC     = 1             # 동시 음원 수 K (잡음 부공간 = M-K)
MUSIC_F_LO      = 300.0         # Hz — 하한
MUSIC_F_HI      = 4000.0        # Hz — 상한
MUSIC_COV_ALPHA = 0.85          # EMA 감쇠 (τ ≈ 13ms @ 500Hz 업데이트)

HIST_BINS        = 181    # SRP 히스토그램: 1° 빈, -90°~+90°
HIST_DECAY       = 0.997  # 느린 감쇠 (~333ms) — 파란 히트맵 표시용
HIST_DECAY_FAST  = 0.980  # 빠른 감쇠 (~50ms)  — 바늘 위치 결정용
ENERGY_GATE      = 6.0    # RMS < 이 값이면 SRP 업데이트 스킵
BRIGHTNESS_REF   = 15.0   # 히트맵 밝기 tanh 기준치 (조용=어둡, 큰소리=밝음)
NEEDLE_SNR       = 1.5    # 바늘 표시 최소 SNR (peak / mean)


NEEDLE_COLOR = QColor(0, 229, 255)   # 시안 — plasma 팔레트에 없는 색

# ── SRP-PHAT 사전 계산 ─────────────────────────────────────────────────────────
# 쌍별 주파수 상한: f_hi_k = min(c/(2·Δx_k) · ALIASING_MARGIN, Nyquist)
#   - 짧은 베이스라인 쌍(M2-M3, M3-M4)은 ~4kHz까지 사용 가능 → GCC 대역폭 대폭 증가
#   - 긴 베이스라인 쌍(M2-M4)은 aliasing 한계(2328Hz) 근처까지만 사용
#
# 대역폭 확장 효과:
#   - PHAT GCC 시간분해능 Δτ ≈ 1/B. B가 넓을수록 TDOA 피크 선명
#   - 기존 B=1600Hz → Δτ≈10samp(너무 넓음). 개선 후 B≈3900Hz → Δτ≈4samp
_SRP_N_FFT  = 1 << int(math.ceil(math.log2(2 * GCC_WIN - 1)))   # 1024 @ GCC_WIN=512
_SRP_FREQS  = np.fft.rfftfreq(_SRP_N_FFT, d=1.0 / SAMPLE_RATE)
_SRP_ANGLES = np.arange(-90, 91, 1.0)                            # (181,) −90°…+90°

_SRP_PHASES_LIST:      list = []
_SRP_DX_LIST:          list = []   # 각 쌍의 X방향 베이스라인 (m)
_SRP_FMASK_LIST:       list = []   # 쌍별 활성 주파수 마스크
_SRP_F_HI_LIST:        list = []   # 쌍별 상한

for _pi, _pj in SRP_PAIRS:
    _dx      = float(MIC_POSITIONS[_pj, 0] - MIC_POSITIONS[_pi, 0])
    _f_alias = SOUND_SPEED / (2.0 * abs(_dx))
    _f_hi_k  = min(_f_alias * 0.95, SRP_F_HI)   # aliasing 상한 또는 절대 상한 중 작은 값
    _mask_k  = (_SRP_FREQS >= SRP_F_LO) & (_SRP_FREQS <= _f_hi_k)
    _f_m_k   = _SRP_FREQS[_mask_k]
    _taus    = (_dx / SOUND_SPEED) * np.sin(np.radians(_SRP_ANGLES))
    _SRP_FMASK_LIST.append(_mask_k)
    _SRP_F_HI_LIST.append(_f_hi_k)
    _SRP_PHASES_LIST.append(
        np.exp(2j * np.pi * _taus[:, np.newaxis] * _f_m_k[np.newaxis, :])
    )
    _SRP_DX_LIST.append(_dx)

# 디스플레이용 통합 주파수 축 (모든 쌍의 union)
_SRP_MASK = np.zeros(len(_SRP_FREQS), dtype=bool)
for _m in _SRP_FMASK_LIST:
    _SRP_MASK |= _m
_SRP_F_M = _SRP_FREQS[_SRP_MASK]   # 표시용 주파수 빈

# 각 쌍의 활성 주파수가 디스플레이(_SRP_F_M) 배열의 어느 행인지 (submask)
_SRP_PAIR_SUBMASK_LIST: list = [_mask_k[_SRP_MASK] for _mask_k in _SRP_FMASK_LIST]

# ── MUSIC 사전 계산 ────────────────────────────────────────────────────────────
_MU_FMASK  = (_SRP_FREQS >= MUSIC_F_LO) & (_SRP_FREQS <= MUSIC_F_HI)
_MU_FVEC   = _SRP_FREQS[_MU_FMASK]                      # (N_F,)
_MU_NF     = int(_MU_FMASK.sum())
_MU_M      = len(MUSIC_MICS)
_MU_X      = np.array([MIC_POSITIONS[m, 0] for m in MUSIC_MICS])  # (M,) 단위: m

# 조향벡터 배치: _MU_A[f, m, θ] = exp(j·2π·f·x_m·sin(θ)/c)
# shape: (N_F, M, 181)
_MU_A = np.exp(
    2j * np.pi
    * _MU_FVEC[:, np.newaxis, np.newaxis]                 # (N_F, 1, 1)
    * (_MU_X[np.newaxis, :, np.newaxis] / SOUND_SPEED)    # (1, M, 1)
    * np.sin(np.radians(_SRP_ANGLES))[np.newaxis, np.newaxis, :]  # (1, 1, 181)
)

# ── USB 연결 ──────────────────────────────────────────────────────────────────
dev = usb.core.find(idVendor=0xCafe, idProduct=0x4020)
if dev is None:
    print("USB 장치 없음"); sys.exit(1)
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


# ── SRP-PHAT 코어 ─────────────────────────────────────────────────────────────

def _srp_phat_scan_multi(mics: list) -> np.ndarray:
    """멀티페어 SRP-PHAT: SRP_PAIRS 모든 쌍의 합산.

    srp(θ) = Σ_k Re{ Σ_ω  G_PHAT_k(ω) · e^(j·2π·f·τ_k(θ)) }

    - τ_k(θ) = Δx_k · sin(θ) / c  (쌍별 X방향 베이스라인)
    - 쌍별 _SRP_PHASES_LIST[k] 사전 계산 행렬 사용
    - mics: 4채널 신호 리스트 [mic1, mic2, mic3, mic4]
    """
    srp = np.zeros(HIST_BINS)
    for k, (i, j) in enumerate(SRP_PAIRS):
        x1 = mics[i] - float(np.mean(mics[i]))
        x2 = mics[j] - float(np.mean(mics[j]))
        X1 = np.fft.rfft(x1, n=_SRP_N_FFT)
        X2 = np.fft.rfft(x2, n=_SRP_N_FFT)
        G  = X1 * np.conj(X2)
        G /= (np.abs(G) + 1e-8)
        G_m = G[_SRP_FMASK_LIST[k]]           # 쌍별 활성 주파수만 선택
        srp += np.real(_SRP_PHASES_LIST[k] @ G_m)
    return srp


def _find_peaks_srp(srp: np.ndarray, n_peaks: int = 1, min_sep: int = 15) -> list:
    """SRP 배열(181개 빈)에서 상위 n_peaks 피크.

    포물선 보간으로 서브도(sub-degree) 정밀도의 각도를 반환한다.
    반환: [(bin_frac, height), ...]   bin_frac 0=−90°, 90=0°, 180=+90°
    """
    work = srp.copy()
    out  = []
    for _ in range(n_peaks):
        i = int(np.argmax(work))
        h = float(work[i])
        if h <= 0:
            break
        # 포물선 보간
        frac = 0.0
        if 0 < i < len(work) - 1:
            a, b, c = float(srp[i-1]), float(srp[i]), float(srp[i+1])
            denom = a - 2*b + c
            if abs(denom) > 1e-10:
                frac = float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))
        out.append((i + frac, h))
        work[max(0, i - min_sep): min(len(work), i + min_sep + 1)] = -np.inf
    return out


def _bin_to_angle(bin_frac: float) -> float:
    """SRP 빈 인덱스(실수) → 각도(도)."""
    return bin_frac - 90.0


def music_broadband(R: np.ndarray) -> np.ndarray:
    """광대역 비간섭 MUSIC 의사스펙트럼.

    Parameters
    ----------
    R : (N_F, M, M) complex128
        주파수별 EMA 공분산 행렬.

    Returns
    -------
    (181,) float64
        각도 빈 −90°…+90° 에 대한 MUSIC 의사스펙트럼.
        값이 클수록 해당 방향에 음원이 있을 가능성이 높음.
    """
    K = MUSIC_N_SRC
    # 배치 고유값 분해: np.linalg.eigh는 Hermitian 행렬 전용, 오름차순 반환
    _, V = np.linalg.eigh(R)                            # V: (N_F, M, M)
    E_N  = V[:, :, :_MU_M - K]                          # 잡음 부공간 (N_F, M, M-K)
    # E_N^H @ a: (N_F, M-K, M) @ (N_F, M, 181) → (N_F, M-K, 181)
    EN_H = np.conj(E_N).transpose(0, 2, 1)              # (N_F, M-K, M)
    proj = EN_H @ _MU_A                                  # (N_F, M-K, 181)
    denom = np.sum(np.abs(proj) ** 2, axis=1)            # (N_F, 181)
    return (1.0 / (denom + 1e-10)).sum(axis=0)           # (181,)


def _srp_joint_scan_multi(mics: list):
    """멀티페어 주파수-각도 공동 coherence 맵 + SRP 합산.

    joint[k, i] = Σ_pairs Re{ G_PHAT_p(f_k) · e^(j·2π·f_k·τ_p(θ_i)) }

    SOURCE 방향 θ_d에서 소리가 오면 열 i=θ_d 전체가 밝아짐.
    srp_sum = Σ_k joint[:, i]

    반환
    ----
    joint   : (n_active, 181) float32
    srp_sum : (181,) float32
    """
    n_freq = len(_SRP_F_M)
    joint  = np.zeros((n_freq, HIST_BINS), dtype=np.float32)
    for k, (i, j) in enumerate(SRP_PAIRS):
        x1 = mics[i] - float(np.mean(mics[i]))
        x2 = mics[j] - float(np.mean(mics[j]))
        X1 = np.fft.rfft(x1, n=_SRP_N_FFT)
        X2 = np.fft.rfft(x2, n=_SRP_N_FFT)
        G  = X1 * np.conj(X2)
        G /= (np.abs(G) + 1e-8)
        G_m = G[_SRP_FMASK_LIST[k]]                               # (n_active_k,)
        sm  = _SRP_PAIR_SUBMASK_LIST[k]
        joint[sm] += np.real(G_m[:, np.newaxis] * _SRP_PHASES_LIST[k].T).astype(np.float32)
    srp_sum = joint.sum(axis=0)                                   # (181,)
    return joint, srp_sum




def _plasma(v: np.ndarray) -> np.ndarray:
    """v: (H,W) float [0,1] → (H,W,3) uint8   근사 plasma 컬러맵."""
    r = np.clip(1.60 * v + 0.10, 0, 1)
    g = np.clip(2.00 * v - 1.00, 0, 1)
    b = np.clip(-2.0 * v + 0.80, 0, 0.8)
    return (np.stack([r, g, b], axis=2) * 255).astype(np.uint8)


# ── SpectrumWidget ─────────────────────────────────────────────────────────────
# 실시간 막대형 스펙트럼 — 두 채널 정상 동작 확인용

class SpectrumWidget(QWidget):
    def __init__(self, label: str):
        super().__init__()
        self.label = label
        self.setMinimumSize(900, 120)

        self.freqs      = np.fft.rfftfreq(FFT_SIZE, d=1.0 / SAMPLE_RATE)
        self.n_bins     = len(self.freqs)
        self.mag_db     = np.full(self.n_bins, -90.0)
        self.peak_db    = np.full(self.n_bins, -90.0)
        self.peak_decay = 0.5
        self.ring       = np.zeros(FFT_SIZE, dtype=np.float32)
        self.window     = np.hanning(FFT_SIZE).astype(np.float32)

    def push_samples(self, samples: np.ndarray):
        n = min(len(samples), FFT_SIZE)
        if n == 0:
            return
        self.ring = np.roll(self.ring, -n)
        self.ring[-n:] = samples[-n:]
        fft_out  = np.abs(np.fft.rfft(self.ring * self.window)) / FFT_SIZE
        new_db   = 20.0 * np.log10(np.maximum(fft_out, 1e-6) / 32768.0)
        mask = new_db > self.mag_db
        self.mag_db  = np.where(mask,
                                0.6 * new_db + 0.4 * self.mag_db,
                                0.15 * new_db + 0.85 * self.mag_db)
        self.peak_db = np.maximum(self.peak_db - self.peak_decay, self.mag_db)

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            self._paint(p)
        finally:
            p.end()

    def _paint(self, p):
        p.setRenderHint(QPainter.Antialiasing, False)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(18, 18, 28))

        mx, my, mb = 46, 14, 22
        pw = w - mx - 8
        ph = h - my - mb
        db_min, db_max = -90.0, 0.0

        p.setFont(QFont("Monospace", 8))
        for db in range(0, -100, -20):
            y = my + int((db_max - db) / (db_max - db_min) * ph)
            p.setPen(QPen(QColor(50, 50, 70), 1))
            p.drawLine(mx, y, mx + pw, y)
            p.setPen(QPen(QColor(130, 130, 150), 1))
            p.drawText(2, y + 4, f"{db:3d}")

        for freq in (500, 1000, 2000, 4000, 8000, 16000):
            if freq >= SAMPLE_RATE // 2:
                break
            x = mx + int(freq / (SAMPLE_RATE / 2) * pw)
            p.setPen(QPen(QColor(50, 50, 70), 1))
            p.drawLine(x, my, x, my + ph)
            lbl = f"{freq//1000}k" if freq >= 1000 else str(freq)
            p.setPen(QPen(QColor(130, 130, 150), 1))
            p.drawText(x - 10, h - 5, lbl)

        grad = QLinearGradient(0, my, 0, my + ph)
        grad.setColorAt(0.0, QColor(0, 220, 180))
        grad.setColorAt(1.0, QColor(0, 80, 200))
        p.setBrush(QBrush(grad))
        p.setPen(Qt.NoPen)
        bin_w = max(1, pw // self.n_bins)
        for i in range(self.n_bins):
            x     = mx + int(i / self.n_bins * pw)
            db    = float(np.clip(self.mag_db[i], db_min, db_max))
            bar_h = int((db_max - db) / (db_max - db_min) * ph)
            p.drawRect(x, my + ph - bar_h, bin_w - 1, bar_h)

        p.setPen(QPen(QColor(255, 80, 80), 1))
        for i in range(self.n_bins - 1):
            x1 = mx + int(i / self.n_bins * pw)
            x2 = mx + int((i + 1) / self.n_bins * pw)
            y1 = my + int((db_max - float(np.clip(self.peak_db[i],   db_min, db_max))) / (db_max - db_min) * ph)
            y2 = my + int((db_max - float(np.clip(self.peak_db[i+1], db_min, db_max))) / (db_max - db_min) * ph)
            p.drawLine(x1, y1, x2, y2)

        p.setPen(QPen(QColor(200, 200, 210), 1))
        p.drawText(mx + 6, my + 12, f"{self.label}  Peak: {float(np.max(self.mag_db)):.1f} dBFS")


# ── WaveformWidget ─────────────────────────────────────────────────────────────

WAVE_DISP    = int(SAMPLE_RATE * 0.05)
WAVE_BUF     = WAVE_DISP * 4
WAVE_HOLDOFF = int(SAMPLE_RATE * 0.20)


class WaveformWidget(QWidget):
    def __init__(self, label: str):
        super().__init__()
        self.label    = label
        self.setMinimumSize(440, 130)
        self.ring     = np.zeros(WAVE_BUF, dtype=np.float32)
        self.snapshot = np.zeros(WAVE_DISP, dtype=np.float32)
        self._holdoff = 0

        self.bg     = QColor(18, 18, 28)
        self.grid_c = QColor(50, 50, 70)
        self.wave_c = QColor(0, 220, 180)
        self.zero_c = QColor(80, 80, 100)
        self.trig_c = QColor(255, 200, 0)

    def push_samples(self, samples: np.ndarray):
        n = len(samples)
        if n == 0:
            return
        self.ring = np.roll(self.ring, -n)
        self.ring[-n:] = samples

        self._holdoff -= n
        if self._holdoff > 0:
            return

        search    = self.ring[-(WAVE_DISP * 2):-WAVE_DISP]
        threshold = max(float(np.std(self.ring)) * 0.15, 30.0)
        trig_idx  = None
        for i in range(1, len(search)):
            if search[i - 1] < -threshold and search[i] >= -threshold:
                trig_idx = i
                break

        if trig_idx is not None:
            start = len(self.ring) - (WAVE_DISP * 2) + trig_idx
            end   = start + WAVE_DISP
            if end <= len(self.ring):
                self.snapshot = self.ring[start:end].copy()
                self._holdoff = WAVE_HOLDOFF
        else:
            self.snapshot = self.ring[-WAVE_DISP:].copy()
            self._holdoff = WAVE_HOLDOFF

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            self._paint(p)
        finally:
            p.end()

    def _paint(self, p):
        p.setRenderHint(QPainter.Antialiasing, False)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, self.bg)

        mx, my, mb = 46, 6, 18
        pw = w - mx - 4
        ph = h - my - mb
        amp_max = 32768.0
        disp_ms = WAVE_DISP * 1000 // SAMPLE_RATE

        p.setFont(QFont("Monospace", 7))
        for val, lbl in [(32768, "+32k"), (0, "   0"), (-32768, "-32k")]:
            y = my + int((1.0 - (val + amp_max) / (2 * amp_max)) * ph)
            p.setPen(QPen(self.zero_c if val == 0 else self.grid_c, 1))
            p.drawLine(mx, y, mx + pw, y)
            p.setPen(QPen(QColor(160, 160, 180), 1))
            p.drawText(2, y + 4, lbl)

        for i in range(5):
            ms = i * disp_ms // 4
            x  = mx + int(i / 4 * pw)
            p.setPen(QPen(self.grid_c, 1))
            p.drawLine(x, my, x, my + ph)
            p.setPen(QPen(QColor(160, 160, 180), 1))
            p.drawText(x - 6, h - 2, f"{ms}ms")

        p.setPen(QPen(self.trig_c, 1, Qt.DashLine))
        p.drawLine(mx, my + ph // 2, mx + 10, my + ph // 2)

        n = len(self.snapshot)
        if n == 0:
            return
        p.setPen(QPen(self.wave_c, 1))
        prev_x = prev_y = None
        step = max(1, n // pw)
        for i in range(0, n, step):
            x = mx + int(i / n * pw)
            y = my + int((1.0 - (float(self.snapshot[i]) + amp_max) / (2 * amp_max)) * ph)
            y = max(my, min(my + ph, y))
            if prev_x is not None:
                p.drawLine(prev_x, prev_y, x, y)
            prev_x, prev_y = x, y

        rms = float(np.sqrt(np.mean(self.snapshot ** 2)))
        db  = 20 * np.log10(max(rms, 1) / 32768.0)
        p.setPen(QPen(QColor(255, 255, 100), 1))
        p.setFont(QFont("Monospace", 8))
        p.drawText(mx + 4, my + 11, f"{self.label}  {rms:.0f} / {db:.1f}dBFS")


# ── JointMapWidget ─────────────────────────────────────────────────────────────

class JointMapWidget(QWidget):
    """
    주파수-각도 공동 coherence 히트맵.

    X축: 각도 −81° ~ +81°  (181 빈)
    Y축: 주파수 (쌍별 λ/8 하한) ~ (쌍별 앨리어싱 상한)
    색상: joint[k,i] = Re{ G_PHAT(f_k) · e^(j·2π·f_k·τ(θ_i)) }

    음원이 θ_d 방향에 있으면 해당 열(角度 column)이 전체 주파수에 걸쳐 밝아짐.
    노란 수직선: SRP 누적 피크 → 추정 음원 방향.
    """

    def __init__(self):
        super().__init__()
        self.setMinimumSize(900, 230)

        self._rings   = [np.zeros(GCC_WIN, dtype=np.float32) for _ in range(5)]
        self._filled  = 0
        self._hop_ctr = 0

        n_freq = len(_SRP_F_M)
        self._joint_acc = np.zeros((n_freq, HIST_BINS), dtype=np.float32)
        self._srp_acc   = np.zeros(HIST_BINS, dtype=np.float32)

        # MUSIC 상태: 주파수별 EMA 공분산 행렬 (N_F, M, M)
        self._R_music  = (np.eye(_MU_M, dtype=np.complex128)[np.newaxis]
                          .repeat(_MU_NF, axis=0) * 1e-6)
        self._music_acc = np.zeros(HIST_BINS, dtype=np.float64)

        self._needle_deg    = 0.0
        self._needle_active = False
        self._rms_ema: float = 0.0

    def push_samples(self, mics: tuple):
        """mics: (mic1, mic2, mic3, mic4, mic5) 채널별 샘플 배열."""
        n = len(mics[0])
        if n == 0:
            return

        for ch in range(5):
            self._rings[ch] = np.roll(self._rings[ch], -n)
            self._rings[ch][-n:] = mics[ch]
        self._filled = min(self._filled + n, GCC_WIN)

        if self._filled < GCC_WIN:
            return

        # 감쇠 (매 패킷)
        self._joint_acc *= HIST_DECAY
        self._srp_acc   *= HIST_DECAY
        self._music_acc *= HIST_DECAY   # 에너지 없을 때도 이전 방향 서서히 잊음

        # 계산 주기 제어
        self._hop_ctr += 1
        if self._hop_ctr < GCC_HOP:
            return
        self._hop_ctr = 0

        # 에너지 게이팅 (5채널 평균 RMS)
        rms = math.sqrt(
            float(np.mean(sum(self._rings[ch]**2 for ch in range(5)))) / 5
        )
        self._rms_ema = 0.9 * self._rms_ema + 0.1 * rms   # τ ≈ 40ms

        if rms >= ENERGY_GATE:
            joint, srp = _srp_joint_scan_multi(self._rings)
            self._joint_acc += np.maximum(0.0, joint)
            self._srp_acc   += np.maximum(0.0, srp)

            # MUSIC 공분산 EMA 갱신
            X_all = np.array([
                np.fft.rfft(self._rings[i] - float(np.mean(self._rings[i])),
                            n=_SRP_N_FFT)
                for i in MUSIC_MICS
            ])                                               # (M, N_FFT//2+1)
            Xf = X_all[:, _MU_FMASK].T                      # (N_F, M)
            dR = Xf[:, :, np.newaxis] * np.conj(Xf[:, np.newaxis, :])  # (N_F, M, M)
            self._R_music = (MUSIC_COV_ALPHA * self._R_music
                             + (1.0 - MUSIC_COV_ALPHA) * dR)

            # MUSIC 의사스펙트럼: max로 정규화 후 누적 (스케일 불변)
            music_spec = music_broadband(self._R_music)
            spec_max = float(music_spec.max())
            if spec_max > 1e-10:
                music_spec /= spec_max   # [0, 1] 정규화
            self._music_acc += music_spec  # 감쇠는 위 HIST_DECAY에서 처리

        # 바늘: MUSIC 누적 피크
        peaks = _find_peaks_srp(self._music_acc, n_peaks=1)
        if peaks:
            b, h = peaks[0]
            snr = h / (float(np.mean(self._music_acc)) + 1e-8)
            if snr >= NEEDLE_SNR:
                self._needle_deg    = _bin_to_angle(b)
                self._needle_active = True
                return
        self._needle_active = False

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            self._paint(p)
        finally:
            p.end()

    def _paint(self, p):
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(18, 18, 28))

        ML, MR, MT, MB = 46, 8, 20, 28   # 여백: 왼(주파수 레이블), 오, 위, 아래(각도 레이블)
        mw = w - ML - MR
        mh = h - MT - MB
        if mw < 20 or mh < 20:
            return
        f_lo = float(_SRP_F_M[0])
        f_hi = float(_SRP_F_M[-1])

        # ── 히트맵 이미지 생성 ──
        vmax = float(self._joint_acc.max())
        if vmax > 1e-8:
            norm = (self._joint_acc / vmax).astype(np.float32)
        else:
            norm = self._joint_acc

        # 신호 에너지에 따라 밝기 조절: 조용할 때 → 검정, 클 때 → 최대 밝기
        energy_gain = float(np.clip(math.tanh(self._rms_ema / BRIGHTNESS_REF), 0.0, 1.0))
        norm = (norm * energy_gain).astype(np.float32)

        # 탐지각 한계 밖은 어둡게
        lim_lo = int(np.clip(90 - ANGLE_LIMIT, 0, 180))
        lim_hi = int(np.clip(90 + ANGLE_LIMIT, 0, 180))
        mask_cols = np.zeros(HIST_BINS, dtype=np.float32)
        mask_cols[lim_lo:lim_hi + 1] = 1.0
        norm *= mask_cols[np.newaxis, :]   # 한계 밖 = 0

        # 주파수 축 뒤집기 (낮은 주파수 → 아래)
        rgb = _plasma(np.flipud(norm))                    # (n_freq, 181, 3) uint8
        rgb = np.ascontiguousarray(rgb)
        n_freq_img, n_ang_img = rgb.shape[:2]
        qimg = QImage(rgb.tobytes(), n_ang_img, n_freq_img,
                      n_ang_img * 3, QImage.Format_RGB888)
        p.drawImage(QRect(ML, MT, mw, mh), qimg)

        # ── 격자 & 각도 축 ──
        p.setFont(QFont("Monospace", 8))
        for deg in (-60, -45, -30, 0, 30, 45, 60):
            fx  = (deg + 90) / 180.0
            x   = int(ML + fx * mw)
            alpha = 180 if deg == 0 else 80
            p.setPen(QPen(QColor(120, 120, 160, alpha), 1,
                          Qt.SolidLine if deg == 0 else Qt.DashLine))
            p.drawLine(x, MT, x, MT + mh)
            p.setPen(QPen(QColor(160, 160, 190), 1))
            lbl = f"{deg:+d}°" if deg != 0 else "0°"
            fm = p.fontMetrics()
            p.drawText(x - fm.horizontalAdvance(lbl) // 2, MT + mh + 14, lbl)

        # ── 주파수 축 ──
        for freq in (200, 400, 700, 1000, 1400, 1700):
            if freq < _SRP_F_M[0] or freq > _SRP_F_M[-1]:
                continue
            idx  = int(np.searchsorted(_SRP_F_M, freq))
            frac = 1.0 - idx / len(_SRP_F_M)          # 뒤집혀 있으므로
            y    = int(MT + frac * mh)
            p.setPen(QPen(QColor(80, 80, 110, 120), 1, Qt.DashLine))
            p.drawLine(ML, y, ML + mw, y)
            p.setPen(QPen(QColor(140, 140, 170), 1))
            lbl = f"{freq//1000:.0f}k" if freq >= 1000 else str(freq)
            p.drawText(2, y + 4, lbl)

        # ── 등위상선 (iso-phase contours) ──
        # φ(f, θ) = 2π·f·Δx_max·sin(θ)/c = 상수  (최대 베이스라인 기준)
        # → f = φ·c / (2π·Δx_max·sin(θ))  ≡ k / sin(θ),  k = φ·c/(2π·Δx_max)
        iso_contours = [
            (math.pi / 4,  QColor(80,  180, 255, 100), "π/4"),
            (math.pi / 2,  QColor(80,  230, 255, 140), "π/2"),
            (3*math.pi/4,  QColor(130, 255, 190, 160), "3π/4"),
            (math.pi,      QColor(255, 100,  40, 200), "π(alias)"),
        ]
        p.setFont(QFont("Monospace", 7))
        for phi, iso_color, iso_lbl in iso_contours:
            k = phi * SOUND_SPEED / (2.0 * math.pi * _SRP_MAX_DX)
            style = Qt.DashLine if phi < math.pi else Qt.SolidLine
            pts_pos: list[tuple[int, int]] = []
            pts_neg: list[tuple[int, int]] = []
            for th_deg in np.arange(0.5, 82.0, 0.3):
                sin_t = math.sin(math.radians(th_deg))
                f_iso = k / sin_t
                if f_iso > f_hi:
                    continue
                if f_iso < f_lo:
                    break
                x_r = int(ML + ( th_deg + 90) / 180.0 * mw)
                x_l = int(ML + (-th_deg + 90) / 180.0 * mw)
                fy  = 1.0 - (f_iso - f_lo) / (f_hi - f_lo)
                y   = int(MT + fy * mh)
                pts_pos.append((x_r, y))
                pts_neg.append((x_l, y))
            if not pts_pos:
                continue
            pen = QPen(iso_color, 1, style)
            p.setPen(pen)
            for pts in (pts_pos, pts_neg):
                for i in range(len(pts) - 1):
                    p.drawLine(pts[i][0], pts[i][1], pts[i+1][0], pts[i+1][1])
            # 오른쪽 끝 라벨 (가장 작은 θ 지점 — y 최소)
            lx, ly = pts_pos[0]
            p.setPen(QPen(iso_color, 1))
            p.drawText(lx + 2, max(MT + 9, ly - 2), iso_lbl)

        # ── 탐지각 한계 수직선 ──
        for lim in (ANGLE_LIMIT, -ANGLE_LIMIT):
            fx = (lim + 90) / 180.0
            x  = int(ML + fx * mw)
            p.setPen(QPen(QColor(255, 120, 30, 160), 1, Qt.DashLine))
            p.drawLine(x, MT, x, MT + mh)

        # ── 테두리 ──
        p.setPen(QPen(QColor(70, 70, 100), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(ML, MT, mw, mh)

        # ── 바늘 등위상 곡선 + 각도 숫자 ──
        # f_ref = 기하평균 주파수를 앵커로 사용
        # f(θ) = f_ref·sin(θ₀)/sin(θ)   — θ₀ 에서 f_ref 를 통과하는 등위상선
        if self._needle_active and abs(self._needle_deg) >= 1.0:
            theta_0 = self._needle_deg
            f_ref   = math.sqrt(f_lo * f_hi)
            k_n     = f_ref * math.sin(math.radians(theta_0))
            sign    = 1 if theta_0 > 0 else -1
            needle_pts: list[tuple[int, int]] = []
            for th_deg in np.arange(sign * 0.3, sign * 82.0, sign * 0.3):
                sin_t = math.sin(math.radians(th_deg))
                if abs(sin_t) < 1e-9:
                    continue
                f_iso = k_n / sin_t
                if f_iso > f_hi:
                    continue
                if f_iso < f_lo:
                    break
                xp = int(ML + (th_deg + 90) / 180.0 * mw)
                yp = int(MT + (1.0 - (f_iso - f_lo) / (f_hi - f_lo)) * mh)
                needle_pts.append((xp, yp))
            p.setPen(QPen(NEEDLE_COLOR, 3))
            for i in range(len(needle_pts) - 1):
                p.drawLine(needle_pts[i][0], needle_pts[i][1],
                           needle_pts[i+1][0], needle_pts[i+1][1])
            # 앵커점 (θ₀, f_ref) 에 작은 원 표시
            ax  = int(ML + (theta_0 + 90) / 180.0 * mw)
            ay  = int(MT + (1.0 - (f_ref - f_lo) / (f_hi - f_lo)) * mh)
            p.setBrush(NEEDLE_COLOR)
            p.setPen(Qt.NoPen)
            p.drawEllipse(ax - 4, ay - 4, 8, 8)
            p.setBrush(Qt.NoBrush)
            # 각도 라벨
            s  = f"{theta_0:+.1f}°"
            p.setFont(QFont("Monospace", 15, QFont.Bold))
            p.setPen(QPen(NEEDLE_COLOR, 1))
            fm = p.fontMetrics()
            lx = int(np.clip(ax - fm.horizontalAdvance(s) // 2,
                             ML, ML + mw - fm.horizontalAdvance(s)))
            p.drawText(lx, MT + 16, s)

        # ── 레이블 ──
        p.setFont(QFont("Monospace", 8))
        p.setPen(QPen(QColor(110, 110, 150), 1))
        _dx_str  = "/".join(f"{dx*1000:.0f}" for dx in _SRP_DX_LIST)
        _fhi_str = "/".join(f"{fh:.0f}" for fh in _SRP_F_HI_LIST)
        _flo_str = "/".join(f"{float(_SRP_FREQS[m][0]):.0f}" if m.any() else "—"
                            for m in _SRP_FMASK_LIST)
        info = (f"Freq-Angle Coherence  |  [{_flo_str}]–[{_fhi_str}] Hz  |  "
                f"lim=±{ANGLE_LIMIT:.0f}°  snr≥{NEEDLE_SNR}  Δx=[{_dx_str}]mm")
        fm2 = p.fontMetrics()
        p.drawText(w // 2 - fm2.horizontalAdvance(info) // 2, h - 6, info)

        p.setPen(QPen(QColor(0, 180, 140), 1))
        p.drawText(ML + 4, MT + mh - 4, "← Mic2")
        p.setPen(QPen(QColor(180, 100, 220), 1))
        p.drawText(ML + mw - 55, MT + mh - 4, "Mic4 →")


# ── AngleTimeWidget ────────────────────────────────────────────────────────────
# 각도×시간 워터폴: X=시간(좌→우), Y=각도(−ANGLE_LIMIT~+ANGLE_LIMIT), 색=SRP

_ATW_NCOLS = 300   # 컬럼 수 — SpectrogramWidget 과 동일 → 3초 이력
_ATW_HOP   = 10    # push_samples 10회마다 컬럼 추가


class AngleTimeWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(900, 100)
        self._buf          = np.zeros((HIST_BINS, _ATW_NCOLS), dtype=np.float32)
        self._ctr          = 0
        self._needle_deg   = 0.0
        self._needle_active= False
        # MUSIC 공분산 (JointMapWidget과 독립 유지)
        self._R_atw = (np.eye(_MU_M, dtype=np.complex128)[np.newaxis]
                       .repeat(_MU_NF, axis=0) * 1e-6)

    # JointMapWidget 이 계산한 바늘 위치를 update_frame 에서 동기화
    def set_needle(self, deg: float, active: bool):
        self._needle_deg    = deg
        self._needle_active = active

    def push_samples(self, mics: tuple):
        """mics: (mic1, mic2, mic3, mic4, mic5) 채널별 샘플 배열."""
        self._ctr += 1
        if self._ctr < _ATW_HOP:
            return
        self._ctr = 0
        # MUSIC 공분산 갱신
        X_all = np.array([
            np.fft.rfft(mics[i] - float(np.mean(mics[i])), n=_SRP_N_FFT)
            for i in MUSIC_MICS
        ])
        Xf = X_all[:, _MU_FMASK].T
        dR = Xf[:, :, np.newaxis] * np.conj(Xf[:, np.newaxis, :])
        self._R_atw = MUSIC_COV_ALPHA * self._R_atw + (1.0 - MUSIC_COV_ALPHA) * dR
        spec = music_broadband(self._R_atw)
        spec_max = float(spec.max())
        if spec_max > 1e-10:
            spec /= spec_max  # [0, 1] 정규화
        self._buf = np.roll(self._buf, -1, axis=1)
        self._buf[:, -1] = spec.astype(np.float32)

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            self._paint(p)
        finally:
            p.end()

    def _paint(self, p):
        p.setRenderHint(QPainter.Antialiasing, False)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(18, 18, 28))

        ML, MR, MT, MB = 46, 8, 4, 20
        mw = w - ML - MR
        mh = h - MT - MB
        if mw < 20 or mh < 20:
            return

        # ── 히트맵 ──
        vmax = float(self._buf.max())
        norm = (self._buf / vmax).astype(np.float32) if vmax > 1e-8 else self._buf
        # HIST_BINS 행을 Y=각도 기준으로 배치: 행 0 = -90°(아래), 행 180 = +90°(위)
        rgb  = _plasma(np.flipud(norm))   # 낮은 각도 → 아래
        rgb  = np.ascontiguousarray(rgb)
        nr, nc = rgb.shape[:2]
        qimg = QImage(rgb.tobytes(), nc, nr, nc * 3, QImage.Format_RGB888)
        p.drawImage(QRect(ML, MT, mw, mh), qimg)

        # ── 각도 축 ──
        p.setFont(QFont("Monospace", 8))
        for deg in (-60, -30, 0, 30, 60):
            frac = 1.0 - (deg + 90) / 180.0        # 뒤집기 보정
            y    = int(MT + frac * mh)
            alpha = 200 if deg == 0 else 90
            p.setPen(QPen(QColor(120, 120, 160, alpha), 1,
                          Qt.SolidLine if deg == 0 else Qt.DashLine))
            p.drawLine(ML, y, ML + mw, y)
            p.setPen(QPen(QColor(150, 150, 180), 1))
            lbl = f"{deg:+d}°" if deg != 0 else "0°"
            fm  = p.fontMetrics()
            p.drawText(ML - fm.horizontalAdvance(lbl) - 2, y + 4, lbl)

        # ── ANGLE_LIMIT 수평선 ──
        for lim in (ANGLE_LIMIT, -ANGLE_LIMIT):
            frac = 1.0 - (lim + 90) / 180.0
            y    = int(MT + frac * mh)
            p.setPen(QPen(QColor(255, 120, 30, 160), 1, Qt.DashLine))
            p.drawLine(ML, y, ML + mw, y)

        # ── 현재 바늘 위치를 오른쪽 끝 수평선으로 표시 ──
        if self._needle_active:
            frac = 1.0 - (self._needle_deg + 90) / 180.0
            ny   = int(MT + frac * mh)
            p.setPen(QPen(NEEDLE_COLOR, 3))
            p.drawLine(ML + mw - 20, ny, ML + mw, ny)

        # ── 시간 축 레이블 ──
        total_s = _ATW_NCOLS * _ATW_HOP / 1000.0
        p.setPen(QPen(QColor(80, 80, 100), 1))
        p.drawText(ML + 2,       MT + mh + 14, f"−{total_s:.1f}s")
        p.drawText(ML + mw - 22, MT + mh + 14, "now")

        # ── 테두리 + 레이블 ──
        p.setPen(QPen(QColor(70, 70, 100), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(ML, MT, mw, mh)
        p.setPen(QPen(QColor(180, 180, 200), 1))
        p.drawText(ML + 6, MT + mh - 5, "Angle vs Time")


# ── AudioReader ────────────────────────────────────────────────────────────────

class AudioReader(QThread):
    def __init__(self, q: queue.Queue):
        super().__init__()
        self.q = q
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()
        self.wait(600)   # 최대 600 ms 대기 (timeout=200 ms 전송 완료 후 여유)

    def run(self):
        while not self._stop.is_set():
            try:
                raw     = bytes(ep_in.read(USB_READ, timeout=200))
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                # 5채널 인터리브: [Mic1, Mic2, Mic3, Mic4, Mic5, Mic1, ...]
                self.q.put((
                    samples[0::5],  # Mic1  (-38.10, -40.64 mm)  Group A Left
                    samples[1::5],  # Mic2  (-38.10, +40.64 mm)  Group A Right
                    samples[2::5],  # Mic3  (  0.00, +40.64 mm)  Group B Left
                    samples[3::5],  # Mic4  (+35.56, +40.64 mm)  Group B Right
                    samples[4::5],  # Mic5  (+170.18,+40.64 mm)  Group C Left
                ))
            except Exception:
                pass


# ── MainWindow ────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self, q: queue.Queue):
        super().__init__()
        self.q = q
        self.setWindowTitle("RP2040 INMP441 ×5  |  3 I2S Groups  |  Freq-Angle Coherence  |  16kHz")
        self.setStyleSheet("background-color: #12121c;")

        self.spec_1 = SpectrumWidget("Mic1 (-38,-41mm) GrpA-L")
        self.spec_2 = SpectrumWidget("Mic2 (-38,+41mm) GrpA-R")
        self.spec_3 = SpectrumWidget("Mic3 (  0,+41mm) GrpB-L [origin]")
        self.spec_4 = SpectrumWidget("Mic4 (+36,+41mm) GrpB-R")
        self.spec_5 = SpectrumWidget("Mic5 (+170,+41mm) GrpC-L")
        self.doa    = JointMapWidget()

        # 스펙트럼 2×2 그리드 + Mic5 단독 행
        spec_top = QWidget()
        hl_top = QHBoxLayout(spec_top)
        hl_top.setContentsMargins(0, 0, 0, 0)
        hl_top.setSpacing(2)
        hl_top.addWidget(self.spec_1, stretch=1)
        hl_top.addWidget(self.spec_2, stretch=1)

        spec_mid = QWidget()
        hl_mid = QHBoxLayout(spec_mid)
        hl_mid.setContentsMargins(0, 0, 0, 0)
        hl_mid.setSpacing(2)
        hl_mid.addWidget(self.spec_3, stretch=1)
        hl_mid.addWidget(self.spec_4, stretch=1)

        spec_bot = QWidget()
        hl_bot = QHBoxLayout(spec_bot)
        hl_bot.setContentsMargins(0, 0, 0, 0)
        hl_bot.setSpacing(2)
        hl_bot.addWidget(self.spec_5, stretch=1)
        hl_bot.addWidget(QWidget(), stretch=1)   # 빈 자리 — Mic5를 절반 너비로 고정

        container = QWidget()
        vl = QVBoxLayout(container)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(2)
        vl.addWidget(spec_top, stretch=2)
        vl.addWidget(spec_mid, stretch=2)
        vl.addWidget(spec_bot, stretch=2)
        vl.addWidget(self.doa, stretch=5)
        self.setCentralWidget(container)
        self.resize(900, 1080)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def update_frame(self):
        updated = False
        while not self.q.empty():
            mics = self.q.get_nowait()   # (mic1, mic2, mic3, mic4, mic5)
            self.spec_1.push_samples(mics[0])
            self.spec_2.push_samples(mics[1])
            self.spec_3.push_samples(mics[2])
            self.spec_4.push_samples(mics[3])
            self.spec_5.push_samples(mics[4])
            self.doa.push_samples(mics)
            updated = True
        if updated:
            self.spec_1.update()
            self.spec_2.update()
            self.spec_3.update()
            self.spec_4.update()
            self.spec_5.update()
            self.doa.update()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    q      = queue.Queue(maxsize=128)
    reader = AudioReader(q)
    reader.start()
    app.aboutToQuit.connect(reader.stop)
    win = MainWindow(q)
    win.show()
    sys.exit(app.exec_())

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
    [ -14,    0],  # Mic1  (-35.56,   0.00 mm)
    [  -7,    0],  # Mic2  (-17.78,   0.00 mm)
    [   0,    0],  # Mic3  (  0.00,   0.00 mm)  Group B Left  ← 중앙 원점
    [  +7,    0],  # Mic4  (+17.78,   0.00 mm)
    [ +13,    0],  # Mic5  (+33.02,   0.00 mm)
], dtype=float) * PITCH

# SRP 쌍: 목소리 TDOA 해상도 확보를 위해 dx ≥ 33mm 쌍만 사용.
#   목소리(조화파)에서 짧은 쌍(17.78mm)은 30° TDOA ≈ 0.42 sample → GCC 피크가 lag=0으로 스냅,
#   SRP 합산을 0° 쪽으로 편향시키는 문제 확인.  긴 쌍 사용 시 30°에서 lag ≥ 1.2 sample 확보.
#   앨리어싱 상한은 각 쌍별로 자동 계산(아래 _SRP_F_HI_LIST).
SRP_PAIRS = [
    (0, 2),  # Mic1-Mic3  dx= 35.56 mm  lag@30°= 0.83 samp  f_alias= 4824 Hz
    (1, 3),  # Mic2-Mic4  dx= 35.56 mm  lag@30°= 0.83 samp  f_alias= 4824 Hz
    (2, 4),  # Mic3-Mic5  dx= 33.02 mm  lag@30°= 0.77 samp  f_alias= 5193 Hz
    (0, 3),  # Mic1-Mic4  dx= 53.34 mm  lag@30°= 1.25 samp  f_alias= 3214 Hz
    (1, 4),  # Mic2-Mic5  dx= 50.80 mm  lag@30°= 1.19 samp  f_alias= 3376 Hz
    (0, 4),  # Mic1-Mic5  dx= 68.58 mm  lag@30°= 1.61 samp  f_alias= 2499 Hz
]

SOUND_SPEED = 343.0

# 최대 수평 베이스라인 기준으로 MAX_LAG / ANGLE_LIMIT 계산
_SRP_MAX_DX = max(
    abs(float(MIC_POSITIONS[j, 0] - MIC_POSITIONS[i, 0]))
    for i, j in SRP_PAIRS
)   # Mic1–Mic5 = 68.58 mm
MAX_LAG     = int(math.ceil(_SRP_MAX_DX / SOUND_SPEED * SAMPLE_RATE))  # ≈ 4

# 물리적 탐지각 한계 (선형 배열 지향 특성 및 빵판 실측 감도 기반 80도 제한)
ANGLE_LIMIT = 80.0

GCC_WIN     = 512    # GCC 창 크기 (32 ms @ 16kHz) — 고속 물체 추적용
GCC_HOP     = 2      # 매 2 패킷(2 ms)마다 GCC 계산 → 500 Hz 업데이트
MAX_TRACKS  = 1      # 동시 추적 음원 수

# 주파수 마스크: 절대 하한/상한 + 쌍별 aliasing 상한 적용
SRP_F_LO = 300.0   # Hz — 절대 하한
SRP_F_HI = 4000.0  # Hz — 절대 상한 (짧은 쌍 기준)

# ── MUSIC 파라미터 ─────────────────────────────────────────────────────────────
# 이제 모든 마이크 1~5(인덱스 0~4)가 동일 직선(Y=0) 상에 배치되므로 수평 1D DoA에 전원 투입 가능!
# 인접 간격이 6~7칸(15~18mm)으로 매우 조밀하여 4000Hz까지 공간 앨리어싱이 전혀 발생하지 않음.
# 5개 채널을 모두 사용하여 공간 해상도 극대화.
MUSIC_MICS      = [0, 1, 2, 3, 4]     # Mic1, Mic2, Mic3, Mic4, Mic5
MUSIC_N_SRC     = 1             # 동시 음원 수 K (잡음 부공간 = M-K)
MUSIC_F_LO      = 2000.0        # Hz — 하한. L/λ ≥ 0.4 조건 (L=68.58mm @ 2kHz → 0.4λ).
                                # 300Hz 기준 L/λ=0.06 → 배열 개구 대비 파장이 너무 커 고유값 분해 실패.
                                # 1500Hz 미만 빈 77개가 0° 방향으로 편향된 의사스펙트럼을 만들어 MUSIC 오염.
                                # 2000~4000Hz: 129빈 모두 L/λ ≥ 0.4 → 초해상도 동작 가능.
MUSIC_F_HI      = 4000.0        # Hz — 인접 마이크 앨리어싱 한계(9.6kHz)보다 훨씬 낮아 안전함
MUSIC_COV_ALPHA = 0.97          # EMA 감쇠 (τ = -1/ln(α)/update_rate ≈ 65ms @ 500Hz)
                                # N_SNAP=2 세그먼트 × 65ms/2ms = 65 유효 스냅샷 (Schmidt 1986 기준 N>10M=50 ✓)
                                # 0.85: τ≈13ms, 단일 스냅샷 → 6개 (부족)
                                # 0.98: τ≈100ms, 단일 스냅샷 → 50개 (느린 추적)
                                # 0.97 + N_SNAP=2: τ≈65ms → 65개 + 빠른 추적 (균형)
MUSIC_NORM      = True          # True: NormMUSIC (주파수별 정규화 후 합산, 톤 잡음에 강건)
                                # False: 일반 MUSIC (단순 합산)
MUSIC_DIAG_LOAD = 0.01          # 대각 로딩 비율: δ = MUSIC_DIAG_LOAD × tr(R)/M 를 대각에 추가
                                # 신호/잡음 고유값 분리가 불명확할 때 수치 안정성 향상 (Li & Stoica 2004)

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
# Hann 윈도우: 직사각형(-13dB 사이드로브) → Hann(-31dB) 으로 스펙트럼 누설 감소
# GCC 피크가 더 날카로워지고 목소리처럼 TDOA가 작은 경우 편향(bias) 감소
_SRP_WIN    = np.hanning(GCC_WIN).astype(np.float32)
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
# 주파수 서브샘플링: 매 _MU_FREQ_STRIDE 번째 빈만 사용.
# N_F: 237(stride=1) → 79(stride=3).  DoA 피크 위치는 주파수 합산 후 불변.
_MU_FREQ_STRIDE = 3

# 멀티 스냅샷: GCC_WIN(512샘플)을 N_SNAP 개 비겹침 세그먼트로 분할 (표준 샘플 공분산 근사)
# 세그먼트당 256샘플(16ms), 주파수 해상도 62.5Hz — 목소리 조화파(f₀≈150Hz) 충분히 분리
# 각 업데이트에 N_SNAP개의 독립 스냅샷 → EMA 동일 α 대비 N_SNAP배 통계 품질
_MU_N_SNAP  = 2
_MU_SEG_LEN = GCC_WIN // _MU_N_SNAP                         # 256 samples
_MU_SEG_WIN = np.hanning(_MU_SEG_LEN).astype(np.float32)    # 세그먼트 전용 Hann 윈도우

_base_idx  = np.where((_SRP_FREQS >= MUSIC_F_LO) & (_SRP_FREQS <= MUSIC_F_HI))[0]
_MU_FMASK  = np.zeros(len(_SRP_FREQS), dtype=bool)
_MU_FMASK[_base_idx[::_MU_FREQ_STRIDE]] = True

_MU_FVEC   = _SRP_FREQS[_MU_FMASK]                      # (N_F,)  N_F ≈ 79
_MU_NF     = int(_MU_FMASK.sum())
_MU_M      = len(MUSIC_MICS)
_MU_X      = np.array([MIC_POSITIONS[m, 0] for m in MUSIC_MICS])  # (M,) 단위: m

# 조향벡터 배치: _MU_A[f, m, θ] = exp(j·2π·f·x_m·sin(θ)/c)
# shape: (N_F, M, 181), complex64 — 메모리 절반 + matmul 대역폭 절감
_MU_A = np.exp(
    2j * np.pi
    * _MU_FVEC[:, np.newaxis, np.newaxis]                 # (N_F, 1, 1)
    * (_MU_X[np.newaxis, :, np.newaxis] / SOUND_SPEED)    # (1, M, 1)
    * np.sin(np.radians(_SRP_ANGLES))[np.newaxis, np.newaxis, :]  # (1, 1, 181)
).astype(np.complex64)

# ── Elevation (앙각) 사전 계산 ────────────────────────────────────────────────
# 이제 모든 마이크가 Y=0 동일선상에 있어 수직 쌍이 존재하지 않으므로,
# ZeroDivisionError 방지를 위해 dummy 값을 설정하고 내부 처리를 비활성화함.
EL_DY      = 0.08128                                                # Dummy Y-distance
EL_F_HI    = SOUND_SPEED / (2.0 * EL_DY) * 0.95                     # ≈ 2005 Hz
_EL_FMASK  = (_SRP_FREQS >= SRP_F_LO) & (_SRP_FREQS <= EL_F_HI)
_EL_F_M    = _SRP_FREQS[_EL_FMASK]                                  # (N_el,)
_EL_ANGLES = np.arange(-90, 91, 1.0)                                 # 181 빈
_EL_TAUS   = (EL_DY / SOUND_SPEED) * np.sin(np.radians(_EL_ANGLES)) # (181,)
_EL_PHASES = np.exp(
    2j * np.pi * _EL_TAUS[:, np.newaxis] * _EL_F_M[np.newaxis, :]
)  # (181, N_el)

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
                frac = float(max(-0.5, min(0.5, 0.5 * (a - c) / denom)))
        out.append((i + frac, h))
        work[max(0, i - min_sep): min(len(work), i + min_sep + 1)] = -np.inf
    return out


def _bin_to_angle(bin_frac: float) -> float:
    """SRP 빈 인덱스(실수) → 각도(도)."""
    return bin_frac - 90.0


def music_broadband(R: np.ndarray) -> np.ndarray:
    """광대역 비간섭 MUSIC 의사스펙트럼 (고유값비 가중 버전).

    Parameters
    ----------
    R : (N_F, M, M) complex128
        주파수별 EMA 공분산 행렬.

    Returns
    -------
    (181,) float64
        각도 빈 −90°…+90° 에 대한 MUSIC 의사스펙트럼.
        값이 클수록 해당 방향에 음원이 있을 가능성이 높음.

    Notes
    -----
    신호 부공간 동등 변환:
        a^H E_N E_N^H a  =  ||a||^2 - ||E_S^H a||^2  =  M - ||E_S^H a||^2
    조향벡터 원소 크기가 1이므로 ||a||^2 = M (항등식).
    노이즈 벡터 M-K=4개 대신 신호 벡터 K=1개만 계산하므로
    핵심 matmul 연산량이 (M-K)/K = 4× 감소.

    고유값비 가중 (Eigenvalue-ratio weighting):
        목소리(조화파)처럼 전체 주파수의 일부 빈에만 신호가 존재하는 경우,
        NormMUSIC만 사용 시 신호 없는 빈(잡음 지배)이 정규화 후 모든 각도에 1.0씩
        기여하여 노이즈 플로어를 올리고 SNR을 NEEDLE_SNR 임계값 이하로 낮춘다.
        해결책: 각 주파수 빈의 기여를 고유값비 w = 1 - λ_noise/λ_signal 로 가중.
        - 잡음 지배 빈: λ_signal ≈ λ_noise → w ≈ 0 (기여 없음)
        - 신호 지배 빈: λ_signal >> λ_noise → w → 1 (정상 기여)
        키보드 클릭(광대역): 거의 모든 빈이 신호 지배 → 종래와 동일
        목소리(조화파): 조화파 빈만 높은 가중치 → 노이즈 플로어 대폭 감소
    """
    K = MUSIC_N_SRC

    # 대각 로딩: δ = MUSIC_DIAG_LOAD × tr(R)/M  를 대각에 추가
    # tr(R)/M = 전체 마이크 평균 파워 ≈ 잡음 분산 추정값.
    # 신호/잡음 고유값 분리가 모호할 때(스냅샷 부족, 저SNR) 고유값 분해를 안정화.
    trace = np.real(R).trace(axis1=-2, axis2=-1)         # (N_F,)
    delta = (MUSIC_DIAG_LOAD * trace / _MU_M)            # (N_F,)
    R_loaded = R + (delta[:, np.newaxis, np.newaxis]
                    * np.eye(_MU_M, dtype=R.dtype))
    # 배치 고유값 분해: eigh는 Hermitian 전용, 열이 오름차순 고유값에 대응
    ev, V = np.linalg.eigh(R_loaded)                     # ev: (N_F, M)  V: (N_F, M, M)

    # ── 고유값비 가중치 계산 ──
    # λ_signal: 최대 K개 고유값의 평균, λ_noise: 나머지 M-K개 고유값의 평균
    ev_signal = ev[:, -K:].mean(axis=-1)                 # (N_F,)
    ev_noise  = ev[:, :-K].mean(axis=-1)                 # (N_F,)
    # w = 1 - λ_noise / λ_signal  (잡음 지배 → 0, 신호 지배 → 1)
    # np.maximum(0, ...) 로 음수 방지 (초기화 시 수치 오차 대응)
    ev_weight = np.maximum(0.0, 1.0 - ev_noise / (ev_signal + 1e-10))  # (N_F,)

    # 신호 부공간: 마지막 K열 (최대 고유값)
    E_S  = V[:, :, _MU_M - K:].astype(np.complex64)     # (N_F, M, K)  complex64
    ES_H = np.conj(E_S).transpose(0, 2, 1)               # (N_F, K, M)

    # (N_F, K, M) @ (N_F, M, 181) → (N_F, K, 181),  전부 complex64
    proj_s  = ES_H @ _MU_A                               # (N_F, K, 181)
    sig_pow = np.sum(np.abs(proj_s) ** 2, axis=1)        # (N_F, 181)  float32

    # noise power = M - signal power (수치 오차로 음수 방지)
    denom = np.maximum(0.0, _MU_M - sig_pow)             # (N_F, 181)
    spec  = 1.0 / (denom + 1e-10)                        # (N_F, 181)

    if MUSIC_NORM:
        # 주파수별 max 정규화 후 합산 — NormMUSIC
        spec /= spec.max(axis=1, keepdims=True) + 1e-10

    # 고유값비 가중치 적용: 신호 없는 빈의 노이즈 플로어 기여 억제
    spec *= ev_weight[:, np.newaxis]

    return spec.sum(axis=0)                              # (181,)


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
        x1 = (mics[i] - float(np.mean(mics[i]))) * _SRP_WIN
        x2 = (mics[j] - float(np.mean(mics[j]))) * _SRP_WIN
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
            db    = float(max(db_min, min(db_max, self.mag_db[i])))
            bar_h = int((db_max - db) / (db_max - db_min) * ph)
            p.drawRect(x, my + ph - bar_h, bin_w - 1, bar_h)

        p.setPen(QPen(QColor(255, 80, 80), 1))
        for i in range(self.n_bins - 1):
            x1 = mx + int(i / self.n_bins * pw)
            x2 = mx + int((i + 1) / self.n_bins * pw)
            y1 = my + int((db_max - float(max(db_min, min(db_max, self.peak_db[i])))) / (db_max - db_min) * ph)
            y2 = my + int((db_max - float(max(db_min, min(db_max, self.peak_db[i+1])))) / (db_max - db_min) * ph)
            p.drawLine(x1, y1, x2, y2)

        p.setPen(QPen(QColor(200, 200, 210), 1))
        p.drawText(mx + 6, my + 12, f"{self.label}  Peak: {float(np.max(self.mag_db)):.1f} dBFS")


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

        self._el_acc    = np.zeros(HIST_BINS, dtype=np.float32)
        self._el_deg    = 0.0
        self._el_active = False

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
        self._el_acc    *= HIST_DECAY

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
            # 음수 SRP는 "이 방향이 아니다"는 정보 — 클리핑하지 않고 합산
            self._joint_acc += joint
            self._srp_acc   += srp

            # MUSIC 공분산 EMA 갱신 — 멀티 세그먼트 표준 샘플 공분산 근사
            # GCC_WIN(512샘플)을 _MU_N_SNAP=2 개 비겹침 세그먼트로 분할해
            # 업데이트당 N_SNAP개의 독립 스냅샷을 얻는 표준 방식.
            dR = np.zeros((_MU_NF, _MU_M, _MU_M), dtype=complex)
            for _s in range(_MU_N_SNAP):
                _sl = slice(_s * _MU_SEG_LEN, (_s + 1) * _MU_SEG_LEN)
                X_seg = np.array([
                    np.fft.rfft(
                        (self._rings[i][_sl]
                         - float(np.mean(self._rings[i][_sl]))) * _MU_SEG_WIN,
                        n=_SRP_N_FFT,
                    )
                    for i in MUSIC_MICS
                ])                                           # (M, N_FFT//2+1)
                Xf_seg = X_seg[:, _MU_FMASK].T              # (N_F, M)
                dR += Xf_seg[:, :, np.newaxis] * np.conj(Xf_seg[:, np.newaxis, :])
            dR /= _MU_N_SNAP                                 # (N_F, M, M) 평균
            self._R_music = (MUSIC_COV_ALPHA * self._R_music
                             + (1.0 - MUSIC_COV_ALPHA) * dR)

            # MUSIC 의사스펙트럼: max로 정규화 후 누적 (스케일 불변)
            music_spec = music_broadband(self._R_music)
            spec_max = float(music_spec.max())
            if spec_max > 1e-10:
                music_spec /= spec_max   # [0, 1] 정규화
            self._music_acc += music_spec  # 감쇠는 위 HIST_DECAY에서 처리

            # 앙각 GCC-PHAT (선형 배열이므로 수직 계산 스킵)
            pass

        # 방위각 바늘: SRP-PHAT 누적 피크
        # SRP-PHAT은 주파수 도메인에서 연속 위상 정합 → sub-sample TDOA도 편향 없음.
        # MUSIC은 L/λ ≥ ~0.5가 필요한 초해상도이지만, 68.58mm 개구에서 1~2kHz 이하는
        # 조향벡터가 거의 동일해 고유값 분해 결과가 0° 쪽으로 편향됨.
        # SRP-PHAT은 잔향(공간 유색 잡음) 환경에서도 PHAT 정규화로 강건하게 동작.
        srp_pos = self._srp_acc - float(self._srp_acc.min())  # 음수 제거 (shift only)
        peaks = _find_peaks_srp(srp_pos, n_peaks=1)
        if peaks:
            b, h = peaks[0]
            snr = h / (float(np.mean(srp_pos)) + 1e-8)
            if snr >= NEEDLE_SNR:
                self._needle_deg    = _bin_to_angle(b)
                self._needle_active = True
            else:
                self._needle_active = False
        else:
            self._needle_active = False

        # 앙각 바늘: 선형 배열이므로 앙각 추정 비활성화
        self._el_active = False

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
        energy_gain = float(max(0.0, min(1.0, math.tanh(self._rms_ema / BRIGHTNESS_REF))))
        norm = (norm * energy_gain).astype(np.float32)

        # 탐지각 한계 밖은 어둡게
        lim_lo = int(max(0, min(180, 90 - ANGLE_LIMIT)))
        lim_hi = int(max(0, min(180, 90 + ANGLE_LIMIT)))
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
            lx = int(max(ML, min(ML + mw - fm.horizontalAdvance(s), ax - fm.horizontalAdvance(s) // 2)))
            p.drawText(lx, MT + 16, s)

        # ── 앙각 표시 ──
        if self._el_active:
            el_s = f"el {self._el_deg:+.1f}°"
            p.setFont(QFont("Monospace", 11, QFont.Bold))
            p.setPen(QPen(QColor(255, 210, 60), 1))   # 황금색 — 방위각 시안과 구별
            p.drawText(ML + 6, MT + mh - 16, el_s)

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
        p.drawText(ML + 4, MT + mh - 4, "← Mic1")
        p.setPen(QPen(QColor(180, 100, 220), 1))
        p.drawText(ML + mw - 55, MT + mh - 4, "Mic5 →")


# ── AzElWidget ─────────────────────────────────────────────────────────────────

class AzElWidget(QWidget):
    """2D 방위각-앙각 히트맵.

    X축: 방위각 −90°~+90°  (MUSIC 누적 의사스펙트럼)
    Y축: 앙각   −90°~+90°  (Mic1-Mic2 GCC-PHAT 누적)
    밝기: az_spec ⊗ el_spec 외적(outer product) 누적 — plasma 색상

    소리가 (az=θ, el=φ) 방향에서 계속 오면 해당 셀이 밝아진다.
    """

    def __init__(self):
        super().__init__()
        self.setMinimumSize(440, 120)
        self._map      = np.zeros((HIST_BINS, HIST_BINS), dtype=np.float32)
        self._az_deg   = 0.0
        self._el_deg   = 0.0
        self._az_active = False
        self._el_active = False

    def push_spectra(
        self,
        az_spec: np.ndarray,
        el_spec: np.ndarray,
        az_deg: float,
        el_deg: float,
        az_active: bool,
        el_active: bool,
    ):
        """az_active · el_active 가 모두 True 일 때만 맵에 누적.

        신호가 없으면 decay 만 적용되어 맵이 서서히 어두워진다.
        """
        self._map       *= HIST_DECAY
        self._az_deg     = az_deg
        self._el_deg     = el_deg
        self._az_active  = az_active
        self._el_active  = el_active

        if az_active and el_active:
            az_n = az_spec / (float(az_spec.max()) + 1e-10)
            el_n = el_spec / (float(el_spec.max()) + 1e-10)
            self._map += np.maximum(
                0.0, np.outer(el_n, az_n).astype(np.float32)
            )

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

        ML, MR, MT, MB = 36, 8, 16, 22
        mw = w - ML - MR
        mh = h - MT - MB
        if mw < 10 or mh < 10:
            return

        # ── 히트맵 ──
        vmax = float(self._map.max())
        norm = (self._map / vmax).astype(np.float32) if vmax > 1e-8 else self._map
        rgb  = _plasma(np.flipud(norm))   # flipud: 행0(el=-90°) → 화면 아래
        rgb  = np.ascontiguousarray(rgb)
        nr, nc = rgb.shape[:2]
        qimg = QImage(rgb.tobytes(), nc, nr, nc * 3, QImage.Format_RGB888)
        p.drawImage(QRect(ML, MT, mw, mh), qimg)

        # ── 격자 ──
        p.setFont(QFont("Monospace", 7))
        for deg in (-60, -30, 0, 30, 60):
            alpha = 160 if deg == 0 else 70
            style = Qt.SolidLine if deg == 0 else Qt.DashLine
            show_lbl = deg in (-60, 0, 60)

            # 수직선 — 방위각
            fx = (deg + 90) / 180.0
            x  = int(ML + fx * mw)
            p.setPen(QPen(QColor(120, 120, 160, alpha), 1, style))
            p.drawLine(x, MT, x, MT + mh)
            if show_lbl:
                lbl = f"{deg:+d}°" if deg != 0 else "0°"
                fm  = p.fontMetrics()
                p.setPen(QPen(QColor(140, 140, 170), 1))
                p.drawText(x - fm.horizontalAdvance(lbl) // 2, MT + mh + 14, lbl)

            # 수평선 — 앙각
            fy = 1.0 - (deg + 90) / 180.0
            y  = int(MT + fy * mh)
            p.setPen(QPen(QColor(120, 120, 160, alpha), 1, style))
            p.drawLine(ML, y, ML + mw, y)
            if show_lbl:
                lbl = f"{deg:+d}°" if deg != 0 else " 0°"
                p.setPen(QPen(QColor(140, 140, 170), 1))
                p.drawText(2, y + 4, lbl)

        # ── 테두리 ──
        p.setPen(QPen(QColor(70, 70, 100), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(ML, MT, mw, mh)

        # ── 추정점 마커 ──
        if self._az_active and self._el_active:
            p.setRenderHint(QPainter.Antialiasing, True)
            fx_est = (self._az_deg + 90.0) / 180.0
            fy_est = 1.0 - (self._el_deg + 90.0) / 180.0
            xm = int(ML + fx_est * mw)
            ym = int(MT + fy_est * mh)
            xm = max(ML + 1, min(ML + mw - 1, xm))
            ym = max(MT + 1, min(MT + mh - 1, ym))

            # 십자선 — 시안, 두께 2
            p.setPen(QPen(NEEDLE_COLOR, 2))
            p.drawLine(xm - 12, ym, xm + 12, ym)
            p.drawLine(xm, ym - 12, xm, ym + 12)
            # 채운 원 (solid dot) — JointMapWidget 앵커점과 동일 스타일
            p.setBrush(NEEDLE_COLOR)
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPoint(xm, ym), 5, 5)
            p.setBrush(Qt.NoBrush)
            # 좌표 텍스트
            p.setFont(QFont("Monospace", 11, QFont.Bold))
            p.setPen(QPen(NEEDLE_COLOR, 1))
            tx = xm + 9 if xm + 80 < ML + mw else xm - 79
            p.drawText(tx, ym - 2, f"az{self._az_deg:+.1f}°")
            p.drawText(tx, ym + 13, f"el{self._el_deg:+.1f}°")
            p.setRenderHint(QPainter.Antialiasing, False)

        # ── 축 라벨 ──
        p.setFont(QFont("Monospace", 8))
        p.setPen(QPen(QColor(110, 110, 150), 1))
        p.drawText(ML + 4, MT + 11, "Az-El  (az: MUSIC · el: GCC-PHAT)")
        p.setPen(QPen(QColor(0, 229, 255), 1))
        p.drawText(ML + mw - 38, MT + mh - 4, "az →")
        p.setPen(QPen(QColor(255, 210, 60), 1))
        p.drawText(2, MT + 6, "el")
        p.drawText(2, MT + 16, "↑")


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
                    samples[0::5],  # Mic1  (-35.56 mm, y=0)  Group A Left
                    samples[1::5],  # Mic2  (-17.78 mm, y=0)  Group A Right
                    samples[2::5],  # Mic3  (  0.00 mm, y=0)  Group B Left  [origin]
                    samples[3::5],  # Mic4  (+17.78 mm, y=0)  Group B Right
                    samples[4::5],  # Mic5  (+33.02 mm, y=0)  Group C Left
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

        self.spec_1 = SpectrumWidget("Mic1 (-35.6mm, y=0) GrpA-L")
        self.spec_2 = SpectrumWidget("Mic2 (-17.8mm, y=0) GrpA-R")
        self.spec_3 = SpectrumWidget("Mic3 (  0.0mm, y=0) GrpB-L [origin]")
        self.spec_4 = SpectrumWidget("Mic4 (+17.8mm, y=0) GrpB-R")
        self.spec_5 = SpectrumWidget("Mic5 (+33.0mm, y=0) GrpC-L")
        self.doa    = JointMapWidget()
        self.azel   = AzElWidget()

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
        hl_bot.addWidget(self.azel, stretch=1)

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
            self.azel.push_spectra(
                self.doa._music_acc, self.doa._el_acc,
                self.doa._needle_deg, self.doa._el_deg,
                self.doa._needle_active, self.doa._el_active,
            )
            updated = True
        if updated:
            self.spec_1.update()
            self.spec_2.update()
            self.spec_3.update()
            self.spec_4.update()
            self.spec_5.update()
            self.doa.update()
            self.azel.update()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    q      = queue.Queue(maxsize=128)
    reader = AudioReader(q)
    reader.start()
    app.aboutToQuit.connect(reader.stop)
    win = MainWindow(q)
    win.show()
    sys.exit(app.exec_())

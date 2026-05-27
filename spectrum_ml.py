"""
spectrum_ml.py — ML DoA 실시간 추론 오버레이
=============================================
spectrum.py 와 동일한 구조이지만 JointMapWidget에
ML 바늘(오렌지)을 MUSIC 바늘(시안) 옆에 함께 표시한다.

실행:
  uv run spectrum_ml.py [모델경로]
  uv run spectrum_ml.py models/doa_mlp.pt   # 기본값

원본 spectrum.py 는 수정하지 않음.

ML 모델이 없으면 MUSIC만 표시 (graceful fallback).
"""

import sys, os, math, queue, threading, argparse

import numpy as np
import usb.core, usb.util
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout,
                              QHBoxLayout, QWidget)
from PyQt5.QtCore import QTimer, Qt, QRect, QThread
from PyQt5.QtGui import (QPainter, QColor, QPen, QFont,
                         QLinearGradient, QBrush, QImage)

# ── 기본 상수 (spectrum.py 와 동일) ──────────────────────────────────────────
SAMPLE_RATE  = 16000
FFT_SIZE     = 1024
BUF_SAMPLES  = 16
USB_READ     = BUF_SAMPLES * 5 * 2

PITCH         = 0.00254
MIC_POSITIONS = np.array([
    [ -14,    0],
    [  -7,    0],
    [   0,    0],
    [  +7,    0],
    [ +13,    0],
], dtype=float) * PITCH

SOUND_SPEED  = 343.0
ANGLE_LIMIT  = 80.0
GCC_WIN      = 512
GCC_HOP      = 2

MUSIC_MICS      = [0, 1, 2, 3, 4]
MUSIC_N_SRC     = 1
MUSIC_F_LO      = 2000.0
MUSIC_F_HI      = 4000.0
MUSIC_COV_ALPHA = 0.97
MUSIC_NORM      = True
MUSIC_DIAG_LOAD = 0.01

HIST_BINS      = 181
HIST_DECAY     = 0.997
ENERGY_GATE    = 6.0
BRIGHTNESS_REF = 15.0
NEEDLE_SNR     = 1.5

NEEDLE_COLOR    = QColor(0, 229, 255)    # 시안 — MUSIC
ML_NEEDLE_COLOR = QColor(255, 160, 0)    # 오렌지 — ML

# ── MUSIC 사전 계산 ───────────────────────────────────────────────────────────
_N_FFT  = 1 << int(math.ceil(math.log2(2 * GCC_WIN - 1)))
_FREQS  = np.fft.rfftfreq(_N_FFT, d=1.0 / SAMPLE_RATE)
_MU_FREQ_STRIDE = 3
_MU_N_SNAP  = 2
_MU_SEG_LEN = GCC_WIN // _MU_N_SNAP
_MU_SEG_WIN = np.hanning(_MU_SEG_LEN).astype(np.float32)
_base_idx  = np.where((_FREQS >= MUSIC_F_LO) & (_FREQS <= MUSIC_F_HI))[0]
_MU_FMASK  = np.zeros(len(_FREQS), dtype=bool)
_MU_FMASK[_base_idx[::_MU_FREQ_STRIDE]] = True
_MU_FVEC   = _FREQS[_MU_FMASK]
_MU_NF     = int(_MU_FMASK.sum())
_MU_M      = len(MUSIC_MICS)
_MU_X      = np.array([MIC_POSITIONS[m, 0] for m in MUSIC_MICS])
_MU_ANGLES = np.arange(-90, 91, 1.0)
_MU_A = np.exp(
    2j * np.pi
    * _MU_FVEC[:, np.newaxis, np.newaxis]
    * (_MU_X[np.newaxis, :, np.newaxis] / SOUND_SPEED)
    * np.sin(np.radians(_MU_ANGLES))[np.newaxis, np.newaxis, :]
).astype(np.complex64)

# ── ML SCM 피처 사전 계산 (collect_doa.py 와 동일해야 함) ─────────────────────
# 훈련 시 사용한 파라미터와 정확히 일치해야 함
ML_F_LO         = 300.0
ML_F_HI         = 4000.0
ML_FREQ_STRIDE  = 3
_ML_N_SNAP      = 2
_ML_SEG_LEN     = GCC_WIN // _ML_N_SNAP     # 256
_ML_SEG_WIN     = np.hanning(_ML_SEG_LEN).astype(np.float32)
_ml_base_idx    = np.where((_FREQS >= ML_F_LO) & (_FREQS <= ML_F_HI))[0]
_ML_FMASK       = np.zeros(len(_FREQS), dtype=bool)
_ML_FMASK[_ml_base_idx[::ML_FREQ_STRIDE]] = True
_ML_NF          = int(_ML_FMASK.sum())
_ML_M           = 5   # 전 마이크 사용
_ML_TRI_I, _ML_TRI_J = np.triu_indices(_ML_M)  # 상삼각 인덱스 (15개)
ML_N_FEAT       = _ML_NF * _ML_M * (_ML_M + 1)  # _ML_NF × 30


def compute_ml_features(rings: list) -> np.ndarray:
    """링 버퍼 → ML 피처 벡터 (collect_doa.py scm_features 와 동일).

    rings: GCC_WIN 길이의 float32 배열 5개 (채널 순)
    반환: (ML_N_FEAT,) float32
    """
    buf = np.stack(rings, axis=1)   # (GCC_WIN, 5)
    R_acc = np.zeros((_ML_NF, _ML_M, _ML_M), dtype=np.complex64)
    for s in range(_ML_N_SNAP):
        seg = buf[s * _ML_SEG_LEN:(s + 1) * _ML_SEG_LEN] * _ML_SEG_WIN[:, np.newaxis]
        X   = np.fft.rfft(seg, n=_N_FFT, axis=0)
        Xf  = X[_ML_FMASK].astype(np.complex64)
        R_acc += Xf[:, :, np.newaxis] * np.conj(Xf[:, np.newaxis, :])
    R = R_acc / _ML_N_SNAP

    trace = np.real(np.einsum('fii->f', R))
    R /= (trace[:, np.newaxis, np.newaxis] + 1e-8)

    r_tri = R[:, _ML_TRI_I, _ML_TRI_J]
    feat  = np.concatenate([r_tri.real, r_tri.imag], axis=-1)
    return feat.astype(np.float32).ravel()


# ── ML 모델 로드 ──────────────────────────────────────────────────────────────

def _load_ml_model(model_path: str):
    """models/doa_mlp.pt 로드. 실패 시 None 반환."""
    if not os.path.exists(model_path):
        print(f"[ML] 모델 없음: {model_path}  (ML 바늘 비활성화)")
        return None
    try:
        import torch
        import torch.nn as nn

        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        n_feat = int(ckpt["n_feat"])

        class _MLP(nn.Module):
            def __init__(self, n):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(n, 512),   nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
                    nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
                    nn.Linear(256, 64),  nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.1),
                    nn.Linear(64, 2),
                )
            def forward(self, x): return self.net(x)

        model = _MLP(n_feat)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        norm_mean = ckpt["norm_mean"].astype(np.float32)
        norm_std  = ckpt["norm_std"].astype(np.float32)
        val_err   = float(ckpt.get("val_err_deg", float("nan")))

        print(f"[ML] 모델 로드 완료: {model_path}  n_feat={n_feat}  "
              f"훈련 시 검증오차={val_err:.2f}°")

        def infer(feat: np.ndarray) -> float:
            x = (feat - norm_mean) / (norm_std + 1e-8)
            t = torch.tensor(x[np.newaxis], dtype=torch.float32)
            with torch.no_grad():
                out = model(t)[0].numpy()
            return float(np.degrees(np.arctan2(out[0], out[1])))

        return infer

    except Exception as e:
        print(f"[ML] 모델 로드 실패: {e}  (ML 바늘 비활성화)")
        return None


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
    pass
ep_in = [e for cfg in dev for intf in cfg for e in intf
         if usb.util.endpoint_direction(e.bEndpointAddress) == usb.util.ENDPOINT_IN][0]


# ── MUSIC 코어 (spectrum.py 와 동일) ─────────────────────────────────────────

def _find_peaks_srp(srp, n_peaks=1, min_sep=15):
    work = srp.copy()
    out  = []
    for _ in range(n_peaks):
        i = int(np.argmax(work))
        h = float(work[i])
        if h <= 0: break
        frac = 0.0
        if 0 < i < len(work) - 1:
            a, b, c = float(srp[i-1]), float(srp[i]), float(srp[i+1])
            d = a - 2*b + c
            if abs(d) > 1e-10:
                frac = float(max(-0.5, min(0.5, 0.5 * (a - c) / d)))
        out.append((i + frac, h))
        work[max(0, i - min_sep): min(len(work), i + min_sep + 1)] = -np.inf
    return out

def _bin_to_angle(bin_frac):
    return bin_frac - 90.0

def music_broadband(R):
    K = MUSIC_N_SRC
    trace = np.real(R).trace(axis1=-2, axis2=-1)
    delta = (MUSIC_DIAG_LOAD * trace / _MU_M)
    R_loaded = R + (delta[:, np.newaxis, np.newaxis] * np.eye(_MU_M, dtype=R.dtype))
    ev, V = np.linalg.eigh(R_loaded)
    ev_signal = ev[:, -K:].mean(axis=-1)
    ev_noise  = ev[:, :-K].mean(axis=-1)
    ev_weight = np.maximum(0.0, 1.0 - ev_noise / (ev_signal + 1e-10))
    E_S  = V[:, :, _MU_M - K:].astype(np.complex64)
    ES_H = np.conj(E_S).transpose(0, 2, 1)
    proj_s  = ES_H @ _MU_A
    sig_pow = np.sum(np.abs(proj_s) ** 2, axis=1)
    denom = np.maximum(0.0, _MU_M - sig_pow)
    spec  = 1.0 / (denom + 1e-10)
    if MUSIC_NORM:
        spec /= spec.max(axis=1, keepdims=True) + 1e-10
    spec *= ev_weight[:, np.newaxis]
    return spec.astype(np.float32), spec.sum(axis=0)


def _plasma(v):
    r = np.clip(1.60 * v + 0.10, 0, 1)
    g = np.clip(2.00 * v - 1.00, 0, 1)
    b = np.clip(-2.0 * v + 0.80, 0, 0.8)
    return (np.stack([r, g, b], axis=2) * 255).astype(np.uint8)


# ── SpectrumWidget (spectrum.py 와 동일) ─────────────────────────────────────

class SpectrumWidget(QWidget):
    def __init__(self, label):
        super().__init__()
        self.label = label
        self.setMinimumSize(280, 120)
        self.freqs      = np.fft.rfftfreq(FFT_SIZE, d=1.0 / SAMPLE_RATE)
        self.n_bins     = len(self.freqs)
        self.mag_db     = np.full(self.n_bins, -90.0)
        self.peak_db    = np.full(self.n_bins, -90.0)
        self.peak_decay = 0.5
        self.ring       = np.zeros(FFT_SIZE, dtype=np.float32)
        self.window     = np.hanning(FFT_SIZE).astype(np.float32)

    def push_samples(self, samples):
        n = min(len(samples), FFT_SIZE)
        if n == 0: return
        self.ring = np.roll(self.ring, -n)
        self.ring[-n:] = samples[-n:]
        fft_out = np.abs(np.fft.rfft(self.ring * self.window)) / FFT_SIZE
        new_db  = 20.0 * np.log10(np.maximum(fft_out, 1e-6) / 32768.0)
        mask = new_db > self.mag_db
        self.mag_db  = np.where(mask, 0.6*new_db+0.4*self.mag_db,
                                       0.15*new_db+0.85*self.mag_db)
        self.peak_db = np.maximum(self.peak_db - self.peak_decay, self.mag_db)

    def paintEvent(self, event):
        p = QPainter(self)
        try: self._paint(p)
        finally: p.end()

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
        p.setFont(QFont("Monospace", 7))
        fm = p.fontMetrics()
        for freq in (500, 1000, 2000, 4000, 8000, 16000):
            if freq >= SAMPLE_RATE // 2: break
            x   = mx + int(freq / (SAMPLE_RATE / 2) * pw)
            lbl = f"{freq//1000}k" if freq >= 1000 else str(freq)
            lw  = fm.horizontalAdvance(lbl)
            p.setPen(QPen(QColor(50, 50, 70), 1))
            p.drawLine(x, my, x, my + ph)
            p.setPen(QPen(QColor(130, 130, 150), 1))
            p.drawLine(x, my, x, my + 4)
            p.drawText(x - lw // 2, my + 13, lbl)
            p.drawLine(x, my + ph, x, my + ph + 4)
            p.drawText(x - lw // 2, h - 4, lbl)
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


# ── JointMapWidget (ML 바늘 추가) ─────────────────────────────────────────────

class JointMapWidget(QWidget):
    """MUSIC 히트맵 + 시안 바늘(MUSIC) + 오렌지 바늘(ML)."""

    def __init__(self, ml_infer_fn):
        super().__init__()
        self.setMinimumSize(860, 230)
        self._ml_infer = ml_infer_fn   # None이면 ML 비활성화

        self._rings   = [np.zeros(GCC_WIN, dtype=np.float32) for _ in range(5)]
        self._filled  = 0
        self._hop_ctr = 0

        self._music_joint = np.zeros((_MU_NF, HIST_BINS), dtype=np.float32)
        self._music_acc   = np.zeros(HIST_BINS, dtype=np.float64)
        self._R_music     = (np.eye(_MU_M, dtype=np.complex128)[np.newaxis]
                             .repeat(_MU_NF, axis=0) * 1e-6)

        self._needle_deg    = 0.0
        self._needle_active = False

        # ML 상태
        self._ml_deg        = 0.0
        self._ml_active     = False
        self._ml_hist       = np.zeros(HIST_BINS, dtype=np.float64)

        self._rms_ema: float = 0.0

    def push_samples(self, mics: tuple):
        n = len(mics[0])
        if n == 0: return

        for ch in range(5):
            self._rings[ch] = np.roll(self._rings[ch], -n)
            self._rings[ch][-n:] = mics[ch]
        self._filled = min(self._filled + n, GCC_WIN)
        if self._filled < GCC_WIN:
            return

        self._music_joint *= HIST_DECAY
        self._music_acc   *= HIST_DECAY
        self._ml_hist     *= HIST_DECAY

        self._hop_ctr += 1
        if self._hop_ctr < GCC_HOP:
            return
        self._hop_ctr = 0

        rms = math.sqrt(
            float(np.mean(sum(self._rings[ch]**2 for ch in range(5)))) / 5
        )
        self._rms_ema = 0.9 * self._rms_ema + 0.1 * rms

        if rms >= ENERGY_GATE:
            # ── MUSIC 갱신 ──
            dR = np.zeros((_MU_NF, _MU_M, _MU_M), dtype=complex)
            for _s in range(_MU_N_SNAP):
                _sl = slice(_s * _MU_SEG_LEN, (_s + 1) * _MU_SEG_LEN)
                X_seg = np.array([
                    np.fft.rfft(
                        (self._rings[i][_sl] - float(np.mean(self._rings[i][_sl])))
                        * _MU_SEG_WIN, n=_N_FFT)
                    for i in MUSIC_MICS
                ])
                Xf_seg = X_seg[:, _MU_FMASK].T
                dR += Xf_seg[:, :, np.newaxis] * np.conj(Xf_seg[:, np.newaxis, :])
            dR /= _MU_N_SNAP
            self._R_music = (MUSIC_COV_ALPHA * self._R_music
                             + (1.0 - MUSIC_COV_ALPHA) * dR)

            spec_per_bin, spec_sum = music_broadband(self._R_music)
            self._music_joint += spec_per_bin
            s_max = float(spec_sum.max())
            if s_max > 1e-10:
                self._music_acc += spec_sum / s_max

            # ── ML 추론 ──
            if self._ml_infer is not None:
                try:
                    feat = compute_ml_features(self._rings)
                    ml_angle = self._ml_infer(feat)
                    ml_angle = float(np.clip(ml_angle, -90, 90))
                    bin_idx  = int(round(ml_angle + 90))
                    if 0 <= bin_idx <= 180:
                        self._ml_hist[bin_idx] += 1.0
                    self._ml_deg    = ml_angle
                    self._ml_active = True
                except Exception as e:
                    self._ml_active = False

        # MUSIC 바늘
        peaks = _find_peaks_srp(self._music_acc, n_peaks=1)
        if peaks:
            b, h = peaks[0]
            snr = h / (float(np.mean(self._music_acc)) + 1e-8)
            if snr >= NEEDLE_SNR:
                self._needle_deg    = _bin_to_angle(b)
                self._needle_active = True
            else:
                self._needle_active = False
        else:
            self._needle_active = False

        # ML 바늘: 히스토그램 피크 사용 (순간값보다 안정적)
        if self._ml_infer is not None:
            ml_peaks = _find_peaks_srp(self._ml_hist, n_peaks=1)
            if ml_peaks:
                b, h = ml_peaks[0]
                snr = h / (float(np.mean(self._ml_hist)) + 1e-8)
                if snr >= NEEDLE_SNR:
                    self._ml_deg    = _bin_to_angle(b)
                    self._ml_active = True
                else:
                    self._ml_active = False

    def paintEvent(self, event):
        p = QPainter(self)
        try: self._paint(p)
        finally: p.end()

    def _paint(self, p):
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(18, 18, 28))

        ML_L, ML_R, MT, MB = 46, 8, 20, 28
        mw = w - ML_L - ML_R
        mh = h - MT - MB
        if mw < 20 or mh < 20: return
        f_lo = float(_MU_FVEC[0])
        f_hi = float(_MU_FVEC[-1])

        # ── 히트맵 ──
        vmax = float(self._music_joint.max())
        norm = (self._music_joint / vmax).astype(np.float32) if vmax > 1e-8 \
               else self._music_joint.astype(np.float32)
        energy_gain = float(max(0.0, min(1.0, math.tanh(self._rms_ema / BRIGHTNESS_REF))))
        norm = (norm * energy_gain).astype(np.float32)
        lim_lo = int(max(0, min(180, 90 - ANGLE_LIMIT)))
        lim_hi = int(max(0, min(180, 90 + ANGLE_LIMIT)))
        mask_cols = np.zeros(HIST_BINS, dtype=np.float32)
        mask_cols[lim_lo:lim_hi + 1] = 1.0
        norm *= mask_cols[np.newaxis, :]
        rgb  = _plasma(np.flipud(norm))
        rgb  = np.ascontiguousarray(rgb)
        nf, na = rgb.shape[:2]
        qimg = QImage(rgb.tobytes(), na, nf, na * 3, QImage.Format_RGB888)
        p.drawImage(QRect(ML_L, MT, mw, mh), qimg)

        # ── 격자 & 축 ──
        p.setFont(QFont("Monospace", 8))
        fm = p.fontMetrics()
        for deg in (-60, -45, -30, 0, 30, 45, 60):
            fx    = (deg + 90) / 180.0
            x     = int(ML_L + fx * mw)
            alpha = 180 if deg == 0 else 80
            p.setPen(QPen(QColor(120, 120, 160, alpha), 1,
                          Qt.SolidLine if deg == 0 else Qt.DashLine))
            p.drawLine(x, MT, x, MT + mh)
            p.setPen(QPen(QColor(160, 160, 190), 1))
            p.drawLine(x, MT + mh, x, MT + mh + 4)
            lbl = f"{deg:+d}°" if deg != 0 else "0°"
            p.drawText(x - fm.horizontalAdvance(lbl) // 2, MT + mh + 14, lbl)
            p.drawLine(x, MT, x, MT - 4)
            p.drawText(x - fm.horizontalAdvance(lbl) // 2, MT - 5, lbl)

        for freq in (2000, 2500, 3000, 3500, 4000):
            if freq < f_lo or freq > f_hi: continue
            idx  = int(np.searchsorted(_MU_FVEC, freq))
            idx  = min(idx, len(_MU_FVEC) - 1)
            frac = 1.0 - idx / max(len(_MU_FVEC) - 1, 1)
            y    = int(MT + frac * mh)
            lbl  = f"{freq/1000:g}k"
            p.setPen(QPen(QColor(80, 80, 110, 120), 1, Qt.DashLine))
            p.drawLine(ML_L, y, ML_L + mw, y)
            p.setPen(QPen(QColor(160, 160, 190), 1))
            p.drawLine(ML_L - 4, y, ML_L, y)
            p.drawText(ML_L - 6 - fm.horizontalAdvance(lbl), y + 4, lbl)
            p.drawLine(ML_L + mw, y, ML_L + mw + 4, y)

        for lim in (ANGLE_LIMIT, -ANGLE_LIMIT):
            fx = (lim + 90) / 180.0
            x  = int(ML_L + fx * mw)
            p.setPen(QPen(QColor(255, 120, 30, 160), 1, Qt.DashLine))
            p.drawLine(x, MT, x, MT + mh)

        p.setPen(QPen(QColor(70, 70, 100), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(ML_L, MT, mw, mh)

        # ── MUSIC 바늘 (시안) ──
        if self._needle_active:
            ax = int(ML_L + (self._needle_deg + 90) / 180.0 * mw)
            p.setPen(QPen(NEEDLE_COLOR, 2))
            p.drawLine(ax, MT, ax, MT + mh)
            s = f"{self._needle_deg:+.1f}°"
            p.setFont(QFont("Monospace", 15, QFont.Bold))
            p.setPen(QPen(NEEDLE_COLOR, 1))
            fm2 = p.fontMetrics()
            lx  = int(max(ML_L, min(ML_L + mw - fm2.horizontalAdvance(s),
                                    ax - fm2.horizontalAdvance(s) // 2)))
            p.drawText(lx, MT + 16, s)

        # ── ML 바늘 (오렌지) ──
        if self._ml_active:
            ax = int(ML_L + (self._ml_deg + 90) / 180.0 * mw)
            p.setPen(QPen(ML_NEEDLE_COLOR, 2, Qt.DashLine))
            p.drawLine(ax, MT, ax, MT + mh)
            s = f"{self._ml_deg:+.1f}°"
            p.setFont(QFont("Monospace", 12, QFont.Bold))
            p.setPen(QPen(ML_NEEDLE_COLOR, 1))
            fm3 = p.fontMetrics()
            lx  = int(max(ML_L, min(ML_L + mw - fm3.horizontalAdvance(s),
                                    ax - fm3.horizontalAdvance(s) // 2)))
            # MUSIC 레이블 아래에 표시 (겹침 방지)
            p.drawText(lx, MT + mh - 8, s)

        # ── 범례 & 하단 레이블 ──
        p.setFont(QFont("Monospace", 8))
        p.setPen(QPen(QColor(110, 110, 150), 1))
        info = (f"MUSIC {MUSIC_F_LO/1000:.0f}k–{MUSIC_F_HI/1000:.0f}kHz  "
                f"M={_MU_M}  N_F={_MU_NF}  α={MUSIC_COV_ALPHA}  lim=±{ANGLE_LIMIT:.0f}°")
        fm4 = p.fontMetrics()
        p.drawText(w // 2 - fm4.horizontalAdvance(info) // 2, h - 6, info)

        # 범례
        leg_x = ML_L + 6
        leg_y = MT + mh - 22
        p.setPen(QPen(NEEDLE_COLOR, 2))
        p.drawLine(leg_x, leg_y, leg_x + 18, leg_y)
        p.setFont(QFont("Monospace", 8))
        p.setPen(QPen(NEEDLE_COLOR, 1))
        p.drawText(leg_x + 22, leg_y + 4, "MUSIC")
        if self._ml_infer is not None:
            p.setPen(QPen(ML_NEEDLE_COLOR, 2, Qt.DashLine))
            p.drawLine(leg_x + 80, leg_y, leg_x + 98, leg_y)
            p.setPen(QPen(ML_NEEDLE_COLOR, 1))
            f_range = f"ML ({ML_F_LO/1000:.0f}k–{ML_F_HI/1000:.0f}kHz)"
            p.drawText(leg_x + 102, leg_y + 4, f_range)


# ── AudioReader (spectrum.py 와 동일) ─────────────────────────────────────────

class AudioReader(QThread):
    def __init__(self, q):
        super().__init__()
        self.q = q
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()
        self.wait(600)

    def run(self):
        while not self._stop.is_set():
            try:
                raw     = bytes(ep_in.read(USB_READ, timeout=200))
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                self.q.put((
                    samples[0::5],
                    samples[1::5],
                    samples[2::5],
                    samples[3::5],
                    samples[4::5],
                ))
            except Exception:
                pass


# ── MainWindow ────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self, q, ml_infer_fn):
        super().__init__()
        self.q = q
        ml_tag = "ML+MUSIC" if ml_infer_fn else "MUSIC only"
        self.setWindowTitle(f"RP2040 INMP441 ×5  |  DoA [{ml_tag}]  |  16kHz")
        self.setStyleSheet("background-color: #12121c;")

        self.spec_1 = SpectrumWidget("Mic1 (-35.6mm)")
        self.spec_2 = SpectrumWidget("Mic2 (-17.8mm)")
        self.spec_3 = SpectrumWidget("Mic3 (  0.0mm) [origin]")
        self.spec_4 = SpectrumWidget("Mic4 (+17.8mm)")
        self.spec_5 = SpectrumWidget("Mic5 (+33.0mm)")
        self.doa    = JointMapWidget(ml_infer_fn)

        spec_top = QWidget()
        hl_top = QHBoxLayout(spec_top)
        hl_top.setContentsMargins(0, 0, 0, 0); hl_top.setSpacing(2)
        hl_top.addWidget(self.spec_1, stretch=1)
        hl_top.addWidget(self.spec_2, stretch=1)
        hl_top.addWidget(self.spec_3, stretch=1)

        spec_bot = QWidget()
        hl_bot = QHBoxLayout(spec_bot)
        hl_bot.setContentsMargins(0, 0, 0, 0); hl_bot.setSpacing(2)
        hl_bot.addWidget(self.spec_4, stretch=1)
        hl_bot.addWidget(self.spec_5, stretch=1)
        hl_bot.addStretch(1)

        container = QWidget()
        vl = QVBoxLayout(container)
        vl.setContentsMargins(0, 0, 0, 0); vl.setSpacing(2)
        vl.addWidget(spec_top, stretch=2)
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
            mics = self.q.get_nowait()
            self.spec_1.push_samples(mics[0])
            self.spec_2.push_samples(mics[1])
            self.spec_3.push_samples(mics[2])
            self.spec_4.push_samples(mics[3])
            self.spec_5.push_samples(mics[4])
            self.doa.push_samples(mics)
            updated = True
        if updated:
            self.spec_1.update(); self.spec_2.update(); self.spec_3.update()
            self.spec_4.update(); self.spec_5.update(); self.doa.update()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default="models/doa_mlp.pt",
                        help="ML 모델 경로 (기본: models/doa_mlp.pt)")
    args = parser.parse_args()

    ml_infer_fn = _load_ml_model(args.model)

    app    = QApplication(sys.argv)
    q      = queue.Queue(maxsize=128)
    reader = AudioReader(q)
    reader.start()
    app.aboutToQuit.connect(reader.stop)
    win = MainWindow(q, ml_infer_fn)
    win.show()
    sys.exit(app.exec_())

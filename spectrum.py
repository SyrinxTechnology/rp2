import sys
import math
import queue
import threading

import numpy as np
import usb.core, usb.util
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout,
                              QHBoxLayout, QWidget)
from PyQt5.QtCore import QTimer, Qt, QPoint
from PyQt5.QtGui import (QPainter, QColor, QPen, QFont,
                         QLinearGradient, QBrush, QPolygon)

# ── 기본 상수 ──────────────────────────────────────────────────────────────────
SAMPLE_RATE  = 48000
FFT_SIZE     = 2048
BUF_SAMPLES  = 48           # ISO 펌웨어 버퍼 크기 (1ms @ 48kHz)
USB_READ     = BUF_SAMPLES * 2 * 2   # 192 bytes

# ── DoA / GCC 파라미터 ─────────────────────────────────────────────────────────
MIC_DIST_M  = 0.094                           # 마이크 간격 9.4 cm
SOUND_SPEED = 343.0
MAX_LAG     = int(math.ceil(MIC_DIST_M / SOUND_SPEED * SAMPLE_RATE))  # ≈ 14

GCC_WIN     = 2048   # GCC 창 크기 (~42 ms) — SNR과 반응속도의 균형점
GCC_HOP     = 4      # 매 4 패킷(4 ms)마다 GCC 계산
MAX_TRACKS  = 1      # 동시 추적 음원 수

HIST_BINS   = 181    # SRP 히스토그램: 1° 빈, -90°~+90°
HIST_DECAY  = 0.997  # 빈당 감쇠
ENERGY_GATE = 30.0   # RMS < 이 값이면 GCC 스킵 (보수적으로 낮춤)

ASSOC_GATE    = 5.0  # 트랙 연결 최대 거리 (샘플 단위 τ)
TRACK_MAX_AGE = 500  # 미갱신 허용 스텝 수 (500 × 4ms = 2 s)
CONFIRM_HITS  = 2    # confirmed 트랙 최소 관측 횟수

TRACK_COLORS = [QColor(255, 210, 0), QColor(0, 220, 220)]   # 노랑, 시안

# ── USB 연결 ──────────────────────────────────────────────────────────────────
dev = usb.core.find(idVendor=0xCafe, idProduct=0x4020)
if dev is None:
    print("USB 장치 없음"); sys.exit(1)
dev.set_configuration()
ep_in = [e for cfg in dev for intf in cfg for e in intf
         if usb.util.endpoint_direction(e.bEndpointAddress) == usb.util.ENDPOINT_IN][0]


# ── GCC-PHAT 코어 ─────────────────────────────────────────────────────────────

def _gcc_phat_cc(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """GCC-PHAT 교차상관 배열 반환 (길이 2*MAX_LAG+1)."""
    n     = len(x1)
    n_fft = 1 << int(math.ceil(math.log2(2 * n - 1)))
    X1 = np.fft.rfft(x1, n=n_fft)
    X2 = np.fft.rfft(x2, n=n_fft)
    G  = X1 * np.conj(X2)
    G /= (np.abs(G) + 1e-8)
    cc = np.fft.irfft(G, n=n_fft)
    return np.concatenate([cc[-MAX_LAG:], cc[:MAX_LAG + 1]])


def _parabolic(cc: np.ndarray, i: int) -> float:
    """피크 주변 3점 포물선 보간으로 서브샘플 오프셋 반환."""
    if 0 < i < len(cc) - 1:
        a, b, c = cc[i-1], cc[i], cc[i+1]
        d = a - 2*b + c
        return float(np.clip(0.5*(a - c) / (d if abs(d) > 1e-10 else 1e-10), -0.5, 0.5))
    return 0.0


def _find_peaks(cc: np.ndarray, n_peaks: int = 2, min_sep: int = 3) -> list:
    """cc에서 상위 n_peaks 피크 추출. 반환: [(tau_frac, height), ...]"""
    work = cc.copy()
    out  = []
    for _ in range(n_peaks):
        i = int(np.argmax(work))
        h = float(work[i])
        if h <= 0:
            break
        tau = (i - MAX_LAG) + _parabolic(cc, i)
        out.append((tau, h))
        work[max(0, i - min_sep): min(len(work), i + min_sep + 1)] = -np.inf
    return out


def _tau_to_angle(tau: float) -> float:
    sin_val = float(np.clip(tau * SOUND_SPEED / (MIC_DIST_M * SAMPLE_RATE), -1.0, 1.0))
    return math.degrees(math.asin(sin_val))


# ── Kalman 필터 (스칼라 랜덤워크) ─────────────────────────────────────────────

class _KalmanTau:
    __slots__ = ('tau', 'P', 'Q', 'R')

    def __init__(self, tau0: float):
        self.tau = float(tau0)
        self.P   = 2.0    # 초기 분산 (samples²)
        self.Q   = 0.10   # 프로세스 노이즈 (이동 속도 허용폭)
        self.R   = 1.0    # 측정 노이즈 (GCC_WIN 축소로 노이즈 증가 반영)

    def predict(self):
        self.P += self.Q

    def update(self, z: float):
        K = self.P / (self.P + self.R)
        self.tau += K * (z - self.tau)
        self.P   *= (1.0 - K)


# ── 단일 음원 트랙 ─────────────────────────────────────────────────────────────

class _Track:
    __slots__ = ('kf', 'age', 'hits', 'strength')

    def __init__(self, tau: float, height: float):
        self.kf       = _KalmanTau(tau)
        self.age      = 0
        self.hits     = 1
        self.strength = float(height)

    def predict(self):
        self.kf.predict()
        self.age += 1

    def update(self, tau: float, height: float):
        self.kf.update(tau)
        self.age      = 0
        self.hits    += 1
        self.strength = 0.85 * self.strength + 0.15 * height

    @property
    def tau(self) -> float:   return self.kf.tau
    @property
    def angle(self) -> float: return _tau_to_angle(self.kf.tau)
    @property
    def confirmed(self) -> bool: return self.hits >= CONFIRM_HITS
    @property
    def alive(self) -> bool:     return self.age < TRACK_MAX_AGE


# ── SpectrumWidget ─────────────────────────────────────────────────────────────

class SpectrumWidget(QWidget):
    def __init__(self, label: str):
        super().__init__()
        self.label = label
        self.setMinimumSize(900, 200)

        self.freqs   = np.fft.rfftfreq(FFT_SIZE, d=1.0 / SAMPLE_RATE)
        self.n_bins  = len(self.freqs)
        self.mag_db  = np.full(self.n_bins, -90.0)
        self.peak_db = np.full(self.n_bins, -90.0)
        self.peak_decay = 0.5

        self.ring   = np.zeros(FFT_SIZE, dtype=np.float32)
        self.window = np.hanning(FFT_SIZE).astype(np.float32)

        self.bg      = QColor(18, 18, 28)
        self.grid_c  = QColor(50, 50, 70)
        self.bar_top = QColor(0, 220, 180)
        self.bar_bot = QColor(0, 80, 200)
        self.peak_c  = QColor(255, 80, 80)

    def push_samples(self, samples: np.ndarray):
        n = len(samples)
        if n == 0:
            return
        if n >= FFT_SIZE:
            samples = samples[-FFT_SIZE:]
            n = FFT_SIZE
        self.ring = np.roll(self.ring, -n)
        self.ring[-n:] = samples

        windowed = self.ring * self.window
        fft_out  = np.abs(np.fft.rfft(windowed)) / FFT_SIZE
        fft_out  = np.maximum(fft_out, 1e-6)
        new_db   = 20.0 * np.log10(fft_out / 32768.0)

        alpha_rise, alpha_fall = 0.6, 0.15
        mask = new_db > self.mag_db
        self.mag_db = np.where(mask,
                               alpha_rise * new_db + (1 - alpha_rise) * self.mag_db,
                               alpha_fall * new_db + (1 - alpha_fall) * self.mag_db)
        self.peak_db = np.maximum(self.peak_db - self.peak_decay, self.mag_db)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, self.bg)

        mx, my, mb = 60, 18, 26
        pw = w - mx - 10
        ph = h - my - mb
        db_min, db_max = -90.0, 0.0

        p.setFont(QFont("Monospace", 8))
        for db in range(0, -100, -10):
            y = my + int((db_max - db) / (db_max - db_min) * ph)
            p.setPen(QPen(self.grid_c, 1))
            p.drawLine(mx, y, mx + pw, y)
            p.setPen(QPen(QColor(160, 160, 180), 1))
            p.drawText(2, y + 4, f"{db:3d}")

        for freq in [100, 200, 500, 1000, 2000, 4000, 8000, 12000, 16000, 20000]:
            if freq >= SAMPLE_RATE // 2:
                break
            x = mx + int(freq / (SAMPLE_RATE / 2) * pw)
            p.setPen(QPen(self.grid_c, 1))
            p.drawLine(x, my, x, my + ph)
            lbl = f"{freq//1000}k" if freq >= 1000 else str(freq)
            p.setPen(QPen(QColor(160, 160, 180), 1))
            p.drawText(x - 12, h - 4, lbl)

        bin_w = max(1, pw // self.n_bins)
        grad  = QLinearGradient(0, my, 0, my + ph)
        grad.setColorAt(0.0, self.bar_top)
        grad.setColorAt(1.0, self.bar_bot)
        p.setBrush(QBrush(grad))
        p.setPen(Qt.NoPen)
        for i in range(self.n_bins):
            x     = mx + int(i / self.n_bins * pw)
            db    = float(np.clip(self.mag_db[i], db_min, db_max))
            bar_h = min(int((db_max - db) / (db_max - db_min) * ph), ph)
            p.drawRect(x, my + ph - (ph - bar_h), bin_w - 1, ph - bar_h)

        p.setPen(QPen(self.peak_c, 1))
        for i in range(self.n_bins - 1):
            x1 = mx + int(i / self.n_bins * pw)
            x2 = mx + int((i + 1) / self.n_bins * pw)
            y1 = my + int((db_max - float(np.clip(self.peak_db[i],   db_min, db_max))) / (db_max - db_min) * ph)
            y2 = my + int((db_max - float(np.clip(self.peak_db[i+1], db_min, db_max))) / (db_max - db_min) * ph)
            p.drawLine(x1, y1, x2, y2)

        peak_val = float(np.max(self.mag_db))
        p.setPen(QPen(QColor(255, 255, 100), 1))
        p.setFont(QFont("Monospace", 9))
        p.drawText(mx + 10, my + 14, f"{self.label}  Peak: {peak_val:.1f} dBFS")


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


# ── DoAWidget (다중 음원 추적) ─────────────────────────────────────────────────

class DoAWidget(QWidget):
    """
    반원형 DoA 게이지 — 최대 MAX_TRACKS 개 음원 동시 추적.

    처리 흐름
    ---------
    1. 512샘플(10ms) 슬라이딩 링버퍼에 오디오 누적
    2. 매 GCC_HOP 패킷(3ms)마다 GCC-PHAT 계산 → 상위 2 피크 추출
    3. 각 피크를 기존 Kalman 트랙에 최근접 연결 (greedy, ASSOC_GATE 이내)
    4. 미연결 피크 → 신규 트랙 생성 (MAX_TRACKS 이하)
    5. TRACK_MAX_AGE 스텝 이상 미갱신 트랙 삭제
    6. SRP 히스토그램 누적 → 지속 음원 배경 히트맵으로 표시
    """

    def __init__(self):
        super().__init__()
        self.setMinimumSize(900, 230)

        self._ring_a   = np.zeros(GCC_WIN, dtype=np.float32)
        self._ring_b   = np.zeros(GCC_WIN, dtype=np.float32)
        self._filled   = 0
        self._hop_ctr  = 0
        self._tracks: list[_Track]  = []
        self._srp_hist = np.zeros(HIST_BINS, dtype=np.float32)

        self.bg     = QColor(18, 18, 28)
        self.arc_c  = QColor(60, 60, 80)
        self.tick_c = QColor(100, 100, 130)
        self.zero_c = QColor(80, 80, 100)

    # ── 데이터 입력 ──────────────────────────────────────────────────────────

    def push_samples(self, left: np.ndarray, right: np.ndarray):
        n = len(left)
        if n == 0:
            return

        self._ring_a = np.roll(self._ring_a, -n)
        self._ring_b = np.roll(self._ring_b, -n)
        self._ring_a[-n:] = left
        self._ring_b[-n:] = right
        self._filled = min(self._filled + n, GCC_WIN)

        if self._filled < GCC_WIN:
            return

        # 히스토그램 감쇠 (매 패킷)
        self._srp_hist *= HIST_DECAY

        # GCC 계산 주기 제어
        self._hop_ctr += 1
        if self._hop_ctr < GCC_HOP:
            for t in self._tracks:
                t.predict()
            self._tracks = [t for t in self._tracks if t.alive]
            return
        self._hop_ctr = 0

        # 트랙 예측
        for t in self._tracks:
            t.predict()
        self._tracks = [t for t in self._tracks if t.alive]

        # 에너지 게이팅
        rms = math.sqrt(float(np.mean(self._ring_a**2 + self._ring_b**2)) / 2)
        if rms < ENERGY_GATE:
            return

        # GCC-PHAT → 상위 2 피크
        cc    = _gcc_phat_cc(self._ring_a, self._ring_b)
        peaks = _find_peaks(cc, n_peaks=MAX_TRACKS)
        if not peaks:
            return

        # SRP 히스토그램 업데이트
        for tau, h in peaks:
            b = int(np.clip(round(_tau_to_angle(tau) + 90), 0, HIST_BINS - 1))
            self._srp_hist[b] += h

        # 피크 → 트랙 연결 (greedy 최근접 τ)
        used: set[int] = set()
        for t in self._tracks:
            best_i, best_d = None, ASSOC_GATE
            for i, (tau, h) in enumerate(peaks):
                if i in used:
                    continue
                d = abs(tau - t.tau)
                if d < best_d:
                    best_d, best_i = d, i
            if best_i is not None:
                t.update(*peaks[best_i])
                used.add(best_i)

        # 미연결 피크 → 신규 트랙
        for i, (tau, h) in enumerate(peaks):
            if i not in used and len(self._tracks) < MAX_TRACKS:
                self._tracks.append(_Track(tau, h))

    # ── 그리기 헬퍼 ──────────────────────────────────────────────────────────

    @staticmethod
    def _needle(p: QPainter, cx: int, cy: int, r: int,
                angle_deg: float, color: QColor, scale: float = 1.0):
        na   = math.radians(90 - angle_deg)
        tr   = r * 0.88 * scale
        nx   = int(cx + tr * math.cos(na))
        ny   = int(cy - tr * math.sin(na))
        perp = na + math.pi / 2
        hw   = max(3, int(6 * scale))
        bl   = QPoint(int(cx + hw * math.cos(perp)), int(cy - hw * math.sin(perp)))
        br   = QPoint(int(cx - hw * math.cos(perp)), int(cy + hw * math.sin(perp)))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(color))
        p.drawPolygon(QPolygon([bl, br, QPoint(nx, ny)]))

    # ── paintEvent ───────────────────────────────────────────────────────────

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, self.bg)

        cx = w // 2
        cy = h - 22
        r  = min(cx - 70, cy - 30)
        if r < 40:
            return

        # ── SRP 히스토그램 히트맵 (호 바깥쪽 방사형 막대) ──
        hist_max = float(np.max(self._srp_hist))
        if hist_max > 1e-6:
            for b in range(HIST_BINS):
                v = float(self._srp_hist[b]) / hist_max
                if v < 0.06:
                    continue
                deg = b - 90
                sa  = math.radians(90 - deg)
                r0  = r + 4
                r1  = r0 + int(16 * v)
                p.setPen(QPen(QColor(60, 130, 255, int(40 + 180 * v)), 2))
                p.drawLine(int(cx + r0*math.cos(sa)), int(cy - r0*math.sin(sa)),
                           int(cx + r1*math.cos(sa)), int(cy - r1*math.sin(sa)))

        # ── 반원 호 ──
        p.setPen(QPen(self.arc_c, 2))
        p.setBrush(Qt.NoBrush)
        p.drawArc(cx - r, cy - r, 2*r, 2*r, 0, 180 * 16)

        # ── 눈금 & 레이블 ──
        ticks = [(-90, "-90°"), (-60, "-60°"), (-45, ""),
                 (-30, "-30°"), (0, "0°"), (30, "30°"),
                 (45, ""), (60, "60°"), (90, "90°")]
        p.setFont(QFont("Monospace", 8))
        for deg, lbl in ticks:
            sa = math.radians(90 - deg)
            ix = int(cx + r * math.cos(sa));  iy = int(cy - r * math.sin(sa))
            p.setPen(QPen(self.tick_c, 1))
            p.drawLine(ix, iy, int(cx + (r+10)*math.cos(sa)), int(cy - (r+10)*math.sin(sa)))
            if lbl:
                p.setPen(QPen(QColor(160, 160, 190), 1))
                p.drawText(int(cx + (r+22)*math.cos(sa)) - 14,
                           int(cy - (r+22)*math.sin(sa)) + 5, lbl)

        # ── 0° 기준선 ──
        p.setPen(QPen(self.zero_c, 1, Qt.DashLine))
        p.drawLine(cx, cy, cx, cy - r)

        # ── 바늘: unconfirmed(희미) → confirmed(밝음) 순서로 그림 ──
        for t in self._tracks:
            if t.confirmed:
                continue
            idx = self._tracks.index(t) % len(TRACK_COLORS)
            c   = TRACK_COLORS[idx]
            self._needle(p, cx, cy, r, t.angle,
                         QColor(c.red()//3, c.green()//3, c.blue()//3), scale=0.55)

        for t in self._tracks:
            if not t.confirmed:
                continue
            idx = self._tracks.index(t) % len(TRACK_COLORS)
            self._needle(p, cx, cy, r, t.angle, TRACK_COLORS[idx])

        # ── 중심 허브 ──
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor(100, 100, 120)))
        p.drawEllipse(cx - 7, cy - 7, 14, 14)

        # ── confirmed 트랙 각도 숫자 ──
        confirmed = [t for t in self._tracks if t.confirmed]
        p.setFont(QFont("Monospace", 22, QFont.Bold))
        fm = p.fontMetrics()
        label_y = cy - r // 2
        for i, t in enumerate(confirmed):
            idx = self._tracks.index(t) % len(TRACK_COLORS)
            p.setPen(QPen(TRACK_COLORS[idx], 1))
            s    = f"{t.angle:+.1f}°"
            xoff = (i - (len(confirmed) - 1) / 2.0) * 160
            p.drawText(cx + int(xoff) - fm.horizontalAdvance(s) // 2, label_y, s)

        # ── 하단 정보줄 ──
        n_all  = len(self._tracks)
        n_conf = len(confirmed)
        p.setFont(QFont("Monospace", 9))
        p.setPen(QPen(QColor(140, 140, 170), 1))
        info = (f"tracks={n_all}  confirmed={n_conf}  "
                f"win={GCC_WIN}samp({GCC_WIN*1000//SAMPLE_RATE}ms)  "
                f"hop={GCC_HOP*BUF_SAMPLES*1000//SAMPLE_RATE}ms  "
                f"max_lag=±{MAX_LAG}  d={MIC_DIST_M*100:.1f}cm")
        fm2 = p.fontMetrics()
        p.drawText(cx - fm2.horizontalAdvance(info)//2, h - 4, info)

        # ── Mic 레이블 ──
        p.setFont(QFont("Monospace", 9))
        p.setPen(QPen(QColor(0, 180, 140), 1))
        p.drawText(10, cy + 4, "◀ Mic A")
        p.setPen(QPen(QColor(180, 100, 220), 1))
        p.drawText(w - 70, cy + 4, "Mic B ▶")


# ── AudioReader ────────────────────────────────────────────────────────────────

class AudioReader(threading.Thread):
    def __init__(self, q: queue.Queue):
        super().__init__(daemon=True)
        self.q = q

    def run(self):
        while True:
            try:
                raw     = bytes(ep_in.read(USB_READ, timeout=200))
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                self.q.put((samples[0::2], samples[1::2]))
            except Exception:
                pass


# ── MainWindow ────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self, q: queue.Queue):
        super().__init__()
        self.q = q
        self.setWindowTitle("RP2040 INMP441 ×2  |  Multi-Source DoA  |  48kHz")
        self.setStyleSheet("background-color: #12121c;")

        self.spec_a = SpectrumWidget("Ch.A (Mic A / Left)")
        self.spec_b = SpectrumWidget("Ch.B (Mic B / Right)")
        self.wave_a = WaveformWidget("Ch.A")
        self.wave_b = WaveformWidget("Ch.B")
        self.doa    = DoAWidget()

        wave_row = QWidget()
        hl = QHBoxLayout(wave_row)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(2)
        hl.addWidget(self.wave_a)
        hl.addWidget(self.wave_b)

        container = QWidget()
        vl = QVBoxLayout(container)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(2)
        vl.addWidget(self.spec_a, stretch=2)
        vl.addWidget(self.spec_b, stretch=2)
        vl.addWidget(wave_row,    stretch=2)
        vl.addWidget(self.doa,    stretch=3)
        self.setCentralWidget(container)
        self.resize(980, 960)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def update_frame(self):
        updated = False
        while not self.q.empty():
            left, right = self.q.get_nowait()
            self.spec_a.push_samples(left)
            self.spec_b.push_samples(right)
            self.wave_a.push_samples(left)
            self.wave_b.push_samples(right)
            self.doa.push_samples(left, right)
            updated = True
        if updated:
            self.spec_a.update()
            self.spec_b.update()
            self.wave_a.update()
            self.wave_b.update()
            self.doa.update()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    q   = queue.Queue(maxsize=128)
    AudioReader(q).start()
    win = MainWindow(q)
    win.show()
    sys.exit(app.exec_())

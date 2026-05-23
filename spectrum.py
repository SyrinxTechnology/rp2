import sys
import numpy as np
import threading
import queue

import usb.core, usb.util
from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QLabel
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QPainter, QColor, QPen, QFont, QLinearGradient, QBrush

SAMPLE_RATE = 48000
FFT_SIZE    = 2048       # ~43ms 윈도우, 주파수 해상도 23 Hz/bin
OVERLAP     = FFT_SIZE // 2
BUF_SAMPLES = 256        # 펌웨어 버퍼 크기 (int16)
USB_READ    = BUF_SAMPLES * 2  # 512 바이트

# USB 연결
dev = usb.core.find(idVendor=0xCafe, idProduct=0x4020)
if dev is None:
    print("USB 장치 없음"); sys.exit(1)
dev.set_configuration()
ep_in = [e for cfg in dev for intf in cfg for e in intf
         if usb.util.endpoint_direction(e.bEndpointAddress) == usb.util.ENDPOINT_IN][0]


class AudioReader(threading.Thread):
    """백그라운드에서 USB bulk 읽기"""
    def __init__(self, q: queue.Queue):
        super().__init__(daemon=True)
        self.q = q

    def run(self):
        while True:
            try:
                raw = bytes(ep_in.read(USB_READ, timeout=200))
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                self.q.put(samples)
            except Exception:
                pass


class SpectrumWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(900, 500)

        self.freqs   = np.fft.rfftfreq(FFT_SIZE, d=1.0 / SAMPLE_RATE)
        self.n_bins  = len(self.freqs)
        self.mag_db  = np.full(self.n_bins, -90.0)
        self.peak_db = np.full(self.n_bins, -90.0)
        self.peak_decay = 0.5   # dB/frame 피크 감쇠

        self.ring = np.zeros(FFT_SIZE, dtype=np.float32)
        self.window = np.hanning(FFT_SIZE).astype(np.float32)

        # 색상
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

        # 스무딩: 올라갈 땐 빠르게, 내려갈 땐 느리게
        alpha_rise = 0.6
        alpha_fall = 0.15
        mask = new_db > self.mag_db
        self.mag_db = np.where(mask,
                               alpha_rise * new_db + (1 - alpha_rise) * self.mag_db,
                               alpha_fall * new_db + (1 - alpha_fall) * self.mag_db)

        # 피크 홀드
        self.peak_db = np.maximum(self.peak_db - self.peak_decay, self.mag_db)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        w, h = self.width(), self.height()

        # 배경
        p.fillRect(0, 0, w, h, self.bg)

        # 마진
        mx, my, mb = 60, 20, 40
        pw = w - mx - 10
        ph = h - my - mb

        # dB 범위
        db_min, db_max = -90.0, 0.0

        # 그리드 & Y 눈금
        p.setPen(QPen(self.grid_c, 1))
        font = QFont("Monospace", 8)
        p.setFont(font)
        for db in range(0, -100, -10):
            y = my + int((db_max - db) / (db_max - db_min) * ph)
            p.setPen(QPen(self.grid_c, 1))
            p.drawLine(mx, y, mx + pw, y)
            p.setPen(QPen(QColor(160, 160, 180), 1))
            p.drawText(2, y + 4, f"{db:3d}")

        # X 눈금 (주파수)
        p.setPen(QPen(QColor(160, 160, 180), 1))
        for freq in [100, 200, 500, 1000, 2000, 4000, 8000, 12000, 16000, 20000]:
            if freq >= SAMPLE_RATE // 2:
                break
            x = mx + int(freq / (SAMPLE_RATE / 2) * pw)
            p.setPen(QPen(self.grid_c, 1))
            p.drawLine(x, my, x, my + ph)
            label = f"{freq//1000}k" if freq >= 1000 else str(freq)
            p.setPen(QPen(QColor(160, 160, 180), 1))
            p.drawText(x - 12, h - 6, label)

        # 축 레이블
        p.setPen(QPen(QColor(200, 200, 220), 1))
        p.drawText(mx // 2 - 8, my + ph // 2, "dB")
        p.drawText(mx + pw // 2 - 20, h - 2, "Hz")

        # 스펙트럼 바
        bin_w = max(1, pw // self.n_bins)
        grad = QLinearGradient(0, my, 0, my + ph)
        grad.setColorAt(0.0, self.bar_top)
        grad.setColorAt(1.0, self.bar_bot)
        brush = QBrush(grad)
        p.setBrush(brush)
        p.setPen(Qt.NoPen)

        for i in range(self.n_bins):
            x = mx + int(i / self.n_bins * pw)
            db = float(np.clip(self.mag_db[i], db_min, db_max))
            bar_h = int((db_max - db) / (db_max - db_min) * ph)
            bar_h = min(bar_h, ph)
            p.drawRect(x, my + ph - (ph - bar_h), bin_w - 1, ph - bar_h)

        # 피크 라인
        p.setPen(QPen(self.peak_c, 1))
        for i in range(self.n_bins - 1):
            x1 = mx + int(i / self.n_bins * pw)
            x2 = mx + int((i + 1) / self.n_bins * pw)
            db1 = float(np.clip(self.peak_db[i], db_min, db_max))
            db2 = float(np.clip(self.peak_db[i + 1], db_min, db_max))
            y1 = my + int((db_max - db1) / (db_max - db_min) * ph)
            y2 = my + int((db_max - db2) / (db_max - db_min) * ph)
            p.drawLine(x1, y1, x2, y2)

        # 현재 dBFS (최대값)
        peak_val = float(np.max(self.mag_db))
        p.setPen(QPen(QColor(255, 255, 100), 1))
        p.setFont(QFont("Monospace", 10))
        p.drawText(mx + 10, my + 20, f"Peak: {peak_val:.1f} dBFS")
        p.drawText(mx + 10, my + 36, f"Nyquist: {SAMPLE_RATE//2} Hz   FFT: {FFT_SIZE} pts")


# 파형 트리거 캡처 크기: 50ms
WAVE_DISP  = int(SAMPLE_RATE * 0.05)   # 표시 샘플 수 (50ms)
# 링버퍼는 트리거 탐색용으로 표시 크기의 4배 유지
WAVE_BUF   = WAVE_DISP * 4


WAVE_HOLDOFF = int(SAMPLE_RATE * 0.20)   # 포착 후 200ms 동안 재트리거 금지


class WaveformWidget(QWidget):
    """오실로스코프 스타일: 상승 영점교차 트리거 + holdoff"""
    def __init__(self):
        super().__init__()
        self.setMinimumSize(900, 160)
        self.ring     = np.zeros(WAVE_BUF, dtype=np.float32)
        self.snapshot = np.zeros(WAVE_DISP, dtype=np.float32)
        self._holdoff = 0          # holdoff 남은 샘플 수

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

        # holdoff 카운트다운
        self._holdoff -= n
        if self._holdoff > 0:
            return  # 아직 대기 중

        # 상승 영점교차 트리거 탐색
        search = self.ring[-(WAVE_DISP * 2):-WAVE_DISP]
        threshold = max(float(np.std(self.ring)) * 0.15, 30.0)
        trig_idx = None
        for i in range(1, len(search)):
            if search[i - 1] < -threshold and search[i] >= -threshold:
                trig_idx = i
                break

        if trig_idx is not None:
            start = len(self.ring) - (WAVE_DISP * 2) + trig_idx
            end   = start + WAVE_DISP
            if end <= len(self.ring):
                self.snapshot = self.ring[start:end].copy()
                self._holdoff = WAVE_HOLDOFF   # 포착 성공 → holdoff 시작
        else:
            # 트리거 미검출: 강제 갱신하고 짧은 holdoff
            self.snapshot = self.ring[-WAVE_DISP:].copy()
            self._holdoff = WAVE_HOLDOFF

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, self.bg)

        mx, my, mb = 60, 10, 24
        pw = w - mx - 10
        ph = h - my - mb
        amp_max = 32768.0
        disp_ms = WAVE_DISP * 1000 // SAMPLE_RATE

        # Y 눈금
        p.setFont(QFont("Monospace", 8))
        for val, label in [(32768, "+32k"), (16384, "+16k"), (0, "   0"),
                           (-16384, "-16k"), (-32768, "-32k")]:
            y = my + int((1.0 - (val + amp_max) / (2 * amp_max)) * ph)
            p.setPen(QPen(self.zero_c if val == 0 else self.grid_c, 1))
            p.drawLine(mx, y, mx + pw, y)
            p.setPen(QPen(QColor(160, 160, 180), 1))
            p.drawText(2, y + 4, label)

        # X 눈금 (시간)
        for i in range(5):
            ms = i * disp_ms // 4
            x  = mx + int(i / 4 * pw)
            p.setPen(QPen(self.grid_c, 1))
            p.drawLine(x, my, x, my + ph)
            p.setPen(QPen(QColor(160, 160, 180), 1))
            p.drawText(x - 8, h - 4, f"{ms}ms")

        # 트리거 레벨 표시 (영점 = 중앙)
        ytrig = my + ph // 2
        p.setPen(QPen(self.trig_c, 1, Qt.DashLine))
        p.drawLine(mx, ytrig, mx + 12, ytrig)

        # 파형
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

        # RMS 표시
        rms = float(np.sqrt(np.mean(self.snapshot ** 2)))
        db  = 20 * np.log10(max(rms, 1) / 32768.0)
        p.setPen(QPen(QColor(255, 255, 100), 1))
        p.setFont(QFont("Monospace", 9))
        p.drawText(mx + 10, my + 14,
                   f"RMS: {rms:.0f}  ({db:.1f} dBFS)   trig: rising 0-cross   {disp_ms}ms/div")


class MainWindow(QMainWindow):
    def __init__(self, q: queue.Queue):
        super().__init__()
        self.q = q
        self.setWindowTitle("RP2040 INMP441  |  스펙트럼 + 파형  |  48kHz")
        self.setStyleSheet("background-color: #12121c;")

        self.spec = SpectrumWidget()
        self.wave = WaveformWidget()

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.spec, stretch=3)
        layout.addWidget(self.wave, stretch=1)
        self.setCentralWidget(container)
        self.resize(960, 720)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)   # ~33 fps

    def update_frame(self):
        updated = False
        while not self.q.empty():
            samples = self.q.get_nowait()
            self.spec.push_samples(samples)
            self.wave.push_samples(samples)
            updated = True
        if updated:
            self.spec.update()
            self.wave.update()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    q   = queue.Queue(maxsize=64)
    reader = AudioReader(q)
    reader.start()

    win = MainWindow(q)
    win.show()
    sys.exit(app.exec_())

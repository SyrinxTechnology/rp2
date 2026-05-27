"""
ML DoA 학습용 데이터 수집기
============================
사용법:
  uv run collect_doa.py <각도> [--sec 초] [--out 디렉터리]

예시:
  uv run collect_doa.py 0    --sec 8   # 정면(0도) 8초
  uv run collect_doa.py 30   --sec 8   # 오른쪽 30도 8초
  uv run collect_doa.py -30  --sec 8   # 왼쪽 -30도 8초

저장 형식:
  data/doa_ml/angle_{각도:+04d}_{HHMMSS}.npz
  .npz 내용:
    features  : (N_samples, N_F * 30)  float32  — 각 bin의 SCM 상삼각 실/허수
    angle_deg : scalar                 float32  — 레이블 (도)
    n_mics    : scalar                 int       — 5
    n_freq    : scalar                 int       — N_F

권장 수집 계획 (9개 각도 × 8초 = 총 72초):
  -80, -60, -40, -20, 0, +20, +40, +60, +80 도
"""

import argparse, math, os, sys, time
from datetime import datetime

import numpy as np
import usb.core, usb.util

# ── 파라미터 (spectrum.py 와 동일) ──────────────────────────────────────────
SAMPLE_RATE  = 16000
BUF_SAMPLES  = 16
USB_READ     = BUF_SAMPLES * 5 * 2   # 160 bytes
PITCH        = 0.00254
MIC_POSITIONS = np.array([
    [-14, 0], [-7, 0], [0, 0], [+7, 0], [+13, 0],
], dtype=float) * PITCH
N_MICS = 5

SOUND_SPEED  = 343.0
GCC_WIN      = 512   # 32ms 창 (spectrum.py 와 동일)
N_SNAP       = 2     # 세그먼트 수 (spectrum.py 와 동일)
SEG_LEN      = GCC_WIN // N_SNAP  # 256 samples

# ML용 주파수 범위: 고전 MUSIC(2000Hz~)보다 넓게 300~4000Hz 전부 사용
ML_F_LO      = 300.0
ML_F_HI      = 4000.0
ML_FREQ_STRIDE = 3   # 주파수 bin 서브샘플 (속도/품질 트레이드오프)

GCC_HOP      = 2     # 매 2패킷마다 계산
ENERGY_GATE  = 4.0   # RMS 게이트

# ── 주파수 사전 계산 ─────────────────────────────────────────────────────────
_N_FFT  = 1 << int(math.ceil(math.log2(2 * GCC_WIN - 1)))  # 1024
_FREQS  = np.fft.rfftfreq(_N_FFT, d=1.0 / SAMPLE_RATE)
_SEG_WIN = np.hanning(SEG_LEN).astype(np.float32)

_base_idx = np.where((_FREQS >= ML_F_LO) & (_FREQS <= ML_F_HI))[0]
_FMASK    = np.zeros(len(_FREQS), dtype=bool)
_FMASK[_base_idx[::ML_FREQ_STRIDE]] = True
_FVEC     = _FREQS[_FMASK]   # (N_F,)
N_F       = int(_FMASK.sum())

# 각 bin마다 SCM 상삼각: M*(M+1)/2 복소 = M*(M+1) 실수
_N_FEAT_PER_BIN = N_MICS * (N_MICS + 1)   # 30 (5*6)
N_FEAT    = N_F * _N_FEAT_PER_BIN          # ~2370

# 상삼각 인덱스 (M×M 행렬에서 (i,j), i<=j)
_TRI_I, _TRI_J = np.triu_indices(N_MICS)   # len = 15


def scm_features(buf: np.ndarray) -> np.ndarray:
    """
    GCC_WIN × N_MICS 버퍼 → (N_F × 30) float32 SCM 피처 벡터.

    각 주파수 bin에서 M×M 공간 공분산 행렬(SCM)의 상삼각 원소를
    실부·허부로 분리하여 평탄화한다.
    → [Re(R[0,0]), Im(R[0,0]), Re(R[0,1]), ..., Im(R[M-1,M-1])]
    """
    assert buf.shape == (GCC_WIN, N_MICS), f"shape mismatch: {buf.shape}"

    # N_SNAP 세그먼트 평균 SCM (표준 샘플 공분산 근사)
    R_acc = np.zeros((N_F, N_MICS, N_MICS), dtype=np.complex64)
    for s in range(N_SNAP):
        seg = buf[s * SEG_LEN:(s + 1) * SEG_LEN] * _SEG_WIN[:, np.newaxis]
        X = np.fft.rfft(seg, n=_N_FFT, axis=0)   # (N_FFT//2+1, M)
        Xf = X[_FMASK].astype(np.complex64)       # (N_F, M)
        # 외적 합산: R[f] += x(f) @ x(f)^H
        R_acc += Xf[:, :, np.newaxis] * np.conj(Xf[:, np.newaxis, :])
    R = R_acc / N_SNAP  # (N_F, M, M)

    # 정규화: 각 bin의 trace로 나눠 크기 불변 피처
    trace = np.real(np.einsum('fii->f', R))   # (N_F,)
    R /= (trace[:, np.newaxis, np.newaxis] + 1e-8)

    # 상삼각 추출 + 실/허 분리 → (N_F, 30)
    r_tri = R[:, _TRI_I, _TRI_J]                          # (N_F, 15) complex
    feat  = np.concatenate([r_tri.real, r_tri.imag], axis=-1)  # (N_F, 30)
    return feat.astype(np.float32).ravel()                  # (N_F*30,)


def connect_usb():
    dev = usb.core.find(idVendor=0xCafe, idProduct=0x4020)
    if dev is None:
        print("USB 장치 없음 — 마이크 배열이 연결됐는지 확인하세요.", file=sys.stderr)
        sys.exit(1)
    for cfg in dev:
        for intf in cfg:
            try:
                dev.detach_kernel_driver(intf.bInterfaceNumber)
            except Exception:
                pass
    try:
        dev.set_configuration()
    except usb.core.USBError:
        pass
    ep = [e for cfg in dev for intf in cfg for e in intf
          if usb.util.endpoint_direction(e.bEndpointAddress) == usb.util.ENDPOINT_IN][0]
    return dev, ep


def main():
    parser = argparse.ArgumentParser(
        description="ML DoA 학습 데이터 수집기",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("angle", type=float, help="실제 음원 각도 (도, -90~+90)")
    parser.add_argument("--sec",  type=float, default=8.0, help="수집 시간 (초, 기본 8)")
    parser.add_argument("--out",  type=str,   default="data/doa_ml", help="저장 디렉터리")
    args = parser.parse_args()

    if not (-90 <= args.angle <= 90):
        print("각도는 -90~+90 범위여야 합니다.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)

    print(f"[설정] 각도={args.angle:+.0f}°  시간={args.sec}s  주파수={ML_F_LO:.0f}-{ML_F_HI:.0f}Hz  N_F={N_F}  N_feat={N_FEAT}")
    print(f"[안내] 준비됐으면 Enter를 누르세요. 수집 중에는 지정된 각도로 말하거나 소리를 내주세요.")
    input()

    dev, ep = connect_usb()
    print(f"[USB] 장치 연결됨")

    rings = [np.zeros(GCC_WIN, dtype=np.float32) for _ in range(N_MICS)]
    ptr   = 0
    pkt_count = 0

    features_list = []
    skipped       = 0
    start_time    = time.time()

    print(f"[수집 시작] {args.sec}s 동안 수집합니다...", flush=True)

    try:
        while True:
            elapsed = time.time() - start_time
            if elapsed >= args.sec:
                break

            try:
                raw = bytes(ep.read(USB_READ, timeout=200))
            except usb.core.USBTimeoutError:
                continue

            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            n_samp  = len(samples) // N_MICS

            for i in range(n_samp):
                for ch in range(N_MICS):
                    rings[ch][ptr] = samples[i * N_MICS + ch]
                ptr = (ptr + 1) % GCC_WIN

            pkt_count += 1
            if pkt_count % GCC_HOP != 0:
                continue

            # 링 버퍼 → 정렬된 창 (ptr이 oldest)
            buf = np.stack([np.roll(rings[ch], -ptr) for ch in range(N_MICS)], axis=1)

            # 에너지 게이트
            rms = float(np.sqrt(np.mean(np.square(buf))))
            if rms < ENERGY_GATE:
                skipped += 1
                continue

            feat = scm_features(buf)
            features_list.append(feat)

            # 진행 표시
            n = len(features_list)
            if n % 50 == 0:
                remaining = args.sec - elapsed
                print(f"  샘플 {n:4d}개  스킵 {skipped:3d}개  남은시간 {remaining:.1f}s  RMS={rms:.1f}", flush=True)

    except KeyboardInterrupt:
        print("\n[중단됨]")

    if len(features_list) < 10:
        print(f"[경고] 샘플이 너무 적습니다({len(features_list)}개). 소리를 더 크게 내거나 --sec를 늘려보세요.")
        sys.exit(1)

    features_arr = np.stack(features_list, axis=0)  # (N, N_FEAT)
    ts = datetime.now().strftime("%H%M%S")
    fname = os.path.join(args.out, f"angle_{args.angle:+07.1f}_{ts}.npz")
    np.savez_compressed(
        fname,
        features  = features_arr,
        angle_deg = np.float32(args.angle),
        n_mics    = np.int32(N_MICS),
        n_freq    = np.int32(N_F),
        f_lo      = np.float32(ML_F_LO),
        f_hi      = np.float32(ML_F_HI),
    )
    print(f"\n[저장완료] {fname}")
    print(f"  샘플 수: {len(features_list)}  피처 차원: {features_arr.shape[1]}")
    print(f"  각도 레이블: {args.angle:+.0f}°")


if __name__ == "__main__":
    main()

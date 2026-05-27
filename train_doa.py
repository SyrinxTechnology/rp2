"""
ML DoA 모델 훈련기
===================
사용법:
  uv run train_doa.py data/doa_ml/          # 기본 훈련
  uv run train_doa.py data/doa_ml/ --epochs 200 --val 0.2

출력:
  models/doa_mlp.npz   — numpy 기반 MLP 가중치 (deploy 용)
  models/doa_mlp_report.txt  — 검증 오차 요약

모델 구조:
  입력: N_F × 30 (SCM 상삼각 실/허수, trace-normalized)
  은닉: 512 → 256 → 64
  출력: 2 (sin θ, cos θ) → arctan2 로 각도 복원
  활성화: ReLU + BatchNorm + Dropout(0.3)

추가 패키지 필요:
  uv add torch scikit-learn
"""

import argparse, glob, os, sys, time

import numpy as np
from tqdm import tqdm

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader, random_split
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


# ── 데이터 로드 ───────────────────────────────────────────────────────────────

def load_dataset(data_dir: str):
    files = sorted(glob.glob(os.path.join(data_dir, "angle_*.npz")))
    if not files:
        print(f"[오류] {data_dir} 에 angle_*.npz 파일이 없습니다.", file=sys.stderr)
        sys.exit(1)

    X_list, y_list = [], []
    for f in files:
        d = np.load(f)
        feats = d["features"].astype(np.float32)  # (N, N_FEAT)
        angle = float(d["angle_deg"])
        y_sin = np.full(len(feats), np.sin(np.radians(angle)), dtype=np.float32)
        y_cos = np.full(len(feats), np.cos(np.radians(angle)), dtype=np.float32)
        X_list.append(feats)
        y_list.append(np.stack([y_sin, y_cos], axis=1))
        print(f"  로드: {os.path.basename(f):40s}  각도={angle:+.0f}°  샘플={len(feats)}")

    X = np.concatenate(X_list, axis=0)
    Y = np.concatenate(y_list, axis=0)

    # 각도 분포 확인
    angles_unique = sorted(set(float(np.load(f)["angle_deg"]) for f in files))
    print(f"\n[데이터] 총 {len(X)}개 샘플  피처 차원={X.shape[1]}  각도={angles_unique}")
    return X, Y


# ── 전처리 ────────────────────────────────────────────────────────────────────

def normalize(X_train, X_val=None):
    """입력 표준화 (평균 0, 분산 1). 훈련 통계로 검증도 변환."""
    mean = X_train.mean(axis=0, keepdims=True)
    std  = X_train.std(axis=0, keepdims=True) + 1e-8
    X_train_n = (X_train - mean) / std
    if X_val is not None:
        X_val_n = (X_val - mean) / std
        return X_train_n, X_val_n, mean, std
    return X_train_n, mean, std


# ── PyTorch MLP ───────────────────────────────────────────────────────────────

class DoAMLP(nn.Module):
    def __init__(self, n_feat: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_feat, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256),    nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 64),     nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 2),   # (sin θ, cos θ)
        )

    def forward(self, x):
        out = self.net(x)
        # L2 정규화: ||[sin, cos]||=1 를 soft하게 유도
        # (훈련 시 loss 자체가 이를 유도하므로 hard norm은 불필요)
        return out


def angle_error_deg(pred_sc: torch.Tensor, true_sc: torch.Tensor) -> float:
    """예측 (sin,cos)과 실제 (sin,cos) 사이 평균 절대 각도 오차 (도)."""
    pred_angle = torch.atan2(pred_sc[:, 0], pred_sc[:, 1])
    true_angle = torch.atan2(true_sc[:, 0], true_sc[:, 1])
    diff = torch.abs(pred_angle - true_angle)
    diff = torch.where(diff > math.pi, 2 * math.pi - diff, diff)
    return float(diff.mean() * 180.0 / math.pi)


def train_torch(X: np.ndarray, Y: np.ndarray, args):
    import math
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[PyTorch] 장치={device}  에포크={args.epochs}  배치={args.batch}")

    # 훈련/검증 분할
    n_val  = max(1, int(len(X) * args.val))
    n_train = len(X) - n_val
    idx = np.random.permutation(len(X))
    X_train, Y_train = X[idx[:n_train]], Y[idx[:n_train]]
    X_val,   Y_val   = X[idx[n_train:]], Y[idx[n_train:]]

    X_train_n, X_val_n, mean, std = normalize(X_train, X_val)

    Xt = torch.tensor(X_train_n).to(device)
    Yt = torch.tensor(Y_train).to(device)
    Xv = torch.tensor(X_val_n).to(device)
    Yv = torch.tensor(Y_val).to(device)

    ds    = TensorDataset(Xt, Yt)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=False)

    model = DoAMLP(X.shape[1]).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.MSELoss()

    best_val_err = float("inf")
    best_state   = None

    pbar = tqdm(range(1, args.epochs + 1), desc="훈련", unit="epoch", dynamic_ncols=True)
    for epoch in pbar:
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_err   = angle_error_deg(model(Xv), Yv)
            train_err = angle_error_deg(model(Xt), Yt)
        lr_now = scheduler.get_last_lr()[0]
        pbar.set_postfix(train=f"{train_err:.1f}°", val=f"{val_err:.1f}°", lr=f"{lr_now:.1e}")

        if val_err < best_val_err:
            best_val_err = val_err
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    print(f"\n[결과] 최적 검증 오차: {best_val_err:.2f}°")

    # 최적 가중치 복원 후 저장 (numpy 포맷 — torch 없이도 추론 가능)
    os.makedirs(args.model_dir, exist_ok=True)
    out_npz = os.path.join(args.model_dir, "doa_mlp.npz")
    weights = {k: v.numpy() for k, v in best_state.items()}
    np.savez_compressed(
        out_npz,
        **weights,
        _norm_mean = mean.astype(np.float32),
        _norm_std  = std.astype(np.float32),
        _n_feat    = np.int32(X.shape[1]),
        _best_val_err_deg = np.float32(best_val_err),
    )
    print(f"[저장] {out_npz}")

    # torch 모델도 저장 (계속 훈련하거나 finetuning용)
    model.load_state_dict(best_state)
    torch.save({
        "model_state": best_state,
        "norm_mean": mean,
        "norm_std": std,
        "n_feat": X.shape[1],
        "val_err_deg": best_val_err,
    }, os.path.join(args.model_dir, "doa_mlp.pt"))

    return best_val_err


def train_sklearn(X: np.ndarray, Y: np.ndarray, args):
    """PyTorch 없을 때 sklearn MLP로 폴백 (느리지만 의존성 적음)."""
    print(f"\n[scikit-learn MLP] (PyTorch 없음)")
    X_train, X_val, Y_train, Y_val = train_test_split(
        X, Y, test_size=args.val, random_state=42
    )
    scaler = StandardScaler()
    X_train_n = scaler.fit_transform(X_train)
    X_val_n   = scaler.transform(X_val)

    mlp = MLPRegressor(
        hidden_layer_sizes=(512, 256, 64),
        activation="relu",
        max_iter=args.epochs,
        learning_rate_init=args.lr,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        verbose=True,
    )
    mlp.fit(X_train_n, Y_train)

    pred = mlp.predict(X_val_n)
    angles_pred = np.degrees(np.arctan2(pred[:, 0], pred[:, 1]))
    angles_true = np.degrees(np.arctan2(Y_val[:, 0], Y_val[:, 1]))
    diff = np.abs(angles_pred - angles_true)
    diff = np.where(diff > 180, 360 - diff, diff)
    val_err = float(diff.mean())
    print(f"\n[결과] 검증 평균 각도 오차: {val_err:.2f}°")

    os.makedirs(args.model_dir, exist_ok=True)
    out_npz = os.path.join(args.model_dir, "doa_sklearn.npz")
    np.savez_compressed(out_npz, scaler_mean=scaler.mean_.astype(np.float32),
                        scaler_std=scaler.scale_.astype(np.float32))
    import pickle
    with open(os.path.join(args.model_dir, "doa_sklearn.pkl"), "wb") as f:
        pickle.dump({"mlp": mlp, "scaler": scaler}, f)
    print(f"[저장] {os.path.join(args.model_dir, 'doa_sklearn.pkl')}")
    return val_err


# ── 메인 ──────────────────────────────────────────────────────────────────────

import math  # noqa (import 위치)


def main():
    parser = argparse.ArgumentParser(description="ML DoA 모델 훈련")
    parser.add_argument("data_dir",   type=str,   help="angle_*.npz 파일이 있는 디렉터리")
    parser.add_argument("--epochs",   type=int,   default=150,        help="에포크 수")
    parser.add_argument("--batch",    type=int,   default=128,        help="배치 크기")
    parser.add_argument("--lr",       type=float, default=1e-3,       help="학습률")
    parser.add_argument("--val",      type=float, default=0.15,       help="검증 비율")
    parser.add_argument("--model_dir", type=str,  default="models",   help="모델 저장 경로")
    parser.add_argument("--seed",     type=int,   default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)

    X, Y = load_dataset(args.data_dir)

    if HAS_TORCH:
        val_err = train_torch(X, Y, args)
    elif HAS_SKLEARN:
        val_err = train_sklearn(X, Y, args)
    else:
        print("[오류] torch 또는 scikit-learn 이 필요합니다.\n"
              "  uv add torch   또는   uv add scikit-learn", file=sys.stderr)
        sys.exit(1)

    # 결과 요약 저장
    os.makedirs(args.model_dir, exist_ok=True)
    with open(os.path.join(args.model_dir, "doa_mlp_report.txt"), "w") as f:
        f.write(f"데이터: {args.data_dir}\n")
        f.write(f"샘플 수: {len(X)}\n")
        f.write(f"피처 차원: {X.shape[1]}\n")
        f.write(f"에포크: {args.epochs}\n")
        f.write(f"검증 오차: {val_err:.2f}°\n")
    print(f"[리포트] {os.path.join(args.model_dir, 'doa_mlp_report.txt')}")


if __name__ == "__main__":
    main()

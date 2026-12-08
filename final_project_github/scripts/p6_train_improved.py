# scripts/p6_train_improved.py
#
# 개선 모델 학습. 베이스라인(p3)에서 입력과 모델만 바꾸고, 학습 방법(Adam, 30 epoch, 배치 16)은 그대로 둠
#   1) 다리를 빼고 상체 15개 점만 씀: 코, 어깨·팔꿈치·손목·손가락, 엉덩이
#   2) 어깨 기준으로 맞춤: 어깨 가운데를 원점으로 옮기고, 어깨선이 늘 같은 방향을 보게 돌리고, 어깨 너비로 나눔
#      → 정면에서 찍든 옆에서 찍든, 몸이 크든 작든 같은 동작이면 비슷한 숫자가 됨
#   3) MLP 대신 1D CNN: 30프레임을 시간 순서대로 5프레임씩 훑으면서 움직임 패턴을 찾음
#   4) 위치와 함께 속도(앞 프레임과의 차이)도 넣음
#   5) 손 모양: p1_3이 MediaPipe Hands로 구한 손 펴진 정도(더 편 손, 더 쥔 손)와 그 속도를 붙임
#      → 주먹을 쥐는 드럼과 손을 펴는 지휘·바이올린을 구분하려고
# 입력은 p2가 만든 data/dataset을 그대로 씀 (X_train, H_train ...)
#
# 실행: python scripts/p6_train_improved.py → checkpoints/best_improved.pth, results/improved_train_curve.png

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from p3_train_mlp import ActionMLP

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_PATH = ROOT / "checkpoints" / "best_improved.pth"
RESULT_DIR = ROOT / "results"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# 바꾼 점을 하나씩 켜고 끌 수 있게 둠 (p8_ablation.py가 이 값을 바꿔 가며 비교)
USE_UPPER_BODY = True
USE_SHOULDER_NORM = True
USE_VELOCITY = True
USE_HANDS = True
MODEL_TYPE = "cnn"  # "mlp" 또는 "cnn"

UPPER_BODY = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]  # 코, 어깨~손, 엉덩이
L_SHOULDER, R_SHOULDER = 11, 12


def shoulder_norm(x):
    """x: (N, 30, 33, 3) → 어깨 기준 좌표"""
    left, right = x[:, :, L_SHOULDER], x[:, :, R_SHOULDER]  # (N, 30, 3)
    x = x - ((left + right) / 2)[:, :, None]  # 어깨 가운데를 원점으로

    shoulder = (right - left).mean(axis=1)  # 구간 평균 어깨선 (N, 3)
    angle = np.arctan2(shoulder[:, 2], shoulder[:, 0])  # 위에서 본 어깨선 각도
    cos = np.cos(angle)[:, None, None]
    sin = np.sin(angle)[:, None, None]
    new_x = cos * x[..., 0] + sin * x[..., 2]  # 세로축(y)을 중심으로 돌려서 어깨선을 x축에 맞춤
    new_z = -sin * x[..., 0] + cos * x[..., 2]
    x = np.stack([new_x, x[..., 1], new_z], axis=-1)

    width = np.linalg.norm(right - left, axis=2).mean(axis=1)  # 어깨 너비 (N,)
    return x / width[:, None, None, None]


def make_features(X, H=None):
    """X: p2가 만든 구간 (N, 30, 99), H: 같은 구간의 손 펴진 정도 (N, 30, 2) → 모델 입력 (N, 30, 특징 수)"""
    x = X.reshape(len(X), 30, 33, 3)
    if USE_SHOULDER_NORM:
        x = shoulder_norm(x)
    if USE_UPPER_BODY:
        x = x[:, :, UPPER_BODY]
    if USE_VELOCITY:
        velocity = np.diff(x, axis=1, prepend=x[:, :1])  # 앞 프레임과의 차이
        x = np.concatenate([x, velocity * 10], axis=3)  # 속도는 값이 작아서 10배로 키움
    x = x.reshape(len(x), 30, -1)
    if USE_HANDS:
        hand = H - 1.5  # 펴진 정도(1~2)를 0 근처로 옮김
        hand_velocity = np.diff(hand, axis=1, prepend=hand[:, :1]) * 10  # 손을 쥐었다 폈다 하는 속도
        x = np.concatenate([x, hand, hand_velocity], axis=2)
    return x.astype(np.float32)


def num_features():
    points = len(UPPER_BODY) if USE_UPPER_BODY else 33
    return points * 3 * (2 if USE_VELOCITY else 1) + (4 if USE_HANDS else 0)


class ActionCNN(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(num_features, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):  # x: (배치, 30프레임, 특징)
        x = self.conv(x.transpose(1, 2))  # Conv1d는 (배치, 특징, 시간) 순서로 받음
        return self.fc(x.mean(dim=2))  # 30프레임에서 찾은 패턴을 평균해서 분류


def build_model(num_features, num_classes):
    if MODEL_TYPE == "cnn":
        return ActionCNN(num_features, num_classes)
    return ActionMLP(input_size=30 * num_features, num_classes=num_classes)


def train(seed=42, verbose=True):
    torch.manual_seed(seed)

    H_train = np.load(DATA_DIR / "H_train.npy") if USE_HANDS else None
    H_val = np.load(DATA_DIR / "H_val.npy") if USE_HANDS else None
    X_train = make_features(np.load(DATA_DIR / "X_train.npy"), H_train)
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = make_features(np.load(DATA_DIR / "X_val.npy"), H_val)
    y_val = np.load(DATA_DIR / "y_val.npy")

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val), torch.tensor(y_val)),
                            batch_size=BATCH_SIZE)

    model = build_model(X_train.shape[2], int(y_train.max()) + 1)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc, best_state = -1.0, None
    history = {"train_acc": [], "val_acc": []}

    for epoch in range(EPOCHS):
        model.train()
        correct = 0
        for X, y in train_loader:
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(dim=1) == y).sum().item()
        train_acc = correct / len(y_train)

        model.eval()
        correct = 0
        with torch.no_grad():
            for X, y in val_loader:
                correct += (model(X).argmax(dim=1) == y).sum().item()
        val_acc = correct / len(y_val)

        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        if verbose:
            print(f"Epoch {epoch + 1:02d}/{EPOCHS} | Train Acc: {train_acc:.3f} | Val Acc: {val_acc:.3f}")

        if val_acc > best_val_acc:  # 검증 정확도가 가장 좋은 epoch의 모델을 남김 (p3와 같음)
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val_acc, history


def main():
    model, best_val_acc, history = train(seed=42)
    print(f"\nBest validation accuracy: {best_val_acc:.3f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    epochs = range(1, EPOCHS + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history["train_acc"], label="train")
    plt.plot(epochs, history["val_acc"], label="val")
    plt.xlabel("epoch")
    plt.title(f"Improved model accuracy (best val {best_val_acc:.3f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "improved_train_curve.png", dpi=150)
    print(f"Saved: {MODEL_PATH}, {RESULT_DIR / 'improved_train_curve.png'}")


if __name__ == "__main__":
    main()

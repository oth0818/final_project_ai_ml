# scripts/p5_test.py
#
# 테스트 영상(학습에 안 쓴 영상) 전부를 한 번에 평가
#   data/test_keypoints/<라벨>/*.npz → 영상마다 예측 → 정확도와 혼동 행렬을 results/에 저장
#   p2와 같은 방법으로 30프레임씩 자르고, p4와 같은 방법으로 구간 예측을 평균해서 영상의 답을 정함
#   evaluate()는 개선 모델 평가(p7)와 비교 실험(p8)에서도 그대로 씀

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from p2_create_dataset import load_raw_keypoints, create_sequences, create_hand_sequences
from p3_train_mlp import ActionMLP

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "data" / "test_keypoints"
HAND_DIR = ROOT / "data" / "test_hands"
MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
RESULT_DIR = ROOT / "results"


def evaluate(model, transform=None, hands=False, save=True, prefix="", title="Baseline MLP"):
    """transform: 구간 (N, 30, 99)를 모델 입력으로 바꾸는 함수 (베이스라인은 그대로 넣음)
       hands=True면 같은 구간의 손 모양(test_hands)도 transform에 같이 넘김"""
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    names = sorted(labels, key=labels.get)  # 번호 순서대로 라벨 이름

    rows = []
    win_true, win_pred = [], []  # 30프레임 구간 단위
    vid_true, vid_pred = [], []  # 영상 단위

    for path in sorted(TEST_DIR.glob("*/*.npz")):
        true_id = labels[path.parent.name]  # 폴더 이름이 정답
        X = np.array(create_sequences(load_raw_keypoints(path)), dtype=np.float32)
        if transform is not None and hands:
            H = np.array(create_hand_sequences(np.load(HAND_DIR / path.parent.name / path.name)["openness"]),
                         dtype=np.float32)
            X = transform(X, H)
        elif transform is not None:
            X = transform(X)

        with torch.no_grad():
            probs = torch.softmax(model(torch.tensor(X, dtype=torch.float32)), dim=1)  # (구간 수, 클래스 수)

        preds = probs.argmax(dim=1).tolist()
        avg = probs.mean(dim=0)
        pred_id = avg.argmax().item()

        win_true += [true_id] * len(preds)
        win_pred += preds
        vid_true.append(true_id)
        vid_pred.append(pred_id)

        rows.append({
            "video": path.stem,
            "true": names[true_id],
            "pred": names[pred_id],
            "correct": pred_id == true_id,
            "confidence": round(avg.max().item(), 3),
            "windows": len(preds),
            "window_acc": round(float(np.mean(np.array(preds) == true_id)), 3),
        })

    video_acc = float(np.mean(np.array(vid_true) == np.array(vid_pred)))
    window_acc = float(np.mean(np.array(win_true) == np.array(win_pred)))
    if not save:  # p8용: 정확도 + 구간 단위 혼동 행렬 + 영상별 결과
        cm = confusion_matrix(win_true, win_pred, labels=range(len(names)))
        return video_acc, window_acc, cm, pd.DataFrame(rows)

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"\n영상 단위 정확도: {df['correct'].sum()}/{len(df)} = {video_acc:.3f}")
    print(f"구간(30프레임) 단위 정확도: {window_acc:.3f}")

    report = classification_report(win_true, win_pred, labels=range(len(names)),
                                   target_names=names, digits=3, zero_division=0)
    print("\n구간 단위 precision / recall / F1\n" + report)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULT_DIR / f"{prefix}test_results.csv", index=False)
    (RESULT_DIR / f"{prefix}classification_report.txt").write_text(report, encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, name, t, p, acc in [(axes[0], "Video", vid_true, vid_pred, video_acc),
                                (axes[1], "Window (30 frames)", win_true, win_pred, window_acc)]:
        cm = confusion_matrix(t, p, labels=range(len(names)))
        ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name}  acc = {acc:.3f}")
    fig.suptitle(f"{title} on unseen test videos ({len(df)} clips)")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f"{prefix}confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"저장: results/{prefix}test_results.csv, {prefix}classification_report.txt, {prefix}confusion_matrix.png")
    return video_acc, window_acc


def main():
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    model = ActionMLP(num_classes=len(labels))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    evaluate(model)


if __name__ == "__main__":
    main()

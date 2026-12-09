# scripts/p8_ablation.py
#
# 바꾼 점을 하나씩 더해 가며 정확도 비교. 시드 10개(42~51)로 학습해서 평균과 표준편차를 냄 (테스트 영상이 15개뿐이라 시드마다 흔들림)
#   검증 정확도: 학습 중 가장 좋은 epoch 기준 / 테스트: p5와 같은 방법 (영상 단위, 30프레임 구간 단위)
#   단계마다 테스트 구간 혼동 행렬을 시드 10개 합쳐서 저장 → 바꾸기 전후에 어떤 혼동이 줄고 늘었는지 비교
# 실행: python scripts/p8_ablation.py → results/ablation.csv, ablation.png, ablation_confusion.csv, ablation_confusion.png (몇 분 걸림)

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import p6_train_improved as p6
from p5_test import LABEL_PATH, RESULT_DIR, evaluate

EXPERIMENTS = [
    ("1 Baseline MLP (33 points)", dict(USE_UPPER_BODY=False, USE_SHOULDER_NORM=False, USE_VELOCITY=False, USE_HANDS=False, MODEL_TYPE="mlp")),
    ("2 + Upper body only", dict(USE_UPPER_BODY=True, USE_SHOULDER_NORM=False, USE_VELOCITY=False, USE_HANDS=False, MODEL_TYPE="mlp")),
    ("3 + Shoulder alignment", dict(USE_UPPER_BODY=True, USE_SHOULDER_NORM=True, USE_VELOCITY=False, USE_HANDS=False, MODEL_TYPE="mlp")),
    ("4 + 1D CNN", dict(USE_UPPER_BODY=True, USE_SHOULDER_NORM=True, USE_VELOCITY=False, USE_HANDS=False, MODEL_TYPE="cnn")),
    ("5 + Velocity", dict(USE_UPPER_BODY=True, USE_SHOULDER_NORM=True, USE_VELOCITY=True, USE_HANDS=False, MODEL_TYPE="cnn")),
    ("6 + Hand shape (final)", dict(USE_UPPER_BODY=True, USE_SHOULDER_NORM=True, USE_VELOCITY=True, USE_HANDS=True, MODEL_TYPE="cnn")),
]
SEEDS = list(range(42, 52))  # 42~51


def main():
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    names = sorted(labels, key=labels.get)

    rows = []
    cms = {}  # 단계 이름 → 시드 10개를 합친 테스트 구간 혼동 행렬
    for name, settings in EXPERIMENTS:
        for key, value in settings.items():
            setattr(p6, key, value)  # p6의 설정값을 바꿈
        cms[name] = np.zeros((len(names), len(names)), dtype=int)
        for seed in SEEDS:
            model, val_acc, _ = p6.train(seed=seed, verbose=False)
            video_acc, window_acc, cm, per_video = evaluate(model, transform=p6.make_features, hands=p6.USE_HANDS,
                                                            save=False)
            cms[name] += cm
            front = per_video["video"].str.endswith("_01")  # _01 = 정면, _02·_03 = 옆
            rows.append({"experiment": name, "seed": seed, "val": val_acc,
                         "test_video": video_acc, "test_window": window_acc,
                         "test_front": per_video[front]["correct"].mean(),
                         "test_side": per_video[~front]["correct"].mean()})
            print(f"{name} | seed {seed} | val {val_acc:.3f} | test video {video_acc:.3f} | test window {window_acc:.3f}")

    df = pd.DataFrame(rows)
    summary = df.groupby("experiment", sort=False)[["val", "test_video", "test_window", "test_front",
                                                    "test_side"]].agg(["mean", "std"])
    print("\n" + summary.round(3).to_string())

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULT_DIR / "ablation_runs.csv", index=False)
    summary.round(4).to_csv(RESULT_DIR / "ablation.csv")

    x = np.arange(len(EXPERIMENTS))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, (col, label) in enumerate([("val", "Validation (window)"), ("test_video", "Test (video)"),
                                      ("test_window", "Test (window)")]):
        ax.bar(x + (i - 1) * 0.27, summary[(col, "mean")], 0.27, yerr=summary[(col, "std")],
               capsize=3, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in EXPERIMENTS], rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy (mean ± std, 10 seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "ablation.png", dpi=150)
    plt.close(fig)

    # 단계별 혼동 행렬 (행 = 정답, 칸 = 그 정답 구간 중 몇 %를 그 클래스로 답했나)
    table = []
    for name, cm in cms.items():
        for i, true_name in enumerate(names):
            table.append({"experiment": name, "true": true_name, **dict(zip(names, cm[i]))})
    pd.DataFrame(table).to_csv(RESULT_DIR / "ablation_confusion.csv", index=False)

    fig, axes = plt.subplots(1, len(cms), figsize=(4 * len(cms), 4.3))
    for ax, (name, cm) in zip(axes, cms.items()):
        percent = cm / cm.sum(axis=1, keepdims=True) * 100
        ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{percent[i, j]:.0f}", ha="center", va="center",
                        color="white" if percent[i, j] > 50 else "black", fontsize=9)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_title(name, fontsize=9)
    fig.suptitle("Test windows, 10 seeds summed (row = true class, % of its windows)")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "ablation_confusion.png", dpi=150)
    print("저장: results/ablation.csv, ablation_runs.csv, ablation.png, ablation_confusion.csv, ablation_confusion.png")


if __name__ == "__main__":
    main()

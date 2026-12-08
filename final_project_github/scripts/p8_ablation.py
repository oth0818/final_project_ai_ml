# scripts/p8_ablation.py
#
# 바꾼 점을 하나씩 더해 가며 정확도 비교. 시드 10개(42~51)로 학습해서 평균과 표준편차를 냄 (테스트 영상이 15개뿐이라 시드마다 흔들림)
#   검증 정확도: 학습 중 가장 좋은 epoch 기준 / 테스트: p5와 같은 방법 (영상 단위, 30프레임 구간 단위)
# 실행: python scripts/p8_ablation.py → results/ablation.csv, results/ablation.png (몇 분 걸림)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import p6_train_improved as p6
from p5_test import RESULT_DIR, evaluate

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
    rows = []
    for name, settings in EXPERIMENTS:
        for key, value in settings.items():
            setattr(p6, key, value)  # p6의 설정값을 바꿈
        for seed in SEEDS:
            model, val_acc, _ = p6.train(seed=seed, verbose=False)
            video_acc, window_acc = evaluate(model, transform=p6.make_features, hands=p6.USE_HANDS, save=False)
            rows.append({"experiment": name, "seed": seed, "val": val_acc,
                         "test_video": video_acc, "test_window": window_acc})
            print(f"{name} | seed {seed} | val {val_acc:.3f} | test video {video_acc:.3f} | test window {window_acc:.3f}")

    df = pd.DataFrame(rows)
    summary = df.groupby("experiment", sort=False)[["val", "test_video", "test_window"]].agg(["mean", "std"])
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
    print("저장: results/ablation.csv, ablation_runs.csv, ablation.png")


if __name__ == "__main__":
    main()

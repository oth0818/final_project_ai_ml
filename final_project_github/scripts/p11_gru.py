# scripts/p11_gru.py
#
# 평가 이후 추가 실험: 최종 모델의 1D CNN을 GRU로 바꾸면 더 정확해지는지 확인
#   입력(상체 15점 + 속도 + 손 모양, 94개 특징)과 학습 방법(Adam, 30 epoch, 배치 16)은 p6와 똑같이 두고 모델만 바꿈
#   비교를 위해 1D CNN도 같은 시드 10개(42~51)로 다시 돌림 → p8의 6단계 결과와 같은 숫자가 나와야 함
#
# 실행: python scripts/p11_gru.py → results/gru_compare.csv (모델별 시드 10개 평균·표준편차, 몇 분 걸림)

import numpy as np
import pandas as pd
import torch.nn as nn

import p6_train_improved as p6
from p5_test import RESULT_DIR, evaluate

SEEDS = list(range(42, 52))  # 42~51 (p8과 같음)


class ActionGRU(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.gru = nn.GRU(num_features, 64, batch_first=True)  # 30프레임을 순서대로 한 프레임씩 읽음 (CNN과 같은 64칸)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):  # x: (배치, 30프레임, 특징)
        _, h = self.gru(x)  # h: 30프레임을 다 읽고 남은 요약 (1, 배치, 64)
        return self.fc(h[0])


def run(model_name):
    if model_name == "gru":
        p6.build_model = lambda num_features, num_classes: ActionGRU(num_features, num_classes)
    rows, wrong = [], {}
    for seed in SEEDS:
        model, val_acc, _ = p6.train(seed=seed, verbose=False)
        video_acc, window_acc, cm, per_video = evaluate(model, transform=p6.make_features, hands=True, save=False)
        front = per_video["video"].str.endswith("_01")  # _01 = 정면, _02·_03 = 옆
        for _, r in per_video[~per_video["correct"]].iterrows():
            wrong[f"{r['video']}→{r['pred']}"] = wrong.get(f"{r['video']}→{r['pred']}", 0) + 1
        rows.append({"model": model_name, "seed": seed, "params": sum(p.numel() for p in model.parameters()),
                     "val": val_acc, "test_video": video_acc, "test_window": window_acc,
                     "test_front": per_video[front]["correct"].mean(), "test_side": per_video[~front]["correct"].mean()})
        print(f"{model_name} | seed {seed} | val {val_acc:.3f} | test video {video_acc:.3f} | test window {window_acc:.3f}")
    return rows, wrong


def main():
    all_rows = []
    for model_name in ["cnn", "gru"]:
        rows, wrong = run(model_name)
        all_rows += rows
        print(f"\n{model_name} 틀린 영상 (시드 10개 중 몇 번):", dict(sorted(wrong.items(), key=lambda kv: -kv[1])))

    df = pd.DataFrame(all_rows)
    summary = df.groupby("model", sort=False)[["params", "val", "test_video", "test_window", "test_front",
                                               "test_side"]].agg(["mean", "std"])
    print("\n" + summary.round(4).to_string())
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(RESULT_DIR / "gru_compare.csv")
    print("저장: results/gru_compare.csv")


if __name__ == "__main__":
    main()

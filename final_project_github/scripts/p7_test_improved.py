# scripts/p7_test_improved.py
#
# 개선 모델(p6)로 테스트 영상 평가. 평가 방법은 p5와 같음 → results/improved_*
# p6의 설정(USE_...)과 같은 설정으로 학습한 best_improved.pth를 불러옴

import json

import torch

import p6_train_improved as p6
from p5_test import LABEL_PATH, evaluate


def main():
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    model = p6.build_model(p6.num_features(), len(labels))
    model.load_state_dict(torch.load(p6.MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    evaluate(model, transform=p6.make_features, hands=p6.USE_HANDS, prefix="improved_",
             title="Improved (upper body, shoulder-aligned, velocity, hand shape, 1D CNN)")


if __name__ == "__main__":
    main()

# scripts/p10_unity_csv.py
#
# Unity 재생용 CSV 만들기 (Week 11 "Apply the Results – Unity Project")
#   테스트 키포인트 15개를 개선 모델(p6)로 예측하고, 예측 라벨을 파일 이름에 붙여서 저장
#   → data/output/unity/<영상>_pred_<예측 라벨>.csv
#   CSV 형식은 p4_predict.py의 export_unity_csv와 같음 (frame, landmark, x, y, z, visibility)
#   발이 바닥에 닿도록 p1_2의 교수님 높이 보정(create_height_corrected_target)과 같은 계산을 먼저 함
#
# Unity: Assets/Scenes/BlazePose 씬 → Play → BlazeDataExtraction의 "CSV Loader"로 이 폴더를 열고
#        번호를 고른 뒤 "reset & play animation"
#
# 실행: python scripts/p10_unity_csv.py

import json
from pathlib import Path

import numpy as np
import torch

import p6_train_improved as p6
from p2_create_dataset import load_raw_keypoints, create_sequences, create_hand_sequences
from p4_predict import export_unity_csv

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "data" / "test_keypoints"
HAND_DIR = ROOT / "data" / "test_hands"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
OUT_DIR = ROOT / "data" / "output" / "unity"


def height_correct(motion):
    """p1_2의 create_height_corrected_target과 같음: 매 프레임 발끝(31, 32) 중 낮은 쪽을 y=0에 맞춤"""
    motion = motion.copy()
    foot_y = np.minimum(motion[:, 31, 1], motion[:, 32, 1])
    motion[:, :, 1] -= foot_y[:, None]
    motion[:, :, 1] = np.maximum(motion[:, :, 1], 0)
    return motion


def main():
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    names = sorted(labels, key=labels.get)

    model = p6.build_model(p6.num_features(), len(labels))
    model.load_state_dict(torch.load(p6.MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    for path in sorted(TEST_DIR.glob("*/*.npz")):
        motion = load_raw_keypoints(path)
        X = np.array(create_sequences(motion), dtype=np.float32)
        H = np.array(create_hand_sequences(np.load(HAND_DIR / path.parent.name / path.name)["openness"]),
                     dtype=np.float32)
        with torch.no_grad():
            probs = torch.softmax(model(torch.tensor(p6.make_features(X, H))), dim=1).mean(dim=0)
        pred = names[probs.argmax().item()]

        export_unity_csv(height_correct(motion).astype(np.float32), OUT_DIR / f"{path.stem}_pred_{pred}.csv")
        print(f"{path.stem}: 정답 {path.parent.name}, 예측 {pred} ({probs.max().item():.2f})")


if __name__ == "__main__":
    main()

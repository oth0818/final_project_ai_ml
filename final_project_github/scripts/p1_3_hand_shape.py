# scripts/p1_3_hand_shape.py
#
# MediaPipe Hands로 손가락 점(손 하나당 21개)을 찾아서, 프레임마다 손이 얼마나 펴졌는지 계산
#   펴진 정도 = 손끝 4개(검지~새끼)에서 손목까지의 평균 거리 ÷ 손바닥 길이(손목~가운뎃손가락 뿌리)
#   주먹을 쥐면 1 근처, 손을 쫙 펴면 2 근처
#   손이 두 개라 [더 편 손, 더 쥔 손] 순서로 저장 (옆에서 찍으면 왼손·오른손 구분이 자주 틀려서 크기 순서로 정함)
#   손이 하나만 보이면 두 칸에 같은 값, 하나도 안 보이면 앞뒤 프레임 값으로 채움
#   p1이 키포인트를 뽑은 프레임과 같은 프레임만 써서, p2에서 같은 30프레임 구간으로 자를 수 있게 함
#
# data/raw_videos/<라벨>/영상  → data/raw_hands/<라벨>/영상.npz
# data/test_videos/<라벨>/영상 → data/test_hands/<라벨>/영상.npz
# 실행: python scripts/p1_3_hand_shape.py (영상 45개에 5분 정도)

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JOBS = [  # (영상 폴더, p1이 만든 키포인트 폴더, 저장할 폴더)
    ("raw_videos", "raw_keypoints", "raw_hands"),
    ("test_videos", "test_keypoints", "test_hands"),
]
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
OVERWRITE = False

WRIST, MIDDLE_ROOT = 0, 9
FINGER_TIPS = [8, 12, 16, 20]  # 검지, 가운뎃손가락, 약지, 새끼 끝


def openness(points):
    """points: 손 하나의 21개 점 (21, 3) → 펴진 정도"""
    tips = np.linalg.norm(points[FINGER_TIPS] - points[WRIST], axis=1).mean()
    palm = np.linalg.norm(points[MIDDLE_ROOT] - points[WRIST])
    return tips / palm


def fill_missing(values):
    """손을 못 찾은 프레임(NaN)을 앞뒤 프레임 값으로 채움"""
    found = ~np.isnan(values)
    if not found.any():
        return np.ones_like(values)  # 영상 전체에서 한 번도 못 찾으면 1(쥔 손)로 둠
    return np.interp(np.arange(len(values)), np.where(found)[0], values[found])


def extract_hand_shape(video_path, keypoint_path, out_path):
    frames = np.unique(np.load(keypoint_path, allow_pickle=True)["data"][:, 0].astype(int))
    index = {f: i for i, f in enumerate(frames)}  # 원본 프레임 번호 → 몇 번째 프레임인지

    open_hand = np.full(len(frames), np.nan)
    closed_hand = np.full(len(frames), np.nan)
    hands_found = np.zeros(len(frames), dtype=int)

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)  # p1과 같이 세로 영상 회전 정보 적용
    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    frame_idx = 0
    while frame_idx <= frames[-1]:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in index:
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            values = [openness(np.array([[p.x, p.y, p.z] for p in hand.landmark]))
                      for hand in (res.multi_hand_world_landmarks or [])[:2]]
            if values:
                i = index[frame_idx]
                open_hand[i], closed_hand[i] = max(values), min(values)
                hands_found[i] = len(values)
        frame_idx += 1

    cap.release()
    hands.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, frames=frames, hands_found=hands_found,
             openness=np.stack([fill_missing(open_hand), fill_missing(closed_hand)], axis=1))
    print(f"[저장] {video_path.name}: {len(frames)}프레임 | 손 0/1/2개 = "
          f"{np.mean(hands_found == 0):.0%}/{np.mean(hands_found == 1):.0%}/{np.mean(hands_found == 2):.0%}"
          f" → {out_path.relative_to(ROOT)}")


def main():
    for video_dir, keypoint_dir, hand_dir in JOBS:
        for video in sorted((ROOT / "data" / video_dir).glob("*/*")):
            if video.suffix.lower() not in VIDEO_EXTS:
                continue
            label = video.parent.name
            keypoint_path = ROOT / "data" / keypoint_dir / label / f"{video.stem}.npz"
            out_path = ROOT / "data" / hand_dir / label / f"{video.stem}.npz"
            if not keypoint_path.exists():
                print(f"[건너뜀] {video.name}: 키포인트 파일이 없음 (p1을 먼저 실행)")
                continue
            if out_path.exists() and not OVERWRITE:
                print(f"[이미 있음] {out_path.relative_to(ROOT)}")
                continue
            extract_hand_shape(video, keypoint_path, out_path)


if __name__ == "__main__":
    main()

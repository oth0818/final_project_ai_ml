# scripts/p1_create_raw_keypoints.py
#
# 영상 → MediaPipe 3D 키포인트(.npz) 추출
#
# [교수님 코드에서 바꾼 점]
#  1) 직접 찍은 영상을 쓸 수 있게 함
#       data/raw_videos/<라벨>/영상.mp4  →  data/raw_keypoints/<라벨>/영상.npz
#     p2는 raw_keypoints 안의 "폴더 이름"을 라벨로 쓰기 때문에 라벨 폴더 안에 저장해야 함
#     (원래 코드는 raw_keypoints 바로 아래에 저장해서 p2가 라벨을 못 찾음)
#  2) 언씬(학습에 안 쓴) 테스트 영상도 같은 방식으로 추출
#       data/test_videos/(<라벨>/)영상.mp4  →  data/test_keypoints/(<라벨>/)영상.npz
#  3) 60fps 영상은 2프레임마다 1장씩 써서 30fps로 맞춤 → 30프레임 = 약 1초로 통일
#  4) 영상마다 Pose 모델을 새로 만들어서 앞 영상의 추적 정보가 섞이지 않게 함
#  5) 이미 추출한 영상은 건너뜀 (다시 뽑으려면 OVERWRITE = True)
#  6) 유튜브 쇼츠는 YOUTUBE_URLS에 라벨별로 넣으면 원래 방식대로 내려받은 뒤 추출
#  7) [과제3 추가] 영상 앞뒤 TRIM_SECONDS초(3초)는 버림
#       혼자 찍으면 녹화 버튼을 누르고 자리로 가는 부분, 끝내러 폰으로 오는 부분이 들어가기 때문
#  8) [과제3 추가] 폰으로 세로로 찍은 영상이 눕혀져서 읽히지 않게 회전 정보를 적용
#
# 저장 형식은 원래와 같음: 행 하나 = (frame, landmark, x, y, z, visibility)

import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
RAW_VIDEO_DIR = ROOT / "data" / "raw_videos"
RAW_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"
TEST_VIDEO_DIR = ROOT / "data" / "test_videos"
RAW_TEST_DIR = ROOT / "data" / "test_keypoints"

for folder in (RAW_VIDEO_DIR, RAW_KEYPOINT_DIR, TEST_VIDEO_DIR, RAW_TEST_DIR):
    folder.mkdir(parents=True, exist_ok=True)

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
TARGET_FPS = 30        # 학습·테스트 모두 이 속도로 맞춤
MODEL_COMPLEXITY = 2   # 교수님 코드와 같음 (처음 실행할 때 모델 파일을 자동으로 내려받음)
MIN_FRAMES = 30        # p2의 SEQ_LENGTH. 사람이 잡힌 프레임이 이보다 적으면 저장 안 함
OVERWRITE = False
TRIM_SECONDS = 3.0     # [과제3 추가] 영상 앞뒤에서 버릴 시간(초). 자르지 않으려면 0
                       # 혼자 찍을 때 녹화 버튼을 누르고 자리로 걸어가는 시간(앞)과
                       # 연주를 끝내고 폰으로 걸어오는 시간(뒤)을 버리려고 3초로 둠

# 유튜브 영상을 쓸 때만 채우기 (라벨 이름: [URL, ...]). 직접 찍은 영상만 쓰면 비워 두기
YOUTUBE_URLS = {
    # "guitar": ["https://youtube.com/shorts/..."],
}


def create_pose_model():
    return mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=MODEL_COMPLEXITY,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def download_youtube(url, label):
    """교수님 코드의 다운로드 함수. 라벨 폴더 안에 저장하도록만 바꿈."""
    from pytubefix import YouTube  # 유튜브를 쓸 때만 필요

    yt = YouTube(url)
    # 제목에 특수문자나 한글이 있으면 윈도우에서 파일이 안 열릴 수 있어서 영상 ID로 저장
    name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{label}_{yt.video_id}")
    out_dir = RAW_VIDEO_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)
    filepath = out_dir / f"{name}.mp4"
    if filepath.exists():
        return filepath

    yt.streams.filter(file_extension="mp4").first().download(
        output_path=str(out_dir), filename=f"{name}.mp4"
    )
    print(f"[다운로드] {filepath}")
    return filepath


def extract_3d_keypoints(video_path, out_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[경고] 영상을 열 수 없음: {video_path}")
        print("    → 경로에 한글·공백이 있으면 C:\\ai_final 같은 영어 경로로 옮겨서 다시 실행")
        return

    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)   # [과제3 추가] 세로 영상 회전 정보 적용

    fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    # 60fps면 step=2 → 0,2,4,...번째 프레임만 사용 (30fps 근처 영상은 전부 사용)
    step = fps / TARGET_FPS if fps > TARGET_FPS * 1.2 else 1.0

    # [과제3 추가] 앞뒤 TRIM_SECONDS초를 버릴 범위 (영상이 너무 짧으면 자르지 않음)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    trim = int(round(TRIM_SECONDS * fps))
    if total <= 2 * trim + MIN_FRAMES * step:
        trim = 0
    keep_from, keep_to = trim, (total - trim if trim else None)

    pose_model = create_pose_model()
    pose_rows = []
    frame_idx = 0   # 원본 영상의 프레임 번호
    used = 0        # 30fps 기준으로 사용한 프레임 수
    detected = 0    # 그중 사람이 잡힌 프레임 수

    while True:
        ret, frame = cap.read()
        if not ret or (keep_to is not None and frame_idx >= keep_to):
            break

        in_range = frame_idx >= keep_from
        if in_range and frame_idx >= round(used * step) + keep_from:
            used += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose_model.process(rgb)

            if res.pose_world_landmarks:
                detected += 1
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    pose_rows.append({
                        "frame": frame_idx,
                        "landmark": i,
                        "x": lm.x,
                        "y": -lm.y,      # flip for unity-like coords
                        "z": lm.z,
                        "visibility": lm.visibility,
                    })

        frame_idx += 1

    cap.release()
    pose_model.close()

    # pose_world_landmarks는 원래 골반(엉덩이 중심)이 원점(0,0,0)인 좌표라서
    # 골반 기준 변환은 따로 하지 않아도 됨
    rate = detected / used if used else 0.0
    if detected < MIN_FRAMES:
        print(f"[건너뜀] {video_path.name}: 사람이 잡힌 프레임 {detected}개 "
              f"(최소 {MIN_FRAMES}개 필요)")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(pose_rows)
    np.savez(out_path, data=df.to_numpy())
    cut = f", 앞뒤 {trim / fps:.1f}초 제외" if trim else ""
    print(f"[저장] {video_path.name}: {fps:.0f}fps → {used}프레임 사용{cut}, "
          f"사람 인식 {rate:.0%} → {out_path.relative_to(ROOT)}")


def collect_jobs():
    """처리할 (영상, 저장할 npz 경로) 목록 만들기"""
    jobs = []

    # 1) 학습용: raw_videos/<라벨>/영상
    for video in sorted(RAW_VIDEO_DIR.iterdir()):
        if video.suffix.lower() in VIDEO_EXTS:
            print(f"[건너뜀] {video.name}: 라벨 폴더 밖의 영상은 처리하지 않음 (Week 11 BAD 영상이면 그대로 둬도 됨)")
    for label_dir in sorted(p for p in RAW_VIDEO_DIR.iterdir() if p.is_dir()):
        for video in sorted(label_dir.iterdir()):
            if video.suffix.lower() in VIDEO_EXTS:
                jobs.append((video, RAW_KEYPOINT_DIR / label_dir.name / f"{video.stem}.npz"))

    # 2) 테스트용(언씬): test_videos 안의 폴더 구조를 그대로 test_keypoints에 만듦
    for video in sorted(TEST_VIDEO_DIR.rglob("*")):
        if video.suffix.lower() in VIDEO_EXTS:
            rel = video.relative_to(TEST_VIDEO_DIR).with_suffix(".npz")
            jobs.append((video, RAW_TEST_DIR / rel))

    return jobs


def main():
    for label, urls in YOUTUBE_URLS.items():
        for url in urls:
            download_youtube(url, label)

    jobs = collect_jobs()
    if not jobs:
        print(f"영상이 없음. {RAW_VIDEO_DIR} 안에 라벨 폴더(예: guitar)를 만들고 영상을 넣어 주세요.")
        return

    for video_path, out_path in jobs:
        if out_path.exists() and not OVERWRITE:
            print(f"[이미 있음] {out_path.relative_to(ROOT)}")
            continue
        extract_3d_keypoints(video_path, out_path)


if __name__ == "__main__":
    main()

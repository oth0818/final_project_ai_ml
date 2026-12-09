# scripts/p9_demo_video.py
#
# 데모 영상 만들기 → results/demo_video.mp4
#   테스트 영상 15개(학습에 안 쓴 12/2 영상)를 차례로 틀면서 최종 모델(p6)의 예측을 영상 옆에 띄움
#   - 매 프레임: 바로 앞 30프레임(약 1초)을 보고 낸 예측과 클래스별 확률, 틀린 프레임은 빨간 테두리
#   - 영상마다 최종 판정: p7과 같은 방법 (15프레임 간격으로 자른 30프레임 구간들의 확률 평균)
#   - 얼굴은 모자이크: MediaPipe Pose의 얼굴 점(코·눈·귀·입) 둘레를 넉넉하게 가림
#   - 모델 설명은 넣지 않고 맨 앞에 클래스 이름만 보여 줌 (최종 안내의 데모 조건)
# 원본 영상(data/test_videos)은 얼굴이 나와서 깃허브에 안 올렸으므로 원본이 있는 PC에서만 돌아감
#
# 실행: python scripts/p9_demo_video.py

import json
from functools import lru_cache
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import p6_train_improved as p6
from p2_create_dataset import load_raw_keypoints

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT / "data" / "test_videos"
KEYPOINT_DIR = ROOT / "data" / "test_keypoints"
HAND_DIR = ROOT / "data" / "test_hands"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
RESULT_DIR = ROOT / "results"
OUT_PATH = RESULT_DIR / "demo_video.mp4"

W, H = 1920, 1080
FPS = 30000 / 1001  # 아이폰 영상과 같은 29.97fps

KOREAN = {"conduct": "지휘", "drums": "드럼", "guitar": "기타", "piano": "피아노", "violin": "바이올린"}
COLOR = {"conduct": (124, 77, 255), "drums": (239, 125, 0), "guitar": (46, 160, 67),
         "piano": (30, 136, 229), "violin": (216, 27, 96)}
VIEW = {"01": "정면", "02": "옆모습", "03": "옆모습"}
BG, PANEL, GRAY, WHITE = (18, 22, 32), (30, 36, 50), (150, 158, 175), (255, 255, 255)
GREEN, RED = (67, 190, 90), (229, 57, 53)

FONT_FILES = ["C:/Windows/Fonts/malgunbd.ttf",                        # 윈도우: 맑은 고딕
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]  # 리눅스: Noto Sans CJK


@lru_cache(maxsize=None)
def font(size):
    for path in FONT_FILES:
        if Path(path).exists():
            return ImageFont.truetype(path, size, index=1 if path.endswith(".ttc") else 0)
    return ImageFont.load_default()


def text(draw, xy, s, size, color=WHITE, anchor="la"):
    draw.text(xy, s, font=font(size), fill=color, anchor=anchor)


def load_model(num_classes):
    model = p6.build_model(p6.num_features(), num_classes)
    model.load_state_dict(torch.load(p6.MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    return model


def predict_clip(model, motion, hand):
    """motion (T,33,3), hand (T,2) → 프레임마다 확률 (T,클래스 수, 앞 29프레임은 NaN), 영상 최종 확률"""
    starts = range(len(motion) - 29)  # 구간 s는 s~s+29 프레임
    X = np.array([motion[s:s + 30].reshape(30, 99) for s in starts], dtype=np.float32)
    Hd = np.array([hand[s:s + 30] for s in starts], dtype=np.float32)
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(p6.make_features(X, Hd))), dim=1).numpy()

    per_frame = np.full((len(motion), probs.shape[1]), np.nan)
    per_frame[29:] = probs           # 프레임 t는 t-29~t 구간의 예측
    final = probs[::15].mean(axis=0)  # 0, 15, 30...에서 시작하는 구간 = p5/p7과 같은 구간
    return per_frame, final


def face_box(lm, shape):
    """MediaPipe Pose 점 → 얼굴을 덮는 사각형 (x0, y0, x1, y1)
       크기는 어깨~엉덩이 길이로 잡음 (고개를 숙여도 줄어들지 않게)"""
    h, w = shape[:2]
    xy = np.array([(p.x * w, p.y * h) for p in lm])
    face = xy[:11]  # 0~10: 코, 눈, 귀, 입
    torso = np.linalg.norm(xy[[11, 12]].mean(axis=0) - xy[[23, 24]].mean(axis=0))
    r = 0.45 * torso
    cx, cy = face.mean(axis=0)
    return cx - r, cy - 1.3 * r, cx + r, cy + r  # 머리카락 쪽(위)을 더 넉넉하게


def mosaic(frame, box):
    """box 안을 8x8 칸 모자이크로 바꿈"""
    h, w = frame.shape[:2]
    x0, y0 = max(int(box[0]), 0), max(int(box[1]), 0)
    x1, y1 = min(int(box[2]), w), min(int(box[3]), h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    small = cv2.resize(frame[y0:y1, x0:x1], (8, 8), interpolation=cv2.INTER_AREA)
    frame[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)


def blurred_frames(path, frame_ids, size=(608, 1080)):
    """원본 영상에서 frame_ids 프레임만 순서대로 읽어 얼굴을 모자이크하고 size로 줄여서 돌려줌
       최근 5프레임의 얼굴 사각형을 모두 덮어서 고개를 빨리 돌려도 얼굴이 드러나지 않게 함"""
    wanted = set(int(f) for f in frame_ids)
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)  # p1과 같이 세로 영상으로 돌림
    recent = []
    with mp.solutions.pose.Pose(model_complexity=1) as pose:
        idx = 0
        while idx <= max(wanted):
            ok, frame = cap.read()
            if not ok:
                break
            if idx in wanted:
                found = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).pose_landmarks
                if found:
                    recent = (recent + [face_box(found.landmark, frame.shape)])[-5:]
                if recent:
                    box = np.array(recent)
                    mosaic(frame, (box[:, 0].min(), box[:, 1].min(), box[:, 2].max(), box[:, 3].max()))
                else:  # 아직 사람을 못 찾았으면 화면 전체를 가림
                    mosaic(frame, (0, 0, frame.shape[1], frame.shape[0]))
                yield cv2.resize(frame, size)
            idx += 1
    cap.release()


def draw_frame(video_frame, info, t):
    """얼굴을 가린 테스트 영상 한 프레임 + 예측 정보 → 1920x1080 화면"""
    names, true_name = info["names"], info["true"]
    probs = info["per_frame"][t]
    ready = not np.isnan(probs[0])
    pred_name = names[int(np.argmax(probs))] if ready else None

    canvas = Image.new("RGB", (W, H), BG)
    canvas.paste(Image.fromarray(cv2.cvtColor(video_frame, cv2.COLOR_BGR2RGB)), (64, 0))
    draw = ImageDraw.Draw(canvas)
    if ready and pred_name != true_name:  # 틀린 프레임은 영상에 빨간 테두리
        draw.rectangle((64, 0, 671, 1079), outline=RED, width=10)

    # 위: 어떤 영상인지
    text(draw, (736, 40), f"테스트 영상 {info['index']} / {info['total']}   {info['clip']}", 34)
    text(draw, (736, 92), f"{VIEW[info['clip'][-2:]]} · 학습에 쓰지 않은 영상", 24, GRAY)

    # 지금 예측
    if ready:
        draw.rounded_rectangle((736, 150, 1856, 300), 20, fill=COLOR[pred_name])  # 왼쪽 띠 = 클래스 색
        draw.rounded_rectangle((760, 150, 1856, 300), 20, fill=(40, 46, 62))
        text(draw, (796, 225), f"지금 예측  {KOREAN[pred_name]}  {pred_name.upper()}", 56, anchor="lm")
        text(draw, (1820, 225), f"{probs.max():.2f}", 52, anchor="rm")
        ok = pred_name == true_name
        draw.rounded_rectangle((736, 316, 1180, 372), 14, fill=GREEN if ok else RED)
        text(draw, (758, 344), "맞음" if ok else f"틀림 · 정답은 {KOREAN[true_name]}", 28, anchor="lm")
    else:
        draw.rounded_rectangle((736, 150, 1856, 300), 20, fill=(70, 76, 90))
        text(draw, (772, 225), "판단 중…", 52, anchor="lm")

    # 클래스별 확률
    draw.rounded_rectangle((736, 400, 1856, 760), 16, fill=PANEL)
    text(draw, (760, 416), "클래스별 확률 (지난 30프레임)", 20, GRAY)
    for i, name in enumerate(names):
        y = 482 + i * 60
        p = float(probs[i]) if ready else 0.0
        text(draw, (760, y), KOREAN[name], 28, WHITE if name == pred_name else GRAY, anchor="lm")
        if name == true_name:
            text(draw, (900, y), "정답", 18, GREEN, anchor="lm")
        draw.rectangle((980, y - 12, 1700, y + 12), fill=(52, 58, 72))
        draw.rectangle((980, y - 12, 980 + int(720 * p), y + 12), fill=COLOR[name])
        text(draw, (1820, y), f"{p:.2f}", 24, anchor="rm")

    # 이 영상 최종 판정 (p7과 같은 방법)
    final_name = names[int(np.argmax(info["final"]))]
    final_ok = final_name == true_name
    draw.rounded_rectangle((736, 784, 1856, 880), 16, fill=PANEL, outline=GREEN if final_ok else RED, width=4)
    text(draw, (760, 832), "이 영상 최종 판정", 24, GRAY, anchor="lm")
    verdict = f"{KOREAN[final_name]}  ·  {'맞음' if final_ok else '틀림 (정답 ' + KOREAN[true_name] + ')'}"
    text(draw, (1820, 832), verdict, 34, GREEN if final_ok else RED, anchor="rm")

    # 아래: 프레임별 예측 기록
    text(draw, (736, 912), "프레임별 예측   초록 = 맞음   빨강 = 틀림   회색 = 판단 중", 20, GRAY)
    status = info["status"]
    seg = 1120 / len(status)
    for j, s in enumerate(status):
        color = [(90, 96, 110), GREEN, RED][s]
        draw.rectangle((736 + j * seg, 952, 736 + (j + 1) * seg, 976), fill=color)
    px = 736 + (t + 0.5) * seg
    draw.rectangle((px - 3, 944, px + 3, 984), fill=WHITE)
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def intro(names, writer):
    """맨 앞: 제목과 클래스 이름만 (모델 설명은 넣지 않음)"""
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)
    text(draw, (W / 2, 330), "에어 악기 인식", 72, anchor="mm")
    x = W / 2 - (5 * 300 + 4 * 24) / 2
    for i, name in enumerate(names):  # 클래스 이름 안내
        left = x + i * 324
        draw.rounded_rectangle((left, 470, left + 300, 610), 20, fill=COLOR[name])
        text(draw, (left + 150, 520), KOREAN[name], 44, anchor="mm")
        text(draw, (left + 150, 578), name, 28, anchor="mm")
    frame = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    for _ in range(int(4 * FPS)):
        writer.write(frame)


def main():
    if not VIDEO_DIR.exists():
        print("data/test_videos에 원본 테스트 영상이 없어서 데모 영상을 만들 수 없음 (얼굴 때문에 레포에 안 올림)")
        return
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    names = sorted(labels, key=labels.get)
    model = load_model(len(names))

    # 정면 5개를 먼저, 옆모습 10개를 나중에
    clips = [(name, view) for view in ["01", "02", "03"] for name in names]

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUT_PATH), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    intro(names, writer)

    for k, (name, view) in enumerate(clips):
        clip = f"{name}_test_{view}"
        motion = load_raw_keypoints(KEYPOINT_DIR / name / f"{clip}.npz")  # (T,33,3)
        hand_file = np.load(HAND_DIR / name / f"{clip}.npz")
        per_frame, final = predict_clip(model, motion, hand_file["openness"])
        true_id = labels[name]
        status = [0 if np.isnan(p[0]) else (1 if np.argmax(p) == true_id else 2) for p in per_frame]
        info = {"names": names, "true": name, "clip": clip, "index": k + 1, "total": len(clips),
                "per_frame": per_frame, "final": final, "status": status}

        # 키포인트가 있는 프레임(앞뒤 3초는 p1에서 잘라서 없음)만 원본에서 읽음
        frames = blurred_frames(VIDEO_DIR / name / f"{clip}.MOV", hand_file["frames"])
        for t, frame in enumerate(frames):
            writer.write(draw_frame(frame, info, t))
        print(f"{clip}: 정답 {name}, 최종 판정 {names[int(np.argmax(final))]}")

    writer.release()
    print(f"저장: {OUT_PATH}")


if __name__ == "__main__":
    main()

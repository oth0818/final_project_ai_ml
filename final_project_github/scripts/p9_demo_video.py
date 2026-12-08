# scripts/p9_demo_video.py
#
# 데모 영상 만들기 → results/demo_video.mp4
#   테스트 영상 15개(학습에 안 쓴 12/2 영상)를 차례로 틀면서 개선 모델(p6)의 예측을 화면에 띄움
#   - 매 프레임: 바로 앞 30프레임(약 1초)을 보고 낸 예측과 클래스별 확률
#   - 영상마다 최종 판정: p7과 같은 방법 (15프레임 간격으로 자른 30프레임 구간들의 확률 평균)
#   - 왼쪽 그림: 키포인트 33점을 이어 그린 전신 (원본 영상은 얼굴이 나와서 넣지 않음)
#   - 오른쪽 아래 그림: 모델에 들어가는 상체 15점 (어깨 기준으로 돌리고 크기를 맞춘 뒤)
#   - 맨 앞에 클래스 이름 안내, 맨 뒤에 정확도 요약
# 원본 영상 없이 키포인트(data/test_keypoints, data/test_hands)만 쓰므로 깃허브에 있는 파일만으로 돌아감
#
# 실행: python scripts/p9_demo_video.py

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

import p6_train_improved as p6
from p2_create_dataset import load_raw_keypoints

ROOT = Path(__file__).resolve().parent.parent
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
VIEW = {"01": "정면", "02": "옆모습 1", "03": "옆모습 2"}
BG, PANEL, GRAY, WHITE = (18, 22, 32), (30, 36, 50), (150, 158, 175), (255, 255, 255)
GREEN, RED = (67, 190, 90), (229, 57, 53)

# 상체 15점 사이를 잇는 선 (MediaPipe 번호)
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (15, 17), (15, 19), (15, 21), (17, 19),
         (16, 18), (16, 20), (16, 22), (18, 20), (11, 23), (12, 24), (23, 24)]
# 다리 (엉덩이 → 무릎 → 발목 → 발)
LEG_EDGES = [(23, 25), (25, 27), (27, 29), (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)]
YELLOW = (255, 200, 80)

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


def draw_skeleton(draw, window, box):
    """window: (30,33,3) 지금까지 30프레임 → 어깨 기준으로 맞춘 마지막 프레임의 상체를 정면에서 본 모습"""
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, 16, fill=PANEL)
    text(draw, (x0 + 20, y0 + 16), "모델 입력: 어깨 기준 상체 15점", 20, GRAY)
    pts = p6.shoulder_norm(window[None])[0, -1]  # (33,3), 어깨 너비 = 1
    cx, cy, scale = (x0 + x1) / 2, y0 + 140, 105

    def screen(i):  # 오른쪽 어깨가 +x라서 화면에서는 왼쪽에 그림 (카메라에서 본 모습)
        return cx - pts[i, 0] * scale, cy - pts[i, 1] * scale

    for a, b in EDGES:
        draw.line([screen(a), screen(b)], fill=(225, 230, 240), width=4)
    neck = (screen(11)[0] + screen(12)[0]) / 2, (screen(11)[1] + screen(12)[1]) / 2
    draw.line([neck, screen(0)], fill=(225, 230, 240), width=4)
    for i in p6.UPPER_BODY:
        x, y = screen(i)
        r = 9 if i == 0 else 6
        draw.ellipse((x - r, y - r, x + r, y + r), fill=YELLOW if i in (15, 16) else WHITE)


def draw_body(draw, motion, t, box, wrong=False):
    """원본 영상 대신 키포인트 33점(엉덩이 가운데가 0, 미터 단위)을 카메라에서 본 그대로 이어 그림"""
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, 16, fill=PANEL, outline=RED if wrong else None, width=8)  # 틀리면 빨간 테두리
    text(draw, (x0 + 24, y0 + 20), "키포인트 33점으로 그린 모습", 22, GRAY)
    text(draw, (x0 + 24, y0 + 54), "노란 꼬리 = 손목이 지난 30프레임 동안 지나간 자리", 18, GRAY)
    cx, cy, scale = (x0 + x1) / 2, y0 + 570, 500  # 엉덩이 가운데를 (cx, cy)에, 1m = 500픽셀

    def screen(p):  # 키포인트는 y가 위로 갈수록 커서 화면에서는 뒤집음
        return cx + p[0] * scale, cy - p[1] * scale

    # 손목 꼬리: 지난 30프레임의 손목 위치, 오래된 것일수록 어둡게
    for k in range(max(0, t - 29), t + 1):
        fade = (k - (t - 30)) / 30
        color = tuple(int(PANEL[c] + (YELLOW[c] - PANEL[c]) * fade) for c in range(3))
        for i in (15, 16):
            x, y = screen(motion[k, i])
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)

    pts = motion[t]
    for a, b in EDGES + LEG_EDGES:
        draw.line([screen(pts[a]), screen(pts[b])], fill=(225, 230, 240), width=6)
    head = screen(pts[[0, 7, 8]].mean(axis=0))  # 머리: 코와 두 귀의 가운데에 원
    neck = screen((pts[11] + pts[12]) / 2)
    draw.line([neck, head], fill=(225, 230, 240), width=6)
    r = 0.10 * scale
    draw.ellipse((head[0] - r, head[1] - r, head[0] + r, head[1] + r), fill=PANEL, outline=(225, 230, 240), width=6)
    for i in [11, 12, 13, 14, 23, 24, 25, 26, 27, 28, 15, 16]:  # 어깨·팔꿈치·엉덩이·무릎·발목, 손목은 노란 점
        x, y = screen(pts[i])
        rr = 10 if i in (15, 16) else 7
        draw.ellipse((x - rr, y - rr, x + rr, y + rr), fill=YELLOW if i in (15, 16) else WHITE)


def draw_frame(info, t):
    """키포인트 한 프레임 + 예측 정보 → 1920x1080 화면"""
    names, true_name = info["names"], info["true"]
    probs = info["per_frame"][t]
    ready = not np.isnan(probs[0])
    pred_name = names[int(np.argmax(probs))] if ready else None

    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)
    draw_body(draw, info["motion"], t, (64, 24, 672, 1056), wrong=ready and pred_name != true_name)

    # 위: 어떤 영상인지
    text(draw, (736, 40), f"테스트 영상 {info['index']} / {info['total']}   {info['clip']}", 34)
    text(draw, (736, 92), f"{VIEW[info['clip'][-2:]]} · 12/2 촬영 · 서서 연주 · 학습에 쓰지 않은 영상", 24, GRAY)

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
        text(draw, (772, 225), "판단 중…  (1초 모으는 중)", 52, anchor="lm")

    # 클래스별 확률
    draw.rounded_rectangle((736, 400, 1440, 760), 16, fill=PANEL)
    text(draw, (760, 416), "클래스별 확률 (지난 30프레임)", 20, GRAY)
    for i, name in enumerate(names):
        y = 482 + i * 60
        p = float(probs[i]) if ready else 0.0
        text(draw, (760, y), KOREAN[name], 28, WHITE if name == pred_name else GRAY, anchor="lm")
        if name == true_name:
            text(draw, (900, y), "정답", 18, GREEN, anchor="lm")
        draw.rectangle((960, y - 12, 1340, y + 12), fill=(52, 58, 72))
        draw.rectangle((960, y - 12, 960 + int(380 * p), y + 12), fill=COLOR[name])
        text(draw, (1420, y), f"{p:.2f}", 24, anchor="rm")

    # 모델 입력 그림
    motion = info["motion"]
    draw_skeleton(draw, motion[max(0, t - 29):t + 1], (1464, 400, 1856, 760))

    # 이 영상 최종 판정 (p7과 같은 방법)
    final_name = names[int(np.argmax(info["final"]))]
    final_ok = final_name == true_name
    draw.rounded_rectangle((736, 784, 1856, 880), 16, fill=PANEL, outline=GREEN if final_ok else RED, width=4)
    text(draw, (760, 832), "이 영상 최종 판정 (모든 구간 평균)", 24, GRAY, anchor="lm")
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
    text(draw, (736, 1020), "모델: 상체 15점 → 어깨 기준 정렬 → 위치 + 속도 + 손 모양 → 1D CNN  (p6_train_improved.py)",
         20, GRAY)
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def card(lines, seconds, writer):
    """글자만 있는 화면. lines: (글자, 크기, 색) 목록"""
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)
    y = H / 2 - sum(size * 1.9 for _, size, _ in lines) / 2
    for s, size, color in lines:
        text(draw, (W / 2, y + size), s, size, color, anchor="mm")
        y += size * 1.9
    frame = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    for _ in range(int(seconds * FPS)):
        writer.write(frame)


def intro(names, writer):
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)
    text(draw, (W / 2, 190), "에어 악기 인식 데모", 72, anchor="mm")
    text(draw, (W / 2, 280), "빈손으로 악기 연주 흉내를 내면 어떤 악기인지 맞힙니다", 32, (200, 208, 222), anchor="mm")
    x = W / 2 - (5 * 300 + 4 * 24) / 2
    for i, name in enumerate(names):  # 클래스 이름 안내
        left = x + i * 324
        draw.rounded_rectangle((left, 380, left + 300, 520), 20, fill=COLOR[name])
        text(draw, (left + 150, 430), KOREAN[name], 44, anchor="mm")
        text(draw, (left + 150, 488), name, 28, anchor="mm")
    text(draw, (W / 2, 640), "학습: 11/25에 앉아서 찍은 영상 30개", 32, anchor="mm")
    text(draw, (W / 2, 700), "이 데모: 12/2에 서서 찍은 테스트 영상 15개 (학습에 안 씀) · 악기마다 정면 1개 + 옆모습 2개", 32,
         anchor="mm")
    text(draw, (W / 2, 790), "왼쪽 = 테스트 영상에서 뽑은 키포인트 33점을 이어 그린 모습 (원본 영상 대신)", 28, GRAY,
         anchor="mm")
    text(draw, (W / 2, 840), "오른쪽 예측 = 바로 앞 30프레임(약 1초) 동안의 상체 움직임을 보고 모델이 낸 답", 28, GRAY,
         anchor="mm")
    frame = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    for _ in range(int(6 * FPS)):
        writer.write(frame)


def main():
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    names = sorted(labels, key=labels.get)
    model = load_model(len(names))

    # 정면 5개를 먼저, 옆모습 10개를 나중에
    clips = [(name, view) for view in ["01", "02", "03"] for name in names]

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUT_PATH), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    intro(names, writer)

    results = []
    for k, (name, view) in enumerate(clips):
        clip = f"{name}_test_{view}"
        if name == names[0] and view in ("01", "02"):  # 정면 묶음, 옆모습 묶음이 시작할 때만
            title = "정면에서 찍은 테스트 영상 5개" if view == "01" else "옆에서 찍은 테스트 영상 10개"
            card([(title, 60, WHITE)], 1.5, writer)

        motion = load_raw_keypoints(KEYPOINT_DIR / name / f"{clip}.npz")  # (T,33,3)
        hand_file = np.load(HAND_DIR / name / f"{clip}.npz")
        per_frame, final = predict_clip(model, motion, hand_file["openness"])
        true_id = labels[name]
        status = [0 if np.isnan(p[0]) else (1 if np.argmax(p) == true_id else 2) for p in per_frame]
        info = {"names": names, "true": name, "clip": clip, "index": k + 1, "total": len(clips),
                "motion": motion, "per_frame": per_frame, "final": final, "status": status}
        results.append((clip, view, names[int(np.argmax(final))], name))

        for t in range(len(motion)):  # 키포인트 한 프레임 = 화면 한 장
            writer.write(draw_frame(info, t))
        print(f"{clip}: 정답 {name}, 최종 판정 {results[-1][2]}")

    # 마지막: 정확도 요약
    correct = [r for r in results if r[2] == r[3]]
    front = [r for r in correct if r[1] == "01"]
    wrong = [f"{r[0]} → {KOREAN[r[2]]}" for r in results if r[2] != r[3]]
    lines = [("결과 · 학습에 안 쓴 테스트 영상 15개", 56, WHITE),
             (f"영상 단위 {len(correct)}/{len(results)} = {len(correct) / len(results):.1%}", 48, GREEN),
             (f"정면 {len(front)}/5   ·   옆모습 {len(correct) - len(front)}/10", 40, WHITE)]
    if wrong:
        lines.append(("틀린 영상: " + ",  ".join(wrong), 30, (255, 170, 160)))
    baseline = RESULT_DIR / "test_results.csv"  # p5_test.py 결과
    if baseline.exists():
        n = int(pd.read_csv(baseline)["correct"].sum())
        lines.append((f"비교: 베이스라인 MLP (33점 좌표 그대로) {n}/15 = {n / 15:.1%}", 30, GRAY))
    card(lines, 7, writer)

    writer.release()
    print(f"저장: {OUT_PATH}")


if __name__ == "__main__":
    main()

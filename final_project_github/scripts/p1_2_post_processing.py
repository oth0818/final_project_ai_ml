# scripts/p1_2_post_processing.py
#
# Assignment: 3D Motion Data Post-Processing (기말 프로젝트 영상으로 진행)
#   2. Problem Identification : 원본 모션을 Viser로 보고 문제 찾기  → VISUALIZE = "raw_vs_target"
#   3. Post-processing        : 교수님 높이 보정을 그대로 적용 (필수)
#                               + [보너스] 추가 후처리 5단계 (refine_motion)
#   4. Results & Analysis     : 원본 / 교수님 보정 / 보너스를 수치·그래프로 비교 → data/processed/report/
#
# [교수님 코드에서 바꾼 점]
#   [수정] raw_keypoints/<라벨>/*.npz 를 찾음 (라벨 폴더 밖 파일은 건너뜀, INCLUDE_ROOT_FILES로 변경)
#          원래는 raw_keypoints 바로 아래만 찾아서, 기말 프로젝트처럼 라벨 폴더에 넣으면 0개로 나옴
#   [수정] 결과를 data/processed/<라벨>/ 에 라벨별로 저장
#   [수정] 마지막 Viser 예시가 테니스 파일로 고정돼 있던 것 → 내가 처리한 파일을 보여 줌
#   [추가] 보너스 후처리(5단계), 보고서용 그래프·수치 저장
#   교수님 높이 보정(create_height_corrected_target)과 Unity CSV 저장(export_unity_csv)은 그대로 둠
#
# 실행: python scripts/p1_2_post_processing.py
# 결과:
#   data/processed/<라벨>/<이름>_raw.npy           원본 (T,33,3)
#   data/processed/<라벨>/<이름>_target.npy, .csv  교수님 높이 보정 결과 (csv는 Unity용)
#   data/processed/<라벨>/<이름>_refined.npy, .csv 보너스 후처리 결과 (csv는 Unity용)
#   data/processed/report/<이름>_problems.png  원본 데이터의 문제 (2번 슬라이드)
#   data/processed/report/<이름>_required.png  원본 vs 교수님 보정 (4번 슬라이드)
#   data/processed/report/<이름>_bonus.png     교수님 보정 vs 보너스 (5번 슬라이드)
#   data/processed/report/<이름>_snapshot.png  손이 가장 크게 튄 프레임의 뼈대
#   data/processed/report/<이름>_metrics.txt   원본 / 교수님 보정 / 보너스 수치 표
#   data/processed/report/summary.csv, summary.png  모든 영상 요약
#   (<이름>이 라벨로 시작하지 않으면 앞에 라벨을 붙임. 예: guitar 폴더의 take1 → guitar_take1)

import os
import sys
from glob import glob

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter      # [보너스] 떨림 줄이기 / 바닥 높이 부드럽게
from scipy.ndimage import median_filter     # [보너스] 튀는 값 찾기
import matplotlib                           # [추가] 보고서용 그래프 (파일로만 저장)
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")
REPORT_DIR = os.path.join(OUT_DIR, "report")    # [추가] 보고서용 그래프·수치 저장 위치

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# [추가] 마지막에 Viser로 보여 줄 것
#   "raw_vs_target"    : 왼쪽 = 원본, 오른쪽 = 교수님 높이 보정 (문제 찾기, 필수 비교)
#   "target_vs_refined": 왼쪽 = 교수님 높이 보정, 오른쪽 = 보너스 후처리
#   None               : 띄우지 않음
VISUALIZE = "target_vs_refined"
VIS_FILE = "conduct_02"      # Viser로 볼 파일 이름의 일부 (예: "violin_01"). 비워 두면 첫 번째 파일
INCLUDE_ROOT_FILES = False   # [추가] raw_keypoints 바로 아래(라벨 폴더 밖) 파일도 처리할지
FPS = 30

# 그래프 색과 이름 (원본 / 교수님 보정 / 보너스)
COLORS = {"raw": "tab:gray", "target": "tab:orange", "refined": "tab:green"}
NAMES = {"raw": "raw", "target": "provided", "refined": "bonus"}


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def load_visibility(npz_path):
    """[보너스] 관절이 얼마나 잘 보였는지(visibility, 0~1)를 (T,33)으로 읽는다.
    원래 load_raw_keypoints는 이 값을 버리는데, 가려진 관절을 더 엄격하게 검사하려고 쓴다."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])
    df = df.sort_values(["frame", "landmark"])
    return df["visibility"].to_numpy(dtype=float).reshape(-1, 33)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


# =====================================================================
# [보너스] 추가 후처리 (Implement additional post-processing methods)
#   찾은 문제                                    → 고치는 단계
#   1) 손이 몸 앞을 지나거나 가려지면 한두 프레임 순간이동 → remove_spikes
#   2) 앉아서 찍어 하체(엉덩이·무릎·발)가 화면 밖 → MediaPipe가 추측한
#      다리 위치가 프레임마다 흔들림                  → freeze_hidden_joints
#   3) 팔 길이가 프레임마다 늘었다 줄었다 함       → fix_bone_lengths
#   4) 관절이 덜덜 떨림 (특히 손, 앞뒤 z축)        → smooth_motion
#   5) 교수님 높이 보정: 매 프레임 발끝을 바닥에 붙여서, 추측한 발이 흔들리면
#      몸 전체가 들썩이고, 발 점이 바닥 아래로 내려가면 0으로 잘림 → stable_ground
# =====================================================================
FOOT_JOINTS = [27, 28, 29, 30, 31, 32]   # 발목, 뒤꿈치, 발끝 (왼쪽/오른쪽)
HAND_JOINTS = list(range(15, 23))        # 손목, 새끼·검지·엄지
LEFT_HAND, RIGHT_HAND = [15, 17, 19, 21], [16, 18, 20, 22]
LOWER_BODY = list(range(23, 33))        # 엉덩이, 무릎, 발목, 뒤꿈치, 발끝
ARM_BONES = [(11, 13), (13, 15), (12, 14), (14, 16)]   # 위팔, 아래팔 (왼쪽/오른쪽)

# 몸통 → 손끝/발끝 순서의 뼈 (부모, 자식)
LIMB_CHAIN = [
    (23, 25), (25, 27), (27, 29), (27, 31),                 # 왼다리
    (24, 26), (26, 28), (28, 30), (28, 32),                 # 오른다리
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),       # 왼팔
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),       # 오른팔
]
# 왼쪽 ↔ 오른쪽 관절 번호
MIRROR = {11: 12, 13: 14, 15: 16, 17: 18, 19: 20, 21: 22,
          23: 24, 25: 26, 27: 28, 29: 30, 31: 32}
MIRROR.update({v: k for k, v in MIRROR.items()})


def _odd_window(window, T):
    """필터 창 크기는 홀수이고 데이터 길이보다 작아야 한다."""
    window = min(window, T if T % 2 == 1 else T - 1)
    return max(window, 5)


def remove_spikes(seq, visibility, window=7, thr=0.10, thr_hidden=0.06):
    """[1단계] 튀는 값 지우기
    앞뒤 window 프레임의 중앙값에서 thr(m) 넘게 벗어난 점은 순간이동으로 본다.
    잘 안 보이는 관절(visibility < 0.5)은 추정값이라 더 엄격하게(thr_hidden) 본다.
    지운 점은 앞뒤의 정상 값으로 이어서(선형 보간) 채운다."""
    T = len(seq)
    median = median_filter(seq, size=(_odd_window(window, T), 1, 1), mode="nearest")
    dist = np.linalg.norm(seq - median, axis=2)                       # (T,33) 중앙값과의 거리
    bad = dist > np.where(visibility < 0.5, thr_hidden, thr)          # (T,33) 튀는 점

    out = seq.copy()
    t = np.arange(T)
    for j in range(seq.shape[1]):
        b = bad[:, j]
        if b.any() and (~b).sum() >= 2:
            for k in range(3):
                out[b, j, k] = np.interp(t[b], t[~b], seq[~b, j, k])
    return out, bad


def freeze_hidden_joints(seq, visibility, thr=0.5):
    """[2단계] 화면에 거의 안 나온 하체 관절 고정
    앉아서 찍으면 엉덩이·무릎·발이 화면 밖이거나 가려져서 MediaPipe가 위치를 추측하는데,
    이 추측값이 프레임마다 흔들린다 (에어 악기는 상체 동작이라 다리는 실제로 거의 안 움직임).
    영상 전체에서 visibility 평균이 thr보다 낮은 하체 관절은
    엉덩이 중심 기준으로 영상 전체의 중앙값 위치에 고정한다."""
    hip = (seq[:, 23] + seq[:, 24]) / 2
    frozen = [j for j in LOWER_BODY if visibility[:, j].mean() < thr]
    out = seq.copy()
    for j in frozen:
        out[:, j] = hip + np.median(seq[:, j] - hip, axis=0)
    return out, frozen


def fix_bone_lengths(seq, visibility):
    """[3단계] 뼈 길이 맞추기
    사람의 뼈 길이는 변하지 않으므로, 팔·다리 뼈마다 길이를 영상 전체의 대표값(중앙값)으로 고정한다.
    대표값은 두 관절이 잘 보인 프레임에서 구하고, 왼쪽·오른쪽을 평균해 좌우 길이를 같게 한다.
    뼈의 방향은 그대로 두고 길이만 바꾸며, 몸통에서 손끝/발끝 쪽으로 차례로 다시 이어 붙인다."""
    target = {}
    for p, c in LIMB_CHAIN:
        length = np.linalg.norm(seq[:, c] - seq[:, p], axis=1)
        good = (visibility[:, p] > 0.5) & (visibility[:, c] > 0.5)
        target[(p, c)] = np.median(length[good]) if good.sum() > 30 else np.median(length)
    target = {(p, c): (L + target.get((MIRROR[p], MIRROR[c]), L)) / 2 for (p, c), L in target.items()}

    out = seq.copy()
    for p, c in LIMB_CHAIN:
        direction = seq[:, c] - seq[:, p]
        direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-9
        out[:, c] = out[:, p] + direction * target[(p, c)]
    return out, target


def smooth_motion(seq, window=9, window_z=15, poly=3):
    """[4단계] 떨림 줄이기 (Savitzky-Golay 필터)
    앞뒤 몇 프레임을 곡선으로 맞춰서 잔떨림만 없애고, 드럼을 내려치는 것 같은 빠르고 큰 동작은 살린다.
    카메라 하나로는 앞뒤 거리(z)를 잘 모르기 때문에 z축은 창을 더 크게 해서 더 세게 부드럽게 한다."""
    T = len(seq)
    out = savgol_filter(seq, _odd_window(window, T), poly, axis=0)
    out[:, :, 2] = savgol_filter(seq[:, :, 2], _odd_window(window_z, T), poly, axis=0)
    return out


def stable_ground(seq, window=31):
    """[5단계] 바닥 높이 안정화 (교수님 create_height_corrected_target의 개선판)
    - 발끝(31, 32)만이 아니라 발목·뒤꿈치까지 6개 점 중 가장 낮은 점을 바닥으로 본다
      → 뒤꿈치가 바닥 아래로 내려가서 0으로 잘리는 일이 없다.
    - 바닥 높이를 매 프레임 그대로 쓰지 않고 약 1초(window 프레임) 단위로 부드럽게 바꾼다
      → 발의 떨림이 몸 전체로 옮겨가 몸이 들썩이는 것을 막는다.
    - 단, 부드럽게 한 높이보다 발이 더 내려가는 프레임은 그 발 높이를 바닥으로 써서
      발이 바닥을 뚫지 않게 한다 (그래서 clamp가 필요 없다)."""
    lowest = seq[:, FOOT_JOINTS, 1].min(axis=1)                        # (T,) 프레임별 가장 낮은 발
    ground = savgol_filter(lowest, _odd_window(window, len(seq)), 2)
    ground = np.minimum(ground, lowest)
    out = seq.copy()
    out[:, :, 1] -= ground[:, None]
    return out


def refine_motion(raw_seq, visibility):
    """[보너스] 5단계 후처리를 차례로 적용.
    반환: (개선된 (T,33,3), 튀는 점 표시 (T,33), 고정한 하체 관절 번호 목록)"""
    seq, bad = remove_spikes(raw_seq, visibility)
    seq, frozen = freeze_hidden_joints(seq, visibility)
    seq, _ = fix_bone_lengths(seq, visibility)
    seq = smooth_motion(seq)
    seq = stable_ground(seq)
    return seq, bad, frozen


# =====================================================================
# [추가] 결과 비교: 수치 + 그래프 (4. Results & Analysis)
# =====================================================================
def motion_metrics(seq):
    """모션 품질을 숫자로 잰다. 마지막 항목(손목이 움직인 크기)만 '줄면 안 되는' 값이고,
    나머지는 작을수록 좋다."""
    acc = np.linalg.norm(np.diff(seq, 2, axis=0), axis=2) * 1000      # 프레임 사이 가속도 (mm/frame^2)
    acc_z = np.abs(np.diff(seq[:, :, 2], 2, axis=0)) * 1000
    hand_vel = np.linalg.norm(np.diff(seq[:, HAND_JOINTS], axis=0), axis=2) * 100   # cm/frame
    arm_len = np.stack([np.linalg.norm(seq[:, c] - seq[:, p], axis=1) for p, c in ARM_BONES], axis=1)
    hip = (seq[:, 23] + seq[:, 24]) / 2
    lowest = seq[:, FOOT_JOINTS, 1].min(axis=1)                        # 프레임별 가장 낮은 발 높이
    shoulder = (seq[:, 11] + seq[:, 12]) / 2
    wrist = seq[:, [15, 16]] - shoulder[:, None]                        # 어깨 중심 기준 손목 위치 (실제 팔 동작)

    return {
        "Feet below floor (% of frames)": float((lowest < -0.01).mean() * 100),
        "Lowest foot height, mean |y| (cm)": float(np.abs(lowest).mean() * 100),
        "Body bobbing, hip height (mm/frame^2)": float(np.median(np.abs(np.diff(hip[:, 1], 2))) * 1000),
        "Jitter, all joints (mm/frame^2)": float(np.median(acc)),
        "Jitter, hands (mm/frame^2)": float(np.median(acc[:, HAND_JOINTS])),
        "Jitter, depth z (mm/frame^2)": float(np.median(acc_z)),
        "Jitter, legs (mm/frame^2)": float(np.median(acc[:, LOWER_BODY])),
        "Hand jumps > 25 cm/frame (count)": int((hand_vel > 25).sum()),
        "Largest hand jump (cm/frame)": float(hand_vel.max()),
        "Arm length variation (CV %)": float(np.mean(arm_len.std(0) / arm_len.mean(0)) * 100),
        "Frames with collapsed arm (<50%)": int((arm_len < 0.5 * np.median(arm_len, axis=0)).any(axis=1).sum()),
        "Wrist motion size, keep (cm)": float(np.linalg.norm(wrist - wrist.mean(0), axis=2).mean() * 100),
    }


def heel_clipped_frames(raw_seq):
    """교수님 보정에서 발 점이 바닥 아래로 내려가 0으로 잘린 프레임 수"""
    foot_y = np.minimum(raw_seq[:, 31, 1], raw_seq[:, 32, 1])
    shifted = raw_seq[:, FOOT_JOINTS, 1] - foot_y[:, None]
    return int((shifted < 0).any(axis=1).sum())


BODY_PARTS = [("arms", list(range(11, 15))), ("hands", HAND_JOINTS), ("hips", [23, 24]),
              ("knees", [25, 26]), ("feet", list(range(27, 33)))]


def _fmt(v):
    return f"{v:d}" if isinstance(v, (int, np.integer)) else f"{v:.2f}"


def write_metrics_table(tag, n_frames, metrics, clipped, bad, frozen, visibility):
    raw, tgt, ref = metrics["raw"], metrics["target"], metrics["refined"]
    parts = {name: visibility[:, idx].mean() * 100 for name, idx in BODY_PARTS}
    lines = [f"[{tag}]  frames: {n_frames}",
             "raw = original, provided = professor's height correction (required), bonus = refined (5 steps)",
             "visible (%): " + ", ".join(f"{k} {v:.0f}" for k, v in parts.items()),
             f"bonus: replaced spike points {int(bad.sum())} ({bad.mean() * 100:.1f}% of all points, "
             f"in {int(bad.any(1).sum())} frames)",
             f"bonus: froze hidden lower-body joints {frozen if frozen else 'none'}",
             f"{'metric':<40}{'raw':>10}{'provided':>10}{'bonus':>10}{'prov->bonus':>13}"]
    for k in raw:
        change = f"{(ref[k] - tgt[k]) / tgt[k] * 100:+.0f}%" if tgt[k] else "-"
        lines.append(f"{k:<40}{_fmt(raw[k]):>10}{_fmt(tgt[k]):>10}{_fmt(ref[k]):>10}{change:>13}")
    lines.append(f"{'Frames with clipped foot points':<40}{'-':>10}{clipped:>10d}{0:>10d}")
    table = "\n".join(lines)
    print(table)
    with open(os.path.join(REPORT_DIR, f"{tag}_metrics.txt"), "w", encoding="utf-8") as f:
        f.write(table + "\n")


POSE_CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
    (15, 19), (16, 20),                                   # 손목 → 검지
]


def _draw_skeleton(ax, pts, color, mark=None, mark_name=""):
    """정면에서 본 뼈대 (x: 좌우, y: 높이)"""
    for a, b in POSE_CONNECTIONS:
        ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]], color=color, lw=2.5)
    body = [0] + list(range(11, 33))                      # 코 + 몸 (눈·귀·입 점은 생략)
    ax.scatter(pts[body, 0], pts[body, 1], s=8, color="black", zorder=3)
    if mark is not None:   # 크게 튄 손목 표시
        ax.scatter(pts[mark, 0], pts[mark, 1], s=260, facecolors="none", edgecolors="red", linewidths=2, zorder=4)
        ax.annotate(mark_name, (pts[mark, 0], pts[mark, 1]), xytext=(12, 0), textcoords="offset points",
                    color="red", fontsize=9, va="center")


def _floor(ax):
    ax.axhline(0, color="black", lw=1, ls="--")


def _peak_hand_frame(raw_seq, bad):
    """보여 줄 프레임과 손목: 손에서 튄 점(bad)이 가장 많은 프레임, 없으면 손이 가장 빨리 움직인 프레임.
    반환: (프레임, (손목 번호, 이름), 튄 점이 있었는지)"""
    move = np.linalg.norm(np.diff(raw_seq, axis=0), axis=2)           # (T-1,33)
    move = np.vstack([move[:1], move])                                 # (T,33) 프레임 번호 맞춤
    spikes = bad[:, HAND_JOINTS].sum(axis=1)
    has_spike = bool(spikes.max() > 0)
    score = spikes * 1000 + move[:, HAND_JOINTS].max(axis=1) if has_spike else move[:, HAND_JOINTS].max(axis=1)
    peak = int(np.clip(np.argmax(score), 1, len(raw_seq) - 1))
    left = bad[peak, LEFT_HAND].sum() * 1000 + move[peak, LEFT_HAND].max()
    right = bad[peak, RIGHT_HAND].sum() * 1000 + move[peak, RIGHT_HAND].max()
    return peak, ((15, "left wrist") if left >= right else (16, "right wrist")), has_spike


def _hip_height(seq):
    return (seq[:, 23, 1] + seq[:, 24, 1]) / 2


def save_problem_figure(tag, raw, bad, visibility):
    """2. Problem Identification: 원본 데이터만으로 문제를 보여 준다."""
    t = np.arange(len(raw))
    peak, (wrist, wname), has_spike = _peak_hand_frame(raw, bad)
    lo, hi = max(peak - 45, 0), min(peak + 45, len(raw))
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    axes = axes.flat

    ax = axes[0]
    f = len(raw) // 2
    _draw_skeleton(ax, raw[f], COLORS["raw"])
    _floor(ax)
    ax.set_title(f"(1) Raw pose, frame {f}: origin is the hip,\nso the legs sink below the floor (dashed)", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_ylabel("height (m)")

    ax = axes[1]
    ax.plot(t[lo:hi], raw[lo:hi, wrist, 1] * 100, color=COLORS["raw"], label=f"{wname} (raw)")
    sel = bad[lo:hi, wrist]
    ax.scatter(t[lo:hi][sel], raw[lo:hi, wrist, 1][sel] * 100, color="red", marker="x", zorder=3,
               label="detected spike")
    title = (f"(2) Sudden jump (spike) of the {wname} around frame {peak}" if has_spike
             else f"(2) {wname.capitalize()} at its fastest move, frame {peak} (no spike found)")
    ax.set(title=title, xlabel="frame", ylabel="height from hip (cm)")
    ax.legend(fontsize=8)

    ax = axes[2]
    for (p, c), name, col in [((11, 13), "L upper arm", "tab:blue"), ((13, 15), "L forearm", "tab:purple"),
                              ((12, 14), "R upper arm", "tab:cyan"), ((14, 16), "R forearm", "tab:pink")]:
        ax.plot(t, np.linalg.norm(raw[:, c] - raw[:, p], axis=1) * 100, color=col, lw=1, label=name)
    ax.set(title="(3) Arm bone length changes every frame\n(a real arm keeps its length)", xlabel="frame",
           ylabel="length (cm)")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[3]
    names = [n for n, _ in BODY_PARTS]
    vals = [visibility[:, idx].mean() * 100 for _, idx in BODY_PARTS]
    bars = ax.bar(names, vals, color=["tab:green" if v >= 50 else "tab:red" for v in vals])
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontsize=9)
    ax.axhline(50, color="black", lw=1, ls="--")
    ax.set(title="(4) How visible each body part was (MediaPipe visibility)\nred = mostly out of frame, so the position is guessed",
           ylabel="mean visibility (%)", ylim=(0, 110))

    fig.suptitle(f"{tag}: problems in the raw motion data", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, f"{tag}_problems.png"), dpi=150)
    plt.close(fig)


def save_required_figure(tag, raw, target, metrics, clipped):
    """필수 비교: 원본 vs 교수님 높이 보정"""
    t = np.arange(len(raw))
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    ax = axes[0, 0]
    for key, seq in (("raw", raw), ("target", target)):
        ax.plot(t, seq[:, FOOT_JOINTS, 1].min(axis=1) * 100, color=COLORS[key], label=NAMES[key])
    _floor(ax)
    ax.set(title="Lowest foot point height (dashed = floor)", xlabel="frame", ylabel="height (cm)")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    w1 = min(len(raw), 10 * FPS)                          # 처음 10초
    for key, seq in (("raw", raw), ("target", target)):
        ax.plot(t[:w1], _hip_height(seq)[:w1] * 100, color=COLORS[key], label=NAMES[key])
    ax.set(title="Hip height, first 10 s (body moving up and down)", xlabel="frame", ylabel="height (cm)")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    f = len(raw) // 2
    _draw_skeleton(ax, raw[f] - [0.6, 0, 0], COLORS["raw"])
    _draw_skeleton(ax, target[f] + [0.6, 0, 0], COLORS["target"])
    _floor(ax)
    top = max(raw[f, :, 1].max(), target[f, :, 1].max())
    ax.set_ylim(min(raw[f, :, 1].min(), 0) - 0.1, top + 0.3)
    ax.text(-0.6, top + 0.12, "raw", ha="center", color="dimgray")
    ax.text(0.6, top + 0.12, "provided", ha="center", color=COLORS["target"])
    ax.set_title(f"Same frame ({f}) before / after", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_ylabel("height (m)")

    ax = axes[1, 1]
    ax.axis("off")
    keys = ["Feet below floor (% of frames)", "Lowest foot height, mean |y| (cm)",
            "Body bobbing, hip height (mm/frame^2)", "Jitter, all joints (mm/frame^2)",
            "Jitter, hands (mm/frame^2)", "Jitter, legs (mm/frame^2)", "Hand jumps > 25 cm/frame (count)",
            "Arm length variation (CV %)"]
    cells = [[k, _fmt(metrics["raw"][k]), _fmt(metrics["target"][k])] for k in keys]
    cells.insert(2, ["Frames with clipped foot points", "-", str(clipped)])
    table = ax.table(cellText=cells, colLabels=["metric", "raw", "provided"], loc="center",
                     colWidths=[0.62, 0.18, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)
    ax.set_title("Numbers (lower is better)", fontsize=10)

    fig.suptitle(f"{tag}: raw vs provided post-processing (height correction)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, f"{tag}_required.png"), dpi=150)
    plt.close(fig)


def save_bonus_figure(tag, raw, target, refined, bad, metrics):
    """보너스 비교: 교수님 높이 보정 vs 추가 후처리"""
    t = np.arange(len(raw))
    peak, (wrist, wname), _ = _peak_hand_frame(raw, bad)
    lo, hi = max(peak - 45, 0), min(peak + 45, len(raw))
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    ax = axes[0, 0]                                       # 엉덩이 기준 손목 높이 (보정 방식과 상관없이 비교 가능)
    before = target[:, wrist, 1] - _hip_height(target)
    after = refined[:, wrist, 1] - _hip_height(refined)
    ax.plot(t[lo:hi], before[lo:hi] * 100, color=COLORS["target"], label="provided")
    ax.plot(t[lo:hi], after[lo:hi] * 100, color=COLORS["refined"], lw=2, label="bonus")
    sel = bad[lo:hi, wrist]
    ax.scatter(t[lo:hi][sel], before[lo:hi][sel] * 100, color="red", marker="x", zorder=3, label="removed spike")
    ax.set(title=f"{wname.capitalize()} height around frame {peak}", xlabel="frame", ylabel="height from hip (cm)")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for (p, c), name, col in [((12, 14), "R upper arm", "tab:blue"), ((13, 15), "L forearm", "tab:purple")]:
        ax.plot(t, np.linalg.norm(target[:, c] - target[:, p], axis=1) * 100, color=col, alpha=0.35, lw=1,
                label=f"{name} provided")
        ax.plot(t, np.linalg.norm(refined[:, c] - refined[:, p], axis=1) * 100, color=col, lw=2,
                label=f"{name} bonus")
    ax.set(title="Arm bone length", xlabel="frame", ylabel="length (cm)")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[1, 0]
    w1 = min(len(raw), 10 * FPS)
    for key, seq in (("target", target), ("refined", refined)):
        ax.plot(t[:w1], _hip_height(seq)[:w1] * 100, color=COLORS[key], lw=1.8 if key == "refined" else 1,
                label=NAMES[key])
    ax.set(title="Hip height, first 10 s (body bobbing)", xlabel="frame", ylabel="height (cm)")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    keys = ["Jitter, all joints (mm/frame^2)", "Jitter, hands (mm/frame^2)", "Jitter, depth z (mm/frame^2)",
            "Jitter, legs (mm/frame^2)", "Hand jumps > 25 cm/frame (count)", "Arm length variation (CV %)",
            "Body bobbing, hip height (mm/frame^2)", "Wrist motion size, keep (cm)"]
    labels = ["jitter\nall", "jitter\nhands", "jitter\ndepth z", "jitter\nlegs", "hand\njumps", "arm\nlength CV",
              "body\nbobbing", "wrist motion\n(keep ~100%)"]
    ratio = []
    for k in keys:
        b, a = metrics["target"][k], metrics["refined"][k]
        ratio.append(a / b * 100 if b else (100.0 if a == 0 else 0.0))
    ax.bar(labels, [100] * len(keys), color=COLORS["target"], alpha=0.35, label="provided (=100%)")
    bars = ax.bar(labels, ratio, color=COLORS["refined"], label="bonus")
    for bar, r in zip(bars, ratio):
        ax.text(bar.get_x() + bar.get_width() / 2, min(r, 112) + 2, f"{r:.0f}%", ha="center", fontsize=8)
    ax.set(title="Bonus / provided (lower is better, except wrist motion)", ylabel="% of provided", ylim=(0, 120))
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(f"{tag}: provided post-processing vs bonus (refined)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, f"{tag}_bonus.png"), dpi=150)
    plt.close(fig)

    # 손이 가장 크게 튄 프레임의 뼈대 (정면)
    fig, axes = plt.subplots(1, 2, figsize=(8, 5))
    for ax, seq, key in ((axes[0], target, "target"), (axes[1], refined, "refined")):
        _draw_skeleton(ax, seq[peak], COLORS[key], wrist, wname)
        _floor(ax)
        ax.set_title(f"{NAMES[key]} (frame {peak})", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
    ymax = max(target[peak, :, 1].max(), refined[peak, :, 1].max()) + 0.1
    xs = np.concatenate([target[peak, :, 0], refined[peak, :, 0]])
    for ax in axes:
        ax.set_ylim(-0.05, ymax)
        ax.set_xlim(xs.min() - 0.35, xs.max() + 0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, f"{tag}_snapshot.png"), dpi=150)
    plt.close(fig)


def save_summary(rows):
    """모든 영상의 수치를 한 표(summary.csv)와 그래프(summary.png)로"""
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(REPORT_DIR, "summary.csv"), index=False, encoding="utf-8-sig")

    keys = ["Feet below floor (% of frames)", "Body bobbing, hip height (mm/frame^2)",
            "Jitter, all joints (mm/frame^2)", "Jitter, hands (mm/frame^2)",
            "Hand jumps > 25 cm/frame (count)", "Arm length variation (CV %)"]
    labels = list(dict.fromkeys(df["label"]))
    counts = [df[(df["label"] == lb) & (df["method"] == "raw")].shape[0] for lb in labels]
    x, w = np.arange(len(labels)), 0.26
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.5))
    for ax, key in zip(axes.flat, keys):
        for i, m in enumerate(("raw", "target", "refined")):
            vals = [df[(df["label"] == lb) & (df["method"] == NAMES[m])][key].mean() for lb in labels]
            ax.bar(x + (i - 1) * w, vals, w, color=COLORS[m], label=NAMES[m])
        ax.set_xticks(x, [f"{lb}\n(n={n})" for lb, n in zip(labels, counts)])
        ax.set_title(key, fontsize=10)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"All videos ({sum(counts)} files): raw vs provided vs bonus (average per label)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "summary.png"), dpi=150)
    plt.close(fig)


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")


def find_keypoint_files():
    """[수정] raw_keypoints/<라벨>/ 안의 .npz를 모두 찾는다.
    raw_keypoints 바로 아래 파일(예: Week 11 BAD 영상)은 기말 프로젝트 데이터가 아니므로
    INCLUDE_ROOT_FILES = False이면 건너뛴다.
    반환: [(경로, 라벨, 파일 이름), ...]  (라벨 폴더 밖 파일의 라벨은 "")"""
    jobs = []
    for path in sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "**", "*.npz"), recursive=True)):
        parts = os.path.relpath(path, RAW_KEYPOINTS_DIR).split(os.sep)
        label = parts[0] if len(parts) > 1 else ""
        if not label and not INCLUDE_ROOT_FILES:
            print(f"[건너뜀] {parts[-1]}: 라벨 폴더 밖의 파일")
            continue
        jobs.append((path, label, os.path.splitext(parts[-1])[0]))
    return jobs


def main():
    jobs = find_keypoint_files()
    print(f"Found {len(jobs)} raw keypoint files")
    if not jobs:
        print(f"→ {RAW_KEYPOINTS_DIR}/<라벨>/ 안에 .npz가 없음. p1_create_raw_keypoints.py를 먼저 실행하세요.")
        return

    summary_rows = []
    shown = None   # [추가] Viser로 보여 줄 파일

    for path, label, base in jobs:
        out_dir = os.path.join(OUT_DIR, label) if label else OUT_DIR
        os.makedirs(out_dir, exist_ok=True)
        tag = base if (not label or base.startswith(label)) else f"{label}_{base}"   # 보고서 파일 이름
        print(f"\n===== {tag} =====")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(out_dir, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)   ← 필수: 교수님 방법 그대로
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(out_dir, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")
        export_unity_csv(target_seq, os.path.join(out_dir, f"{base}_target.csv"))

        # ---------------------------------------
        # 3) [보너스] Additional post-processing
        # ---------------------------------------
        visibility = load_visibility(path)                 # (T,33)
        refined_seq, bad, frozen = refine_motion(raw_seq, visibility)
        refined_out_path = os.path.join(out_dir, f"{base}_refined.npy")
        np.save(refined_out_path, refined_seq)
        print(f"Saved refined → {refined_out_path}")
        export_unity_csv(refined_seq, os.path.join(out_dir, f"{base}_refined.csv"))   # Unity용

        # ---------------------------------------
        # 4) [추가] Compare raw / provided / bonus
        # ---------------------------------------
        metrics = {key: motion_metrics(seq) for key, seq in
                   (("raw", raw_seq), ("target", target_seq), ("refined", refined_seq))}
        clipped = heel_clipped_frames(raw_seq)
        write_metrics_table(tag, len(raw_seq), metrics, clipped, bad, frozen, visibility)
        save_problem_figure(tag, raw_seq, bad, visibility)
        save_required_figure(tag, raw_seq, target_seq, metrics, clipped)
        save_bonus_figure(tag, raw_seq, target_seq, refined_seq, bad, metrics)
        for key, values in metrics.items():
            summary_rows.append({"label": label or "-", "file": base, "frames": len(raw_seq),
                                 "method": NAMES[key], **values})

        if shown is None and (not VIS_FILE or VIS_FILE in tag):
            shown = (tag, raw_seq, target_seq, refined_seq)

    save_summary(summary_rows)
    print("\nDone processing all keypoint files.")
    print(f"보고서용 그래프·수치 → {REPORT_DIR}")

    # [수정] 교수님 예시(테니스) 파일 대신, 방금 처리한 내 파일을 보여 준다
    if VISUALIZE and shown is None:
        print(f"[Viser] 이름에 '{VIS_FILE}'이 들어간 파일이 없음 → VIS_FILE을 확인하세요")
    elif VISUALIZE:
        tag, raw_seq, target_seq, refined_seq = shown
        vis = PoseViser(fps=FPS)
        if VISUALIZE == "raw_vs_target":
            print(f"[Viser] {tag}: 왼쪽 = 원본, 오른쪽 = 교수님 높이 보정")
            vis.play_two_sequences(raw_seq, target_seq, offset=1.2)
        elif VISUALIZE == "target_vs_refined":
            print(f"[Viser] {tag}: 왼쪽 = 교수님 높이 보정, 오른쪽 = 보너스 후처리")
            vis.play_two_sequences(target_seq, refined_seq, offset=1.2)
        else:
            vis.play_sequence(refined_seq)


if __name__ == "__main__":
    main()

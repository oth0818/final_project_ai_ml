# 에어 악기 인식 (Air Instrument Recognition)

악기 없이 허공에서 연주하는 동작을 MediaPipe 3D 키포인트로 뽑아서, 어떤 악기를 연주하는지 분류한다.

- 클래스 5개: `conduct`(지휘), `drums`, `guitar`, `piano`, `violin`
- 라벨 기준(찍을 때 한 동작): 지휘 = 4분의 4박자로 지휘 / 드럼 = 채를 잡고 위아래로 흔들다 가끔 세게 두드림 / 기타 = 피크로 줄을 건드림 / 피아노 = 건반을 두드림 / 바이올린 = 활로 현을 마찰시킴. 영상 하나에는 악기 하나만 연주했다.
- 입력: 30프레임(약 1초) 동안의 3D 키포인트
- 베이스라인: 수업 코드의 MLP (33점 × xyz 그대로, 2970 → 128 → 64 → 5)
- 최종 모델: 상체 15점 + 어깨 기준 정렬 + 속도 + 손 모양 → 1D CNN

## 데이터

직접 찍은 영상에서 뽑은 키포인트만 올렸다. 영상은 얼굴이 나와서 올리지 않았다.

| 구분 | 영상 | 촬영 조건 | 위치 |
|---|---|---|---|
| 학습·검증 | 30개 (악기당 6개) | 11/25, 앉아서, 카메라 위치·옷이 다른 6가지 세팅 | `data/raw_keypoints/<악기>/<악기>_01~06.npz` |
| 테스트 | 15개 (악기당 3개) | 12/2, 다른 장소에서 서서. 정면 1(`_01`) + 옆 2(`_02`, `_03`) | `data/test_keypoints/<악기>/<악기>_test_01~03.npz` |

- 영상은 30fps이고, 앞뒤 3초(준비 동작)는 버렸다.
- `data/raw_hands`, `data/test_hands`: p1_3이 MediaPipe Hands로 구한 손 펴진 정도 (키포인트와 같은 프레임)
- 학습·검증은 영상 단위로 나눴다 (프레임 단위로 나누면 같은 영상이 양쪽에 들어가서 정확도가 부풀려짐). p2가 악기마다 1개를 검증으로 고른다(seed 42): conduct_04, drums_03, guitar_06, piano_05, violin_06
- 테스트 영상은 학습, 검증, 설정 고르기에 쓰지 않았다. 찍은 날·장소·자세(앉음 → 섬)·각도가 모두 다르다. 사람은 본인 1명으로 같다.
- 30프레임 구간(15프레임씩 이동) 수: 학습 271, 검증 61, 테스트 169

## 설치

Python 3.10

```
conda create -n ai_ml_final python=3.10
conda activate ai_ml_final
pip install -r requirements.txt
```

## 실행

영상이 없으면 p1, p1_3(영상 → 키포인트, 손 모양)은 건너뛴다. 결과 파일은 이미 들어 있다.

```
# 데이터셋
python scripts/p2_create_dataset.py     # 30프레임 구간, 학습/검증 나누기 → data/dataset/

# 베이스라인
python scripts/p3_train_mlp.py          # MLP 학습 → checkpoints/best_mlp.pth, results/train_curve.png
python scripts/p5_test.py               # 테스트 영상 평가 → results/test_results.csv 등

# 개선 모델
python scripts/p6_train_improved.py     # 1D CNN 학습 → checkpoints/best_improved.pth
python scripts/p7_test_improved.py      # 테스트 영상 평가 → results/improved_*
python scripts/p8_ablation.py           # 실험 E1~E5: 바꾼 점을 하나씩 더하며 비교 (시드 10개) → results/ablation*

# 데모
python scripts/p4_predict.py            # 키포인트 파일 하나 예측 + Viser 3D 재생 (베이스라인 모델)
python scripts/p10_unity_csv.py         # Unity 재생용 CSV (개선 모델 예측을 파일 이름에 붙임) → data/output/unity/
python scripts/p9_demo_video.py         # 데모 영상 (원본 영상 필요, 얼굴 모자이크) → results/demo_video.mp4
```

- 학습된 모델 두 개가 들어 있어서 p5, p7, p10은 바로 돌려도 된다. p9는 원본 테스트 영상(`data/test_videos`, 얼굴 때문에 레포에 없음)이 있어야 돌아간다.
- p8은 6가지 설정 × 시드 10개 = 60번 학습해서 몇 분 걸린다. 시드 하나로 비교하면 결과가 크게 흔들려서 10번 평균과 표준편차로 비교했다.
- p4는 `INPUT_PATH`의 파일을 예측하고 Viser를 연다. 터미널에 나오는 주소(http://localhost:8080)를 브라우저에서 연다.
- Unity: `Assets/Scenes/BlazePose` 씬 → Play → `World`의 Blaze Data Extraction에서 `CSV Loader: Load CSV File Directory`로 `data/output/unity` 폴더 선택 → 번호(파일 이름 순서, 0 = conduct_test_01) 입력 → `reset & play animation`
- `p1_2_post_processing.py`는 과제 3의 키포인트 후처리 코드다. 분류에는 쓰지 않는다.

## 실험 (진단 → 바꾼 것 → 결과 → 다음)

학습 방법(Adam 0.001, 배치 16, 30 epoch)은 그대로 두고 한 번에 하나씩 더했다. 진단의 혼동 비율은 `results/ablation_confusion.csv`(테스트 구간, 시드 10개 합)에서 가져왔다.

| 실험 | 진단 (앞 결과에서 찾은 문제) | 바꾼 것 | 결과 | 해석 · 다음 |
|---|---|---|---|---|
| E1 | 베이스라인이 학습 99%, 검증 52%로 외움. 앉아서 찍어 다리 visibility 0.01 → 다리 좌표는 추측값 | 상체 15점만 사용 | 정면 68 → 94%, 옆 42 → 42% | 다리 값이 방해였다. 옆모습은 그대로 → 각도 문제 |
| E2 | 옆모습 42% 그대로. 어깨선 각도가 학습 0~81°, 테스트 옆 81~98° | 어깨 기준 정렬 (어깨 가운데 원점, 어깨선 x축, 어깨 너비로 나눔) | 옆 42 → 58%, 정면 94 → 68%, 드럼 → 피아노 43 → 57% | 정렬 후 정지 자세가 비슷해짐 → 움직임을 봐야 함 |
| E3 | 드럼 → 피아노 57%. MLP는 30프레임을 한 줄로 펴서 시간 순서를 안 봄 | MLP → 1D CNN (kernel 5, 파라미터 18만 → 3.5만) | 테스트 영상 61.3 → 68.7% (검증은 그대로) | 덜 외운다. 드럼·바이올린 → 피아노가 남음 (52%, 42%) |
| E4 | 손목 속도가 피아노 0.03, 드럼 0.09, 바이올린 0.10 (어깨 너비/프레임) | 속도(앞 프레임과의 차이) 추가 | 테스트 영상 68.7 → 82.0%, 드럼 → 피아노 52 → 26% | 가장 큰 효과. 남은 1위는 바이올린 → 드럼 41% |
| E5 | 바이올린 → 드럼 41%. 드럼은 채를 쥐고 바이올린은 왼손을 편다 | 손 펴진 정도(MediaPipe Hands) 추가 | 검증 +1.3%p, 테스트 그대로, 바이올린 → 드럼 41 → 54% | 검증이 올라 최종에 남겼지만 테스트에서는 손을 못 찾는 프레임이 많아 역효과 |

- 평가 이후 변경 사항 (12/19): 1D CNN 대신 GRU(64칸)를 쓰면 나아지는지 입력·학습 설정·시드 10개를 그대로 두고 비교했다 (`python scripts/p11_gru.py` → `results/gru_compare.csv`). 테스트 영상 74.0 ± 8.6% (1D CNN 82.0 ± 5.5%), 테스트 구간 66.8 ± 10.8% (74.6 ± 3.6%)로 더 낮았고, 틀린 옆모습 3개도 그대로 틀려서 최종 모델은 1D CNN으로 유지했다.

## 결과

`results/ablation.csv` (시드 42~51, 10번 평균 ± 표준편차)

| 단계 | 검증 (구간) | 테스트 영상 단위 | 테스트 구간 | 정면 | 옆 |
|---|---|---|---|---|---|
| 베이스라인 MLP (33점) | 53.6 ± 1.9% | 50.7 ± 11.0% | 47.2 ± 7.3% | 68% | 42% |
| E1 + 상체만 | 57.2 ± 1.2% | 59.3 ± 5.8% | 55.9 ± 2.4% | 94% | 42% |
| E2 + 어깨 기준 정렬 | 67.0 ± 2.2% | 61.3 ± 9.3% | 58.4 ± 4.2% | 68% | 58% |
| E3 + 1D CNN | 67.0 ± 2.6% | 68.7 ± 10.0% | 64.2 ± 7.2% | 80% | 63% |
| E4 + 속도 | 75.7 ± 2.8% | 82.0 ± 4.5% | 75.1 ± 2.6% | 98% | 74% |
| E5 + 손 모양 (최종) | 77.0 ± 2.3% | 82.0 ± 5.5% | 74.6 ± 3.6% | 100% | 73% |

정면(5개)·옆(10개)은 테스트 영상 단위 정확도의 10번 평균이다.

저장된 모델 (seed 42)

| 모델 | 검증 | 테스트 영상 단위 | 테스트 구간 | macro F1 |
|---|---|---|---|---|
| 베이스라인 MLP (`best_mlp.pth`) | 52.5% | 7/15 = 46.7% | 40.8% | 0.377 |
| 최종 1D CNN (`best_improved.pth`) | 73.8% | 12/15 = 80.0% | 75.1% | 0.753 |

- 정면 5/5, 옆모습 7/10. 틀린 3개는 모두 옆모습이다: drums_test_03 → 기타, violin_test_02 → 드럼, violin_test_03 → 드럼
- 구간 단위 recall: 기타 1.00, 피아노 0.97, 지휘 0.74, 드럼 0.61, 바이올린 0.47
- 손 모양은 검증은 +1.3%p였지만 테스트는 그대로였다. 테스트 영상에서는 손이 안 잡힌 프레임이 27%로 학습 영상(3%)보다 훨씬 많았다 (violin_test_03 92%, guitar_test_03 80%, drums_test_03 79%). 옆에서 찍으면 한쪽 손이 몸에 가려서다.
- 베이스라인은 학습 정확도가 98.9%까지 오르는데 검증은 50%대에 머문다 → 과적합
- `results/` 그림: `train_curve.png`, `improved_train_curve.png` (학습 곡선), `confusion_matrix.png`, `improved_confusion_matrix.png` (혼동 행렬, 영상·구간 단위), `ablation.png` (단계별 비교), `ablation_confusion.png` (단계별 혼동 행렬)
- 예측 단위: 구간(30프레임) 단위는 모델이 보는 단위라 영상 안에서 언제 틀리는지 보이고, 영상 단위는 영상 하나에 악기 하나라서 15프레임 간격 구간 확률을 평균해 냈다 (구간 75.1% → 영상 80.0%).

## 데모 영상

데모 영상(MP4)은 E-class에 따로 제출했고 레포에는 올리지 않았다. 학습에 안 쓴 테스트 영상 15개 옆에 매 프레임 예측(지난 30프레임), 클래스별 확률, 영상 최종 판정을 띄우고 틀린 프레임은 빨간 테두리로 표시했다. 얼굴은 MediaPipe Pose의 얼굴 점으로 위치를 잡아 모자이크했다. 마지막에는 Unity BlazePose 씬에서 같은 키포인트를 캐릭터로 재생한 장면을 붙였다. 영상 부분은 `p9_demo_video.py`로 만들고, Unity 부분은 `p10_unity_csv.py`로 만든 CSV를 Unity에서 재생하며 화면을 녹화했다.

## 폴더 구조

```
├── README.md
├── requirements.txt
├── scripts/
│   ├── p1_create_raw_keypoints.py   영상 → 3D 키포인트
│   ├── p1_2_post_processing.py      (과제 3) 키포인트 후처리
│   ├── p1_3_hand_shape.py           영상 → 손 펴진 정도 (MediaPipe Hands)
│   ├── p2_create_dataset.py         30프레임 구간, 학습/검증 나누기
│   ├── p3_train_mlp.py              베이스라인 MLP 학습
│   ├── p4_predict.py                파일 하나 예측 + Viser 재생
│   ├── p5_test.py                   테스트 영상 전체 평가 (베이스라인)
│   ├── p6_train_improved.py         개선 모델(1D CNN) 학습
│   ├── p7_test_improved.py          테스트 영상 전체 평가 (개선 모델)
│   ├── p8_ablation.py               실험 E1~E5 (단계별 비교, 혼동 행렬)
│   ├── p9_demo_video.py             데모 영상 만들기
│   └── p10_unity_csv.py             Unity 재생용 CSV
├── utils/viser_test.py
├── data/
│   ├── dataset/labels.json
│   ├── raw_keypoints/<악기>/        학습·검증 키포인트
│   ├── raw_hands/<악기>/            학습·검증 손 모양
│   ├── test_keypoints/<악기>/       테스트 키포인트
│   └── test_hands/<악기>/           테스트 손 모양
├── checkpoints/
│   ├── best_mlp.pth                 베이스라인
│   └── best_improved.pth            최종 모델
└── results/
```

# 에어 악기 인식 (Air Instrument Recognition)

악기 없이 허공에서 연주하는 동작을 MediaPipe 3D 키포인트로 뽑아서, 어떤 악기를 연주하는지 분류한다.

- 클래스 5개: `conduct`(지휘), `drums`, `guitar`, `piano`, `violin`
- 입력: 30프레임(약 1초) 동안의 3D 키포인트 33개 × (x, y, z)
- 베이스라인: 수업 코드의 MLP (2970 → 128 → 64 → 5)

## 데이터

직접 찍은 영상에서 뽑은 키포인트만 올렸다. 영상은 얼굴이 나와서 올리지 않았다.

| 구분 | 영상 | 촬영 조건 | 위치 |
|---|---|---|---|
| 학습·검증 | 30개 (악기당 6개) | 앉아서, 카메라 위치·옷이 다른 6가지 세팅 | `data/raw_keypoints/<악기>/<악기>_01~06.npz` |
| 테스트 | 15개 (악기당 3개) | 다른 날, 다른 장소에서 서서. 정면 1 + 옆 2 | `data/test_keypoints/<악기>/<악기>_test_01~03.npz` |

- 영상은 30fps이고, 앞뒤 3초(준비 동작)는 버렸다.
- 학습·검증은 영상 단위로 나눴다. p2가 악기마다 1개를 검증으로 고른다(seed 42): conduct_04, drums_03, guitar_06, piano_05, violin_06
- 테스트 영상은 학습, 검증, 설정 고르기에 쓰지 않았다.
- 30프레임 구간(15프레임씩 이동) 수: 학습 271, 검증 61, 테스트 169

## 설치

Python 3.10

```
conda create -n ai_ml_final python=3.10
conda activate ai_ml_final
pip install -r requirements.txt
```

## 실행

영상이 없으므로 p1(영상 → 키포인트)은 건너뛴다.

```
python scripts/p2_create_dataset.py   # 30프레임 구간 만들기, 학습/검증 나누기 → data/dataset/
python scripts/p3_train_mlp.py        # 학습 → checkpoints/best_mlp.pth, results/train_curve.png
python scripts/p5_test.py             # 테스트 영상 평가 → results/
python scripts/p4_predict.py          # 데모: 키포인트 파일 하나 예측 + Viser 3D 재생
```

- 학습된 모델(`checkpoints/best_mlp.pth`)이 들어 있어서 p5, p4는 바로 돌려도 된다.
- p4는 `INPUT_PATH`의 파일을 예측하고 Viser를 연다. 터미널에 나오는 주소(http://localhost:8080)를 브라우저에서 연다.
- `p1_2_post_processing.py`는 키포인트 후처리와 Unity 재생용 CSV를 만든다. 분류에는 쓰지 않는다.

## 결과 (베이스라인 MLP)

| 평가 | 정확도 |
|---|---|
| 검증, 30프레임 구간 | 52.5% |
| 테스트, 영상 단위 (구간 예측 평균) | 7/15 = 46.7% |
| 테스트, 30프레임 구간 | 40.8% (macro F1 0.377) |

- 학습 정확도는 98.9%까지 오르는데 검증 loss는 처음부터 계속 올라간다 → 과적합
- 지휘는 드럼으로, 드럼·피아노·바이올린은 기타로 많이 틀렸다. 기타는 3개를 모두 맞혔지만 다른 악기도 기타로 답하는 경우가 많았다.
- `results/train_curve.png`: 학습 곡선
- `results/confusion_matrix.png`: 혼동 행렬 (영상 단위, 구간 단위)
- `results/classification_report.txt`: 악기별 precision, recall, F1
- `results/test_results.csv`: 테스트 영상별 예측

## 폴더 구조

```
├── README.md
├── requirements.txt
├── scripts/
│   ├── p1_create_raw_keypoints.py   영상 → 키포인트
│   ├── p1_2_post_processing.py      키포인트 후처리, Unity CSV
│   ├── p2_create_dataset.py         30프레임 구간, 학습/검증 나누기
│   ├── p3_train_mlp.py              MLP 학습
│   ├── p4_predict.py                파일 하나 예측 + Viser 재생
│   └── p5_test.py                   테스트 영상 전체 평가
├── utils/viser_test.py
├── data/
│   ├── dataset/labels.json
│   ├── raw_keypoints/<악기>/
│   └── test_keypoints/<악기>/
├── checkpoints/best_mlp.pth
└── results/
```

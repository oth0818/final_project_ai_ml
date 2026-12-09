# 에어 악기 인식 (Air Instrument Recognition) · 인공지능과 머신러닝 기말 프로젝트

빈손으로 악기 연주 시늉을 하는 동작을 MediaPipe 3D 키포인트로 바꿔서 지휘·드럼·기타·피아노·바이올린 중 무엇인지 분류한다.

**모든 코드와 데이터는 [`final_project_github/`](final_project_github/) 폴더에 있다.** 설치, 학습, 데모 실행 방법, 결과 요약은 [`final_project_github/README.md`](final_project_github/README.md)를 본다.

```
cd final_project_github
pip install -r requirements.txt        # Python 3.10
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
python scripts/p5_test.py
python scripts/p6_train_improved.py
python scripts/p7_test_improved.py
python scripts/p8_ablation.py
```

결과: 학습에 안 쓴 테스트 영상 15개에서 베이스라인 MLP 7/15, 최종 1D CNN 12/15 (시드 10개 평균 82.0%).

# Gradient Accumulation — 딥러닝 기말 개인 프로젝트

## 연구 질문
한 번에 숫자 이미지 8장만 처리할 수 있을 때, 32장의 평균 손실로 계산한 SGD 갱신을 재현할 수 있는가?

## 공통 설정
- `load_digits()` 1,797장 (8×8). 픽셀 /16, 64차원 벡터로 변환.
- `train_test_split(train_size=1280, stratify=y, random_state=42)` → train 1,280 / test 517.
- `Linear(64,32) → ReLU → Linear(32,10)`, 추가 층 없음. CrossEntropyLoss에는 로짓을 직접 입력.
- `CrossEntropyLoss(reduction="mean")`, `SGD(lr=0.1, momentum=0)`, CPU, 5 epochs.
- 최초 `state_dict`를 한 번 저장해 모든 실험에서 재로드한다. 분할 후 학습 샘플을 순서대로 슬라이싱하며 셔플하지 않는다. 첫 32개 샘플 ID의 일치 여부를 검증한다.
- PyTorch seed=42, CPU threads=1은 재현성을 위한 추가 설정이다.

| 방법 | 실제 학습 배치 | 누적 횟수 | 5 epoch step 수(이론) |
|---|---:|---:|---:|
| A | 32 | 1 | 200 |
| B | 8 | 1 | 800 |
| C | 8 | 4 | 200 |

## 실행 방법
Python과 PyTorch, NumPy, scikit-learn이 필요하다. CPU에서 실행하며 GPU와 외부 데이터 다운로드가 필요 없다. 기존 수업 환경에 이미 설치되어 있다면 재설치하거나 버전을 낮추지 않는다. 패키지가 없을 때만 다음 설치 명령을 사용한다.

```powershell
python -m pip install -r requirements.txt
```

이 폴더를 터미널에서 열고 다음 순서대로 실행한다.

```powershell
python experiment.py
python demo.py
python diagnose.py
```

- `experiment.py`: A·B·C의 필수 측정값, 첫 32장 샘플 ID, 환경 정보, 추가 검증을 출력·저장한다. A의 첫 갱신 직후 가중치와 공통 초기 가중치도 저장한다.
- `demo.py`: 최종 파일의 `MICRO_BATCH_SIZE = 4`. 저장한 초기 가중치를 읽고 첫 32장만 실행해 A의 실제 첫 갱신 결과와 비교한다. 학습 순서·환경·체크포인트 해시 일치 여부를 확인한다.
- `diagnose.py`: 선택적 보조 실험. 4장 조건에서 정상, 나누기 생략, 잘못된 /4, 매 묶음 초기화의 차이를 각각 측정한다. 정상 학습 코드의 기본 설정은 변경하지 않는다.
- `results/experiment_results.json`, `results/demo_4_results.json`, `results/diagnostic_results.json`: 위 프로그램에서 실제로 측정한 수치와 환경이 담긴다. 결과는 로컬에서 생성되며 GitHub에 소스 코드만 올려도 다시 생성할 수 있다. `experiment.py`를 다시 실행하면 이전 demo/diagnostic 결과가 무효화되므로 두 스크립트도 다시 실행한다.

보고서 및 보고서 생성 도구, 개인 식별 정보가 포함된 제출 자료는 이 공개 저장소에 포함하지 않는다.

## 핵심 원리와 예상
A와 C는 동일한 가중치에서 동일한 32장의 평균 손실 기울기를 계산한다. 크기가 같은 8장 묶음 네 개의 평균 손실을 각각 4로 나누어 backward하면 `.grad`에 전체 평균 기울기가 쌓인다. 네 묶음 뒤에만 `optimizer.step()`을 호출하고 `optimizer.zero_grad()`로 다음 누적 구간을 준비한다. BatchNorm이나 Dropout 같은 추가 층은 사용하지 않는다. 따라서 첫 32장 직후 차이는 0 또는 매우 작은 부동소수점 오차 수준으로 예상된다. B는 작은 배치마다 갱신하므로 다른 가중치에서 이후 기울기를 계산한다. 최종 정확도가 높다는 것과 기준 A의 갱신을 재현했다는 것은 다른 판단이다.

## 영상에서 4장 조건 변경
1. `demo.py`의 `MICRO_BATCH_SIZE = 8`로 임시 변경한다.
2. 화면에서 먼저 32/4=8묶음, loss/8, backward 8회, step 1회, A와 수치상 거의 동일할 것이라고 예측한다.
3. `MICRO_BATCH_SIZE = 4`로 직접 바꾸어 저장하고 `python demo.py`를 실행한다. 화면에 실제로 출력된 값을 읽고 예측과 비교한다.
4. `python diagnose.py`로 손실 배율/초기화 오류가 가중치 차이에 미치는 영향을 추가 확인할 수 있다. 정상 실험은 바꾸지 않는다.
5. 최종 제출 코드의 `MICRO_BATCH_SIZE`는 4로 유지한다.

## 해석의 한계
8장 제한은 수업용 가정이다. 실제 메모리 사용량 및 실행 시간을 측정하지 않았다. CPU 환경이나 라이브러리 버전에 따라 마지막 자릿수와 정확도가 달라질 수 있으므로 수치는 실행 결과에서 확인한다. 코드의 수치 근접성 점검(절대 허용 오차 1e-7)은 자체 검증용이지 공식 채점 기준이 아니다.

## 참고 및 AI 활용
교수님 기말 개인 프로젝트 안내서 1~4쪽, 14주차 강의자료 3~5쪽(기울기 누적의 원리와 학습 흐름). ChatGPT를 코드 구성, 실험 검증 방법 및 보고서 문장 구성에 활용했다.

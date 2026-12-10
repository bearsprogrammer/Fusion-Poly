# Neural ODE 학습

기존 `ctmot/models/dynamics.py::NeuralCTRVDynamics`와
`ctmot/solvers/rkf45.py::RKF45`를 직접 연결한다. 추론 전용인
`CTMotionPrediction.predict()`는 사용하지 않는다. Tracker, covariance,
association 및 추론 checkpoint 연결은 변경하지 않는다.

## 실행

저장소 루트에서:

```bash
conda activate ctmot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m ctmot.training.train --toy --device cuda --epochs 80 \
  --output-dir Fusion_Poly_EXP/training/neural_ode_toy
```

`python ctmot/training/train.py`로도 실행할 수 있다. 기존 실험 보호를 위해
출력 디렉터리는 없거나 비어 있어야 한다. CPU 테스트는 `--device cpu`로
명시한다. CUDA를 요청했는데 사용할 수 없으면 오류로 종료한다.

합성 train/validation은 서로 다른 난수 seed를 사용한다. 정답은
`a=0.8 m/s², alpha=0.15 rad/s²`인 운동이며, 위치는 RKF45와 독립적인
Gauss–Legendre 수치 구적으로 계산한다. 초기 speed/yaw/yaw rate와 시간 간격은
다양하게 생성한다. 이는 학습 동작 검증이며 nuScenes 성능 실험이 아니다.

## 모델 및 loss

- State: `[x,y,z,w,l,h,speed,yaw,yaw_rate]`, global 좌표, m/s/rad 단위.
- MLP 입력: `[speed,yaw_rate]`. 출력: 종방향 가속도와 각가속도.
- 기존 zero-residual 초기화 유지: 출력층 weight/bias만 0, hidden 층은 랜덤.
  첫 backward에서 hidden gradient가 0일 수 있지만 출력층이 학습된 뒤에는 전달된다.
- 실제 정수 μs timestamp 차이를 먼저 구하고 초로 변환한다.
- 각 쌍은 자체 Δt를 사용한다. Batch 적분은 `s∈[0,1]`,
  `dx/ds=Δt_i f(Δt_i s,x)`로 재매개화하며 실제 시간의 최대 step 0.05초를 유지한다.
  적분 전 global 위치만 평행이동하고 적분 후 복원한다. 좌표축은 회전하지 않는다.
- Loss는 XY, speed, wrapped yaw, yaw rate 오차의 정규화 MSE다.
  기본 scale은 각각 `[1m,1m,1m/s,0.1rad,0.1rad/s]`이며
  `--loss-scales`로 명시적으로 바꿀 수 있다. 고정된 z/size에는 학습 loss를 주지 않는다.
- Adam, gradient norm clipping 10, float64. RKF45의 accepted state를 통해
  역전파하며 step 선택은 미분하지 않는다. 배치에서 가장 큰 정규화 오차가
  공통 step schedule을 결정한다. Adjoint 방식은 아니다.
- 난수 seed와 PyTorch deterministic 모드를 사용한다. CUDA 초기화 전에
  `CUBLAS_WORKSPACE_CONFIG`가 없으면 `:4096:8`을 설정하고 config에 기록한다.
  서로 다른 하드웨어/라이브러리 버전 간 bitwise 일치까지 보장하지는 않는다.
- 학습 중 지표는 update 전 batch 오차들의 평균이다. Validation은 epoch 종료 후
  고정된 파라미터로 다시 계산한다. XY RMSE는 `sqrt(mean(dx²+dy²))`이다.

## 실제 데이터 입력 계약

`extract_nuscenes.py`는 nuScenes의 Car GT에서 아래 NPZ를 만든다.
**현재 경로는 GT 기반 사전학습이며 Fusion-Poly posterior 기반 학습이 아니다.**
Train detection/track posterior가 없는 현재 환경에서 사용자가 선택한 학습 경로다.
기존 tracker trace와 이 NPZ가 바로 호환된다고 가정하지 않는다.

```bash
python -m ctmot.training.extract_nuscenes \
  --dataroot "$HOME/dataset/nuScenes/full_trainval" \
  --output-dir Fusion_Poly_EXP/training/nuscenes_gt_pairs

# 실제 데이터로 작은 GPU 학습 테스트. 제한 옵션 생략 시 전체 pairs 사용.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m ctmot.training.train \
  --train-data Fusion_Poly_EXP/training/nuscenes_gt_pairs/train_pairs.npz \
  --val-data Fusion_Poly_EXP/training/nuscenes_gt_pairs/val_pairs.npz \
  --max-train-pairs 1024 --max-val-pairs 512 --epochs 10 --device cuda \
  --output-dir Fusion_Poly_EXP/training/neural_ode_real_smoke
```

추출 기본 범위는 공식 train 700개 / val 150개 scene 전체다. 소규모 추출은
`--train-scenes scene-0001 scene-0002 --val-scenes scene-0003`처럼 지정한다.
공식 split 소속, annotation instance/scene 연결 및 연속 keyframe 여부를 검증한다.
센서 파일, detection, tracker 결과는 읽거나 변경하지 않는다.

시간순 annotation `(t_prev, t0, tq)` 3개에서 1쌍을 만든다.

- **초기 state:** t0 GT의 global 위치·크기·yaw와 `(t_prev,t0)`의 후방 차분
  XY 속력 및 wrapped yaw rate. History는 현재를 포함해 정확히 2 keyframe이다.
- **정답:** tq GT 위치·크기·yaw와 `(t0,tq)`의 후방 차분 속력·yaw rate.
  속도 차분은 구간 평균이며 시점의 정확한 미분값은 아니다.
- μs 정수 timestamp의 차이를 사용하며 interval은 양수, 기본 최대 1초다.
  annotation 양옆이 누락되거나 keyframe이 끊긴 경우는 제외한다.
- `box_velocity()` 중앙 차분은 초기 속도에 사용하지 않는다. t0 이후 정보가
  초기 state로 유입되지 않도록 causal 함수는 이전·현재 annotation만 받는다.
- 모든 geometry는 global frame이다. Quaternion으로 body X축의 global XY heading을
  계산한다. 크기는 nuScenes `[w,l,h]` 그대로다. 속력은 기존 초기화 관례와 같은
  `norm(v_xy)`다. 후진·횡방향 운동은 이 CTRV 표현으로 충분히 표현되지 않는다.
- Mid GT 보간은 하지 않는다. 이 데이터는 약 2Hz keyframe 간 학습이며,
  4Hz 중간 query에서의 정확성은 별도로 검증해야 한다.
- 정지 객체도 포함하며 score/visibility/운동 크기에 따른 선택적 필터는 없다.

출력 `extraction.json`에 source JSON SHA256, split별 수·제외 사유·Δt 통계와
명령을 기록한다. NPZ에는 `instance_tokens`, 이전/초기/정답 annotation token,
`history_timestamp_us (N,2)`도 저장해 인과성과 대응을 재검산할 수 있다.

```bash
python -m ctmot.training.train \
  --train-data /path/to/train_pairs.npz --val-data /path/to/val_pairs.npz \
  --device cuda --output-dir Fusion_Poly_EXP/training/neural_ode_real
```

| NPZ 필드 | 형태 / 의미 |
| --- | --- |
| `initial_state` | float `(N,9)`, t0까지 정보로 구성. 현재 extractor는 causal GT state, tracker posterior 아님 |
| `target_state` | float `(N,9)`, tq 시점 학습 정답. 같은 객체·global 좌표 |
| `state_timestamp_us` | int64 `(N,)`, initial state가 표현하는 시각 |
| `query_timestamp_us` | int64 `(N,)`, tq > t0 |
| `scene_names` | Unicode `(N,)`, train/val 간 scene 중복 금지 |
| `split` | Unicode scalar, `train` 또는 `val` |
| `coordinate_frame` | Unicode scalar, `global` |
| `state_layout` | Unicode `(9,)`, 위 state 순서의 필드명 |
| `object_class` | Unicode scalar, `car` |
| `state_source` | Unicode scalar, posterior/velocity/target 출처와 causal history 정책 설명 |

모델에는 initial state와 Δt만 전달한다. 학습용 미래 정답은 **loss의 target**으로만
사용하며 predictor 입력이나 initial state 구성에 사용하지 않는다. Validation은
역전파하지 않는다. Train split만 optimizer에 전달한다. Loader는 metadata와 scene
중복을 검사한다. `dataset=nuscenes` metadata가 있으면 공식 split 소속도 검사한다.
외부에서 만든 NPZ의 causal history 진위까지 loader가 증명하지는 않는다.
추출기의 token/time audit를 이용해 검산해야 한다. 제한 옵션으로 학습 쌍을 줄이면
seed 기반으로 추출하며 config에 원본 row index와 원본/사용 개수를 기록한다.

## 출력과 한계

- `config.json`: 실행 명령, hyperparameter, 환경 버전, scene 목록, 입력 SHA256.
- `metrics.json`: 초기 validation, epoch별 진단, best epoch, 종료·최종 분석 상태.
- `best_loss.pt`, `best_xy.pt`, `best_moving_xy.pt`: 각 validation 지표의 독립 최저값.
- `best.pt`: 기존 CLI 호환을 위해 `best_loss.pt`와 같은 모델을 저장한다.
  초기 zero-residual도 epoch 0 후보다. 개선되지 않으면 epoch 0이 best로 남는다.
- `last.pt`: 마지막 완료 epoch의 model state dict. Optimizer 재개 기능은 이번 범위에 없다.

저장된 파라미터는 자동으로 추적기에 연결되지 않는다. 현재 모델은 history를 보지
않으므로 동일 speed/yaw rate에서 서로 다른 운동 의도를 구별하지 못한다.
GT 사전학습과 추적 시 noisy posterior 사이에는 입력 분포 차이가 있다. 실제 tracker
posterior 학습, history 조건화, 추론 연결 및 AMOTA/IDS 검증은 후속 작업이다.

예를 들어 현재 `[speed,yaw_rate]=[10,0]`은 과거 속력이 `6→8→10`인 가속 차량과
`14→12→10`인 감속 차량을 구분하지 못한다. 현재 네트워크는 같은 입력에 같은
가속도를 출력하며 상충하는 학습 정답을 평균내는 방향으로 학습될 수 있다.
추천 확장은 각 track의 과거 state와 실제 Δt를 encoder로 요약한 context를
공유 dynamics에 조건으로 주는 것이다. 파라미터는 공유하되 history/context는
track별로 유지한다. History를 써도 미래 의도 자체가 관측되지 않으면 불확실성은
남는다. 이 구조 변경은 이번 데이터 연결 작업에 포함하지 않았다.

## Neural ODE V1 전체 학습

저장소 루트에서 다음 명령을 실행한다. 전체 학습 자체는 사용자가 실행한다.

```bash
conda activate ctmot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u -m ctmot.training.train \
  --full-training \
  --train-data Fusion_Poly_EXP/training/nuscenes_gt_pairs_20261209/train_pairs.npz \
  --val-data Fusion_Poly_EXP/training/nuscenes_gt_pairs_20261209/val_pairs.npz \
  --device cuda --epochs 80 --patience 10 \
  --output-dir Fusion_Poly_EXP/training/neural_ode_v1_full
```

`--full-training`은 train 366,549쌍 / validation 70,835쌍을 요구한다.
MLP 2→32→2, Adam lr=0.003, batch=64, float64, seed=42,
기존 loss scale과 RKF45 tolerance를 검증한다. Subsampling 옵션이나 변경된
학습 조건, 80 초과 epoch는 거부한다. 모든 쌍을 사용하고 train만 매 epoch
기존 방식으로 shuffle한다. 정지/이동 균형 sampling이나 추가 loss는 없다.

Early stopping은 validation **Total Loss**의 strict improvement (`min_delta=0`)를
기준으로 한다. Epoch 0과 이후 최저값을 기준으로 10 epoch 연속 개선이 없으면
종료한다. XY 기준 best checkpoint는 이 판단과 독립적이다. 최대 80 epoch까지
실행한다. 초기 상태보다 개선되지 않으면 best는 epoch 0일 수 있다.

학습 전 전체 validation에 원본 Fusion-Poly Physical CTRV + actual Δt와
zero-residual Neural ODE를 실행한다. Physical CTRV는 원본
`motion_module.motion_model.CTRV.stateTransition`을 호출하며
`|yaw_rate|<0.001` 직진 근사도 보존한다. Geometry/global 좌표/실제 Δt/정답/
loss scale은 동일하다. Training pipeline에는 연결하지 않는다.

다음 산출물을 자동 저장한다.

| 파일 | 내용 |
| --- | --- |
| `baselines.json` | 학습 전 Physical CTRV / Neural ODE의 전체 validation 지표 |
| `epochs.csv`, `metrics.json` | 매 epoch train/val total loss, 9 state의 MSE/RMSE, loss 정규화·기여, moving/stationary XY, NFE·gradient·시간 |
| `epoch_speed_bins.csv` | Epoch·split·초기 속력 구간별 수, loss 및 prediction error |
| `first_epoch_timing.json` | 실제 첫 epoch의 train/validation 시간과 저장·그림 생성을 포함한 wall 시간, 사용 쌍 수 |
| `comparison.csv/json` | Physical CTRV·학습 전 모델·세 best·last의 최종 validation 지표 및 Physical CTRV 대비 개선율 |
| `comparison_speed_bins.csv` | 최종 checkpoint별 속력 구간 평가와 XY 개선율 |
| `comparison_states.csv` | 9개 state별 오차와 Physical CTRV 대비 RMSE 개선율 |
| `comparison_scenes.csv` | Scene별 XY 개선/악화 |
| `degraded_cases.csv` | Checkpoint별 XY 오차 증가가 큰 최대 50쌍. Source row, scene, timestamp, 가능한 경우 instance/annotation token |
| `final_predictions.npz` | 전체 validation의 초기 state·정답·timestamp·source row·각 variant 예측 |
| `analysis.txt` | 지표별 개선/악화, XY가 개선·악화된 pair 수와 해석의 한계 |
| `learning_curves.png/pdf` | 매 epoch 갱신되는 학습 곡선 |
| `comparison.png/pdf`, `speed_bins.png/pdf` | 최종 개선율과 속력별 오차·샘플 수 |

속력 구간(m/s)은 `[0,.5), [.5,2), [2,5), [5,10), [10,20), [20,∞)`다.
Moving은 초기 속력 ≥0.5, stationary/slow는 <0.5로 분류한다. 미래 정답으로
group을 나누지 않는다. 비어 있는 구간의 오차는 `null`이며 0으로 간주하지 않는다.
State 중 z/w/l/h는 RMSE만 진단하고 loss 기여는 0이다. 학습 loss는 계속
x/y/speed/yaw/yaw rate 5성분의 기존 정규화 MSE다. 개별 성분의
`normalized_mse / 5`가 total loss에 대한 기여다.

NFE는 batch RHS forward 호출 횟수 합/평균이며 accepted/rejected step도 기록한다.
역전파는 저장된 그래프를 사용하므로 adjoint backward NFE는 없다. Gradient norm은
clipping 전 전체 파라미터의 L2 norm이며 epoch별 평균/최댓값, clipping batch 수를
기록한다. Train 지표는 각 update 전 prediction의 누적 평균으로, 한 고정 모델의
train-set 재평가가 아니다. Validation은 epoch 종료 후 고정 가중치로 계산한다.
CUDA 시간을 epoch 경계에서 동기화한다. Baseline 시간은 첫 학습 epoch 시간과
분리한다. 첫 epoch에는 초기 실행 비용이 포함될 수 있으므로 이후 epoch 시간도
함께 확인한다. 전체 데이터 1 epoch 실측은 full 명령 실행 뒤 생성된다.

학습 종료 후 각 checkpoint를 재로드해 전체 validation을 평가한다. 같은 epoch의
checkpoint는 평가를 공유하며 저장 시의 loss/XY와 재현되는지 검사한다.
개선율은 `100*(Physical CTRV - model)/Physical CTRV`다. 양수는 개선, 음수는
악화이며 기준값이 0이거나 빈 group이면 `null`이다. Total Loss 감소와 XY 개선을
별도로 기록한다. Validation으로 checkpoint를 선택했으므로 독립 test 성능이나
통계적 유의성·AMOTA/IDS 개선으로 해석하지 않는다.

검증 명령:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -W ignore::PendingDeprecationWarning -m unittest ctmot.training.test_training -v
```

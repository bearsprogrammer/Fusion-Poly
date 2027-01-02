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

## 고정 checkpoint의 RKF45 tolerance 평가

`evaluate_tolerance.py`는 학습이나 tracker 설정 변경 없이 T0–T4의 수치 적분을 비교한다.
전체 validation NPZ가 checkpoint에 기록된 SHA-256과 일치해야 하며, 70,835쌍,
float64, batch 64, 기존 loss scales와 `max_step_s=0.05`를 유지한다.

```bash
conda activate ctmot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u -m ctmot.training.evaluate_tolerance \
  --checkpoint Fusion_Poly_EXP/training/neural_ode_v1_full/best_moving_xy.pt \
  --val-data Fusion_Poly_EXP/training/nuscenes_gt_pairs_20261209/val_pairs.npz \
  --output-dir Fusion_Poly_EXP/training/tolerance_v1_epoch36_20261211 \
  --device cuda
```

- 출력 폴더는 비어 있어야 한다. 이전 실험의 정확한 재현에는 그 실험의
  `checkpoint_snapshot.pt`를 `--checkpoint`로 사용하고 새 출력 폴더를 지정한다.
- T0 `1e-7/1e-9`, T1 `1e-6/1e-8`, T2 `1e-5/1e-7`, T3 `1e-4/1e-6`, T4 `1e-3/1e-5`.
- T0에서 checkpoint의 기존 전체 validation 7개 핵심 지표를 먼저 재현 검증한다.
- Mixed batch는 NPZ 행 순서를 유지한다. GPU 입력은 미리 올리고, 각 평가 pass의
  첫 batch로 3회 warm-up 후 매 batch 전후 CUDA synchronize를 수행한다.
  Forward wall time에는 solver의 Python 제어가 포함되며 데이터 로드, GPU 입력 전송,
  결과 CPU 복사, 지표 계산, 파일 저장은 제외한다.
- Mixed timing은 T0→T4, T4→T0, T0→T4 순서의 3회 중앙값이다.
  세 번의 prediction이 bitwise 동일한지도 검증한다. Physical CTRV는 원본 NumPy
  transition을 CPU에서 동일 순서/batch로 3회 측정하므로 GPU kernel 속도 비교가 아니다.
- Homogeneous batch는 초기 속력 `[0,.5), [.5,2), [2,5), [5,15), [15,inf)`별로
  행을 분리하고 각 구간 내부에서는 원래 순서를 유지한다. 각 tolerance 간 grouping은 같다.
  Homogeneous timing은 1회이며 mixed timing과 구분한다.
- Mixed의 속력별 NFE는 해당 샘플이 속한 **batch NFE의 sample-weighted 평균**이다.
  Homogeneous의 NFE는 해당 구간 **batch NFE 평균**이다. 둘 다 개별 객체 NFE가 아니다.
- 개별 적분/EKF 검증은 seed 42로 구간별 8쌍(총 40쌍)을 고정 추출한다.
  기존 `CTMotionPrediction`의 실제 시간 기반 flow Jacobian을 사용한다.
  P/Q는 원본 high config의 Car 초기값이며 추가로 동일 대각분산의 고정 SPD 상관행렬 P를
  검증한다. **GT 초기 state + 초기 covariance/stress covariance** 조건이며 실제 tracker
  posterior 또는 여러 프레임 correction 결과를 대체하지 않는다.
- Jacobian은 adaptive step 결정에 대한 미분을 제외하는 기존 autograd 정의를 유지한다.
  T0에서 구간별 1개 state에 central finite difference(`epsilon=1e-4`)를 추가 대조한다.
- T0는 numerical reference이며 GT나 정확한 해석해가 아니다.
  차이 통계는 XY Euclidean norm 및 speed/yaw/yaw-rate의 절대 차이에 대한
  Mean/RMSE/P95/Max이며 yaw 차이는 wrapping한다.
- `comparison.csv/json`, `numerical.csv`, `speed_bins.csv`, `mixed.json`,
  `homogeneous.json`, `ekf.json/csv`, batch별 CSV, prediction NPZ, 6종 PNG/PDF를 저장한다.
  `manifest.json`에 실행 명령, checkpoint/data/source hash, 환경과 측정 정책을 기록한다.
  `status.json`에는 재현/완료 또는 실패 사유를 기록한다. 실패 시 결과를 숨기거나
  solver 설정을 자동 완화하지 않고 중단한다.
- XY/Moving XY 증가율 0.1% 조건을 CSV에 기록한다. 다른 state 및 EKF 항목에는
  임의의 합격 기준을 넣지 않으며, 수치와 제한을 함께 검토한 뒤 후보를 판단한다.

최소 검증:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -W ignore::PendingDeprecationWarning -m unittest ctmot.training.test_tolerance -v
```

첫 실행 결과: `Fusion_Poly_EXP/training/tolerance_v1_epoch36_20261211/README.md`.
Mixed T4는 3.114배 빨랐으나 homogeneous 최대차이 상태의 단일 객체 F/P 상대 차이가
4.818%/1.497%까지 증가했다. 따라서 state-only 후보 T4와 보수적인 tracker 검증 후보 T2를
구분한다. 추가 최대차이 6개 상태의 결과는 `ekf_extremes/`에 있으며, 구체적 허용 기준이
없는 F/P에 GT XY의 0.1% 기준을 임의 적용하지 않았다.

Runner는 mixed/homogeneous 평가 후 저장된 homogeneous 결과에서 각 tolerance와
state 항목의 최대 차이 source row 합집합을 고정하여 추가 EKF 검사를 수행한다.
전체 평가를 반복하지 않고 후처리만 재현하려면 다음을 실행한다(해당 출력 폴더의
파생 figure/추가 진단 파일을 갱신하며 원본 checkpoint와 prediction은 변경하지 않음).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -c "from ctmot.training.evaluate_tolerance import inspect_saved; inspect_saved('Fusion_Poly_EXP/training/tolerance_v1_epoch36_20261211')"
```

## Stage 1 — T2 학습·posterior replay·tracking 검증

이전 고정-weight tolerance 평가는 backward/학습 수렴을 보장하지 않는다.
`validate_stage1.py`는 기존 V1 모델·solver·loss·optimizer를 재사용하면서 동일 batch,
초기 weight, shuffle seed를 맞춘 T0/T2 비교를 수행한다. Train 4,096 / val 2,048쌍을
공식 split NPZ에서 seed42/43으로 고정 선택하고 source row를 저장한다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u -m ctmot.training.validate_stage1 \
  --checkpoint Fusion_Poly_EXP/training/tolerance_v1_epoch36_20261211/checkpoint_snapshot.pt \
  --train-data Fusion_Poly_EXP/training/nuscenes_gt_pairs_20261209/train_pairs.npz \
  --val-data Fusion_Poly_EXP/training/nuscenes_gt_pairs_20261209/val_pairs.npz \
  --output-dir Fusion_Poly_EXP/training/stage1_t2_repeat/training \
  --device cuda --epochs 20
```

학습된 dynamics의 높은 NFE 구간도 확인하려면 같은 명령에
`--initialization checkpoint --epochs 5`를 추가하고 **새 출력 폴더**를 지정한다.
각 비교 내부에서 초기화 및 Adam state는 같으며, 원본 checkpoint는 변경하지 않는다.
이 소규모 추가 학습의 가중치는 tracking 실험에 사용하지 않는다.

- Gradient는 scratch 및 고정 epoch36 두 weight에서 mixed/5개 속력 구간의 동일 batch를
  평가한다. Full gradient vector, relative L2/max absolute/cosine, loss 차이를 저장한다.
- Warm-up 3회 + 측정 3회, CUDA synchronization. Forward에는 loss 계산이 포함되고
  backward 시간은 gradient 추출/clip/Adam step을 제외한다. Adjoint를 사용하지 않으므로
  backward에서 RHS NFE를 새로 발생시키지 않는다. Adaptive step 결정은 기존대로 detach된다.
- 기존 `run_epoch`로 학습/검증하고 epoch별 parameter 차이를 저장한다. Adam/lr0.003,
  batch64, float64, grad clip10, MLP162개 parameter, loss scales를 유지한다.
- `T0_last.pt`, `T2_last.pt`는 매 epoch 갱신하며 모델과 optimizer state를 저장한다.
  기존 V1 checkpoint와 독립적인 실험 출력이다.

실제 track posterior 검증과 full val rollout:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u -m ctmot.training.stage1_tracking \
  --checkpoint Fusion_Poly_EXP/training/tolerance_v1_epoch36_20261211/checkpoint_snapshot.pt \
  --mode replay --output-dir Fusion_Poly_EXP/training/stage1_t2_repeat/replay

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u -m ctmot.training.stage1_tracking \
  --checkpoint Fusion_Poly_EXP/training/tolerance_v1_epoch36_20261211/checkpoint_snapshot.pt \
  --mode full --methods T0 T2 T3 --workers 6 \
  --output-dir Fusion_Poly_EXP/training/stage1_t2_repeat/full
```

- 사용자가 선택한 **per-track 적분**을 유지한다. GPU batch state 적분으로 대체하지 않는다.
  Tracking은 CPU float64, worker당 torch thread1. 원본 `Tracker`의 Car motion prediction만
  임시 instance adapter로 교체하고 원본 association/correction/score/lifecycle를 호출한다.
- 모델은 GT Car 전용이므로 나머지 6개 클래스는 원본 High prediction을 유지한다.
- key는 sample timestamp, mid는 원래 cache의 max(camera timestamps); actual dt는 각
  track의 이전 event state 시각과 현재 query 시각의 차이다. Birth에도 같은 시각을 부여한다.
- 기존 CT covariance 정책을 유지한다: key만 FPFᵀ+Q, mid P 유지. Mid Jacobian 누적은
  별도 TODO이며 이번 작업에 함께 적용하지 않았다. F는 현재 learned flow의 autograd다.
- Replay는 scene-1072/0099/0101/0915/0969/1062의 원본 tracker를 인과적으로 실행해
  실제 state/P/Q를 얻는다. Scene당 key/mid 각각 최대64개를 균일 선택하여 768개 상태를
  동일 입력에서 비교한다. GT 초기 covariance 실험과 구분한다. GT는 추적 입력에 없다.
- Full은 val150 scenes, 6019 key +5869 mid. 기존 Stage4 전처리 cache와 source config hash를
  검증하고 재사용한다. Scene 완료 파일은 보존하며 동일 checkpoint/config 실행에서 재개한다.
- 기존 baseline High 공식 결과는 재평가하지 않는다. Neural 모델은 기존 epoch36 그대로이며,
  소규모 학습 실험으로 갱신된 가중치를 full tracking에 넣지 않는다.

공식 평가(각 T0/T2/T3에 실행):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u -m ctmot.training.stage1_evaluation \
  --result Fusion_Poly_EXP/training/stage1_t2_repeat/full/runs/full/T2/results.json \
  --output-dir Fusion_Poly_EXP/training/stage1_t2_repeat/full/evaluation/T2
```

평가는 공식 devkit의 Car accumulation과 7-class aggregation을 사용한다.
다른 6개 클래스의 geometry/score 및 scene별 ID 일대일 대응을 검증한 경우에만
기존 B0 class 결과를 재사용하며, 검증 실패 시 중단한다. 기존 클래스 지표를 임의로
신규 결과로 간주하지 않는다. Class별 intermediate를 저장하므로 같은 입력에서 평가를
재개할 수 있다. 원본 devkit 코드/metrics/threshold 선택은 변경하지 않는다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -W ignore -m unittest ctmot.training.test_stage1 -v
```

Tracker runtime은 mean뿐 아니라 F 생성·association·correction·원본 timing 파일 I/O를
포함하고 input cache load/전처리는 제외한다. `counters.nfe`는 **mean forward NFE만** 센다.
기존 `CTMotionPrediction.predict(with_jacobian=True)`는 mean용 적분과 F용 적분을 각각
실행하므로 두 forward의 실제 RHS 호출 합은 `2*nfe`이며, Jacobian backward도 추가된다.
Training의 mean-only forward/backward 측정과 혼동하지 않는다.

**Stage1 추가 발견:** 고정 baseline posterior replay가 통과해도 learned full rollout에서
평형 근처 state의 autograd F가 부정확할 수 있었다. Scene-0036 track5의 한 상태에서
기존 T0/T2/T3 F norm은8.72/663.17/1897.29인데, 유한차분과 변분방정식 적분은 약2.78548로
일치했다. 이 진단은 실험 방법을 바꾸지 않고 독립 검산한 것이며, 기존 tracker에는
변분방정식이나 covariance 보정을 적용하지 않았다. 자세한 원자료는 Stage1 결과 README 참조.

Stage1 최종 확인(2026-12-12): T0 공식 평가 완료(AMOTA0.772791/IDS420).
T2 scene-0930 및 T3 scene-0916은 correction의 `Singular matrix`가 같은 조건에서 재현되어
149/150scene 상태로 남았으며 full-val AMOTA/IDS를 산출하지 않았다. 실패 scene을 제외하지 않는다.
`stage1_tracking`은 scene 실패 정보를 `rollout_status.json`/`rollout_failures.json`에 저장하고,
평가 waiter는 실패한 rollout을 무한히 기다리지 않고 원인을 알리며 종료한다.
원본 tracker/model/solver나 scientific 설정은 변경하지 않았다.
상세 결과: [Stage1 결과 보고서](../../Fusion_Poly_EXP/training/stage1_t2_20261211/README.md).

사용자의 수치 오류 수정 요청에 따라 후속 실험에 `--jacobian-method variational`을 추가했다.
기존 state9와 transition Jacobian F81 성분을 함께 적분하고 양쪽 오차를 RKF45 controller에 포함한다.
같은 learned model의 해석적 `df/dx`를 사용하며 autograd로 검산했다. 기존 학습 forward와 기본
`autograd` adapter는 유지한다. 원본 correction/association/gate/lifecycle/Q/R는 변경하지 않았다.
수정된 결과는 `Fusion_Poly_EXP/training/stage1_variational_20261212/`에 분리한다.
기존 성공 scene과 새 F 방법의 실패 scene 결과를 혼합하지 않고, T0/T2/T3에 동일한 수정 조건을 적용한다.
다른 Jacobian 방법이나 prediction source로 같은 출력 폴더를 재개하면 runner가 거부한다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u -m ctmot.training.stage1_tracking \
  --checkpoint Fusion_Poly_EXP/training/stage1_t2_20261211/full/checkpoint_snapshot.pt \
  --mode full --methods T0 T2 T3 --jacobian-method variational --workers 6 \
  --output-dir Fusion_Poly_EXP/training/stage1_variational_20261212/full
```

이번 실행의 NFE는 한 번의 joint state/F RHS 호출 수다. 원래 방식은 mean solve를 두 번 실행하므로
mean-only NFE 대신 `rhs_evaluations_total`과 runtime으로 비교한다. 수정 원인과 검산 결과:
[Variational 후속 보고서](../../Fusion_Poly_EXP/training/stage1_variational_20261212/README.md).

저장한 실제 문제 상태의 독립 검산 재현:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -c "from ctmot.training.stage1_tracking import critical_flow_check; critical_flow_check('Fusion_Poly_EXP/training/tolerance_v1_epoch36_20261211/checkpoint_snapshot.pt', 'Fusion_Poly_EXP/training/stage1_t2_20261211/covariance_diagnostic/critical_state.npz', 'Fusion_Poly_EXP/training/stage1_t2_20261211/covariance_diagnostic_repeat')"
```


### Stage 1 후속 최종 평가 완료 (2026-12-12)

Variational F 조건의 T0/T2/T3 모두 val150scene 공식 평가를 완료했다.
세 설정의 전체 AMOTA **0.772797742**, IDS **418**, Car AMOTA **0.863999515**, Car IDS **239**는 동일하다.
T0 대비 T2/T3의 scene worker-time speedup은 **2.032배 / 2.870배**, NFE 감소는 **54.39% / 68.03%**다.
이는 state/F joint 적분 조건의 비교이며 위의 이전 autograd T0 및 실패149scene 결과와 혼합하지 않는다.
원본 High 대비 IDS는5건 감소했으나 전체 AMOTA는0.000142146 낮아졌고 FP/Frag는 증가했다.
따라서 tolerance 완화의 효율은 확인했지만 Neural V1의 종합적인 tracking 우위는 확인하지 못했다.
Gradient·짧은 학습·posterior replay·최종 공식 지표·수치 안정성·재현 CLI를 합친
[Stage 1 최종 보고서](../../Fusion_Poly_EXP/training/stage1_variational_20261212/README.md)를 참조한다.
기존 완료 실험은 재실행하지 않았으며, T3 학습 및 full80epoch 수렴 동일성은 미검증이다.

### Stage 2-B — V2 5D history-conditioned dynamics (2026-12-14)

| 버전 | 추출·학습 `--model` | 평가·추적 모델 키 | 학습 좌표계 |
|---|---|---|---|
| Neural ODE V2 | `v2` | `neural_ode_v2` | global 축, 적분 시작 위치만 평행이동 |
| Neural ODE V2.1 | `v2.1` | `neural_ode_v2_1` | 첫 관측 `t_-2`의 객체 위치와 heading |

기존 `nuscenes_gt_history_v2`, `neural_ode_v2_full` 및 epoch 29는 V2에 해당한다.
새 V2.1 학습은 `nuscenes_gt_history_v2_1`, `neural_ode_v2_1_full`에 별도로 저장한다.
데이터·학습 manifest와 checkpoint config에서 버전과 좌표계를 확인할 수 있다.

- 모델: `ctmot/models/history_dynamics.py`의 `HistoryConditionedCTRVDynamics`.
  `Linear(5,32) → Tanh → Linear(32,2)`, float64, **258 parameters**.
  Hidden은 PyTorch 기본 초기화, output weight/bias는 0. V1 가중치로 초기화하지 않는다.
- MLP 입력 순서: `[current_speed, current_yaw_rate, history_speed, history_yaw_rate, history_delta_t_s]`.
  앞의 두 값은 적분 중 CTRV9 state에서 읽고, 뒤의 세 값은 source 시점의 고정 context다.
  Context는 함수 인자로 전달하며 shared model 내부에 변경 가능한 history를 저장하지 않는다.
- 네 annotation `t_-2 < t_-1 < source < query`가 같은 instance/scene의 연속 keyframe인지 검증한다.
  History speed/rate는 `t_-2 → t_-1`, current는 `t_-1 → source`, target은 `source → query`의
  actual-time backward difference다. Yaw 차이는 wrap한다. 미래 annotation은 target에만 사용한다.
- `history_delta_t_s = (source_us - t_-1_us) * 1e-6`이며 prediction horizon과 다르다.
  Timestamp는 int64 μs에서 먼저 빼고 초로 변환한다. 절대 시각은 MLP 입력이 아니다.
- 기존 initial/target/timestamp NPZ 필드를 유지한다. 추가 필드:
  `history_context (N,3)`, `history_layout`, `history_state (N,9)`,
  `history_state_timestamps_us (N,2)` = `[t_-2,t_-1]`, `history_previous_annotation_tokens`.
  기존 `history_timestamp_us (N,2)`는 `[t_-1,source]`로 유지한다.
  기존 previous/initial/target annotation token과 합쳐 4개 annotation을 추적할 수 있다.
- V2.1 학습은 각 입력 구간의 첫 관측 `t_-2`에서 해당 객체의 위치를 원점으로, bbox heading을
  +X로 둔다. 추출 파일은 global 좌표와 `first_observed_pose (N,4)` = `[x,y,z,yaw]`를
  보관한다. 학습과 검증에서는 source/target을 같은 로컬 좌표계로 변환한다. 과거 속력·yaw rate와
  시간 간격은 이 변환에서도 값이 같다. X/Y별 오차는 전후/좌우 축 기준이고, 저장하는 예측
  `final_predictions.npz`는 global로 역변환한다. 이 필드가 없는 이전 NPZ는 기존 평가 도구에서
  읽을 수 있으며, 새 V2.1 학습용 데이터는 아래 추출 명령으로 생성한다.
- `extraction.json`에 제외 수/사유, history 분포, 시간 순서 검사, 공식 scene 선택, 원본/NPZ 해시를 저장한다.
  V2 전체 쌍 수는 추가 history 조건 때문에 V1과 다르다. `--full-training`은 V2 추출 기록의
  공식 700/150 scene 요청·실제 쌍 수·NPZ 해시·max gap 1s를 검증한다. V1 count/T0 검증은 유지한다.
- Adam 0.003, batch64, clip10, float64, seed42, loss scales `[1,1,1,.1,.1]`, max80epoch,
  validation-loss patience10. V2는 T2 `rtol=1e-5, atol=1e-7, max_step=0.05s`를 명시해야 한다.
- Physical CTRV Actual Δt, frozen trained V1, V2를 **동일한 V2 validation 행**에서 비교한다.
  V1/V2 평가 tolerance는 T2다. V1의 원래 학습 데이터 범위/T0가 다르므로 architecture-only ablation이 아니다.
  Physical CTRV는 기존 코드의 `|yaw_rate|<0.001` 직선 근사를 유지한다. Zero-residual ODE와 그 근사 차이를 구분한다.
- Epoch별 state loss/RMSE, moving/slow XY, 속력 구간별 오차, batch-level NFE mean/P95/max,
  accepted/rejected steps, gradient norm, 소요 시간을 저장한다. Moving은 source speed ≥0.5m/s다.
  오류 시 첫 batch에서 중단하고 `failure.json`을 남긴다. 성공 epoch에만 zero failure를 기록한다.
- Best loss/XY/moving XY 및 last checkpoint를 별도로 저장한다. Epoch0도 best 후보에 포함한다.
  V2 checkpoint에는 optimizer와 CPU/CUDA/shuffle RNG 상태도 저장한다. 자동 resume CLI는 구현하지 않았다.
- Full 결과가 나오면 `comparison*.csv/json`, `degraded_cases.csv`, `learning_curves.png/pdf`,
  `comparison.png/pdf`, `speed_bins.png/pdf`, run별 `README.md`로 분석한다. Total Loss만으로 우위를 판단하지 않는다.

저장소 루트에서 실행한다. 아래 두 출력 디렉터리는 **새 경로**여야 하며 기존 결과는 덮어쓰지 않는다.
로그는 output 디렉터리 밖에 둔다. 전체 추출/학습은 이번 Phase A에서 실행하지 않았다.

```bash
conda activate ctmot
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# 1. 공식 Train/Val 전체 V2.1 데이터 추출
python -u -m ctmot.training.extract_nuscenes \
  --model v2.1 \
  --dataroot "$HOME/dataset/nuScenes/full_trainval" \
  --output-dir Fusion_Poly_EXP/training/nuscenes_gt_history_v2_1 \
  2>&1 | tee /tmp/ctmot_v2_1_extract.log

# 2. V2.1 Full Training
python -u -m ctmot.training.train \
  --model v2.1 --full-training \
  --train-data Fusion_Poly_EXP/training/nuscenes_gt_history_v2_1/train_pairs.npz \
  --val-data Fusion_Poly_EXP/training/nuscenes_gt_history_v2_1/val_pairs.npz \
  --v1-checkpoint Fusion_Poly_EXP/training/neural_ode_v1_full/best_moving_xy.pt \
  --output-dir Fusion_Poly_EXP/training/neural_ode_v2_1_full \
  --device cuda --epochs 80 --patience 10 \
  --batch-size 64 --lr 0.003 --hidden-dim 32 --seed 42 \
  --loss-scales 1 1 1 0.1 0.1 \
  --rtol 1e-5 --atol 1e-7 --max-step-s 0.05 \
  2>&1 | tee /tmp/ctmot_v2_1_train.log
```

V2를 재학습할 때는 2번 명령의 `--model v2`와 기존 `nuscenes_gt_history_v2`의 NPZ를
사용하고 새 출력 경로를 지정한다.

Phase A sanity 데이터는 train scene-0525/0901, val scene-0105/0916에서 각각 4,568/3,344쌍을
추출한 후 seed42/43으로 **1,024/512쌍**을 선택했다. 다수 정지 차량을 포함한 편의 subset이며
전체 validation 성능을 대변하지 않는다. GPU: RTX5070Ti, torch2.9.1+cu128, float64/T2.
10epoch 완료, failure/NaN/Inf 없음, train mean NFE/batch 71.25–72, epoch wall 1.55–1.84s.
Best loss/moving XY는 epoch0, best overall XY는 epoch8이다.

| 동일 512쌍 | Loss | XY RMSE (m) | Moving XY (m) |
|---|---:|---:|---:|
| Physical CTRV Actual Δt | 0.02478834 | 0.17383778 | 0.47809968 |
| 기존 trained V1, T2 | 0.02262362 | 0.16574611 | 0.46200051 |
| V2 zero-residual, epoch0 | 0.02478834 | 0.17383779 | 0.47809968 |
| V2 best XY, epoch8 | 0.02683322 | 0.17324109 | 0.48195702 |
| V2 last, epoch10 | 0.02669621 | 0.17360037 | 0.48282251 |

**소규모 테스트에서 V2의 우위는 확인되지 않았다.** Best overall XY는 소폭 감소했지만 moving XY와
loss는 악화했다. 학습 동작/고정 context/gradient/checkpoint 검증과 성능 검증은 구분한다.
결과: `Fusion_Poly_EXP/training/stage2b_v2_20261214/sanity_cuda/`.

V2 및 기존 V1 관련 회귀 테스트:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m unittest ctmot.training.test_history_training ctmot.training.test_training \
  ctmot.training.test_stage1 ctmot.training.test_tolerance -v
```

검증 범위: 독립 CTRV 해석해·평행이동 검산, 적분 중 current 변화와 고정 context,
history gradient/weight update/출력 표현력, causal 미래 입력 차단, split/time/instance 연결,
V1 동일 update/기존 checkpoint 로드, V2 checkpoint 재로드 prediction 재현.
타입 검사 도구(mypy/pyright)와 프로젝트 설정은 현재 환경에 없어 정적 타입 검사는 미실행이다.
문법 검사는 타입 검사와 구분한다. Mid Jacobian 누적 및 CT association은 이번 범위에 포함하지 않았다.

### 공통 Motion Prediction 평가 데이터 추출 (2026-12-15)

`extract_evaldata.py`는 재학습·tracking 실행 없이 **공통 V2 history-valid val 66,589쌍**을 평가한다.
기존 `load_pairs/predict_batch/physical_ctrv`, `accuracy/Diagnostics`, timing helpers를 재사용한다.
모델 구현과 학습 evaluator/Tracker/solver는 수정하지 않는다.

기본 [evaldata_config.yaml](evaldata_config.yaml)은 다음 5개 기존 구현을 선택한다.

| Model name | 사용 Δt | 구현 / checkpoint |
|---|---|---|
| vanilla_ctrv | nominal **0.5s** | 원본 analytic CTRV |
| physical_ctrv | actual | 동일 analytic CTRV |
| physical_ctrv_ode | actual | 기존 zero-residual `NeuralCTRVDynamics`, a=alpha=0 |
| neural_ode_v1 | actual | V1 `best_moving_xy.pt`, epoch36 |
| neural_ode_v2 | actual | V2 `best_moving_xy.pt`, **epoch29** |

ODE 3종은 공통 T2/float64/batch64를 사용한다. V2 history는 source에서 고정하며 미래 GT는
target/error/group label에만 사용한다. 실제 dataset count와 checkpoint 내부 epoch/class를 읽어 검증한다.
원본 NPZ 순서를 유지하고 `--max-samples`는 seed로 선택한 행을 원본 순서로 정렬한다.
각 source/target sample token은 공식 `sample.json`의 정확한 scene/timestamp와 연속 링크로 대응시킨다.
State는 모두 global CTRV9이며 적분 wrapper의 local 평행이동과 복원을 그대로 재사용한다.

전체 실행 CLI (저장소 루트, 새 output 경로):

```bash
conda activate ctmot
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

python -u -m ctmot.training.extract_evaldata \
  --config ctmot/training/evaldata_config.yaml \
  --data Fusion_Poly_EXP/training/nuscenes_gt_history_v2/val_pairs.npz \
  --dataroot "$HOME/dataset/nuScenes/full_trainval" \
  --output-dir Fusion_Poly_EXP/evaldata/unified_motion_20261215 \
  --device cuda --batch-size 64 --nominal-delta-t-s 0.5 \
  --rtol 1e-5 --atol 1e-7 --max-step-s 0.05 \
  --warmup-batches 3 --repeats 3
```

`--max-samples`를 생략하면 전체 66,589쌍을 평가한다. 이 전체 실행은 사용자 담당이며 Codex는
256쌍 smoke test만 수행했다. `--models neural_ode_v1 neural_ode_v2`처럼 선택하거나
`--v1-checkpoint/--v2-checkpoint`로 경로를 교체할 수 있다. YAML/JSON config의 상대 경로는 저장소 루트 기준이다.
같은 kind의 새 checkpoint를 name으로 구분할 수 있다. 대표 사례 comparator는 kind별 첫 모델이며
해당 name mapping을 manifest에 기록한다. 새 dynamics 구현이 생기면 `make_model()` factory에
기존 adapter를 등록한 뒤 config의 kind를 추가한다. 미구현 CTRA를 임의로 생성하지 않는다.

V2와 V2.1을 같은 행에서 비교할 때는 V2.1 검증 NPZ를 사용한다. V2.1은 첫 heading
좌표계에서 적분하며, 두 모델의 예측은 모두 global CTRV9로 저장한다.

```bash
python -m ctmot.training.extract_evaldata \
  --data Fusion_Poly_EXP/training/nuscenes_gt_history_v2_1/val_pairs.npz \
  --models neural_ode_v2 neural_ode_v2_1 \
  --v2-1-checkpoint Fusion_Poly_EXP/training/neural_ode_v2_1_full/best_moving_xy.pt \
  --output-dir Fusion_Poly_EXP/evaldata/v2_vs_v2_1
```

기본 산출물 7개:

- `manifest.json`: 모델 class/epoch/checkpoint/hash, dataset/hash, T2/dtype/device/batch/count,
  환경·실행 명령, 반복 측정 시간, tracking 조건·출처, artifact hash 및 완료/실패 상태.
- `prediction_summary.csv`: 기존 loss/RMSE와 XY mean/median/P95/max, batch NFE mean/P95/max,
  accepted/rejected steps, inference median time/throughput, failure/NaN/Inf.
- `prediction_samples.npz`: 공통 sample_id/scene/instance/sample token/실제 timestamp,
  source/history/target 및 `<model>__predicted_target_state`, `__used_prediction_delta_t_s`,
  signed error/yaw wrapping/XY error, 반복별 batch NFE/step/time 등. `allow_pickle=False`로 읽는다.
- `motion_group_summary.csv`: 공통 GT 기반 속력·가속/등속/감속·straight/turning·회전율 변화·actual Δt별
  지표와 sample count. 빈 구간은 count0/지표 빈 값이며 0 성능으로 채우지 않는다.
- `tracking_summary.csv`: 기존 공식 best-MOTA count와 공통 B0 threshold diagnostic을 별도 policy로 저장.
  Car/각 class/7class aggregate를 구분한다. AMOTA/AMOTP는 sweep metric으로 명시한다.
- `selected_cases.json`: V2가 두 baseline 모두보다 개선/악화한 상위 사례, 큰 운동 변화·Δt 차이,
  고정 seed 일반 사례. 개별 오차 차이 순위이며 유의성이나 전체 성능의 증거가 아니다.
- `README.md`: NPZ 필드/단위, 계산식, timing/운동 label/운영점 정의 및 재현 명령.

Moving은 기존 source speed≥0.5m/s다. Group threshold는 YAML에서 변경할 수 있으며 기본값은
acceleration0.5m/s², turn rate0.05rad/s, angular acceleration0.05rad/s²다.
GT speed/rate는 구간 secant이므로 가속도 group은 이 값들의 midpoint 시간 간격으로 차분한다.
Raw history/current/target과 actual timestamps를 보존하여 다른 기준으로 재분석할 수 있다.

Timing은 preload/indexing/metric/CPU output copy/I/O를 제외한 forward wall time이다.
첫 공통 batch warm-up 후 반복 pass의 시간 합계 median을 보고하며 CUDA는 전후 synchronize한다.
Analytic은 기존 CPU/NumPy 구현, ODE는 선택 device다. Physical ODE는 zero-residual NN의 forward
overhead도 포함하므로 새로 최적화한 물리 ODE kernel의 속도로 해석하지 않는다.
NFE는 **batch-level**이고 batch size 구성에 의존한다. 선택적으로 `--latency-samples 64`를 추가하면
고정 seed 공통 subset의 batch1 latency를 `single_object_latency.csv`와 NPZ raw 배열에 별도 저장한다.
오류가 발생하면 실패 sample을 제외하지 않고 manifest를 failed로 기록한 뒤 중단한다.

기존 tracking은 GT benchmark와 다른 posterior/High event 조건이다. Original High의 0.25s/event,
B1 all-class Actual Δt, V1 Car-only T3+variational Jacobian을 config/manifest에 구분한다.
V1 tracking checkpoint가 현재 선택된 prediction checkpoint와 같은지도 hash로 표시한다.
V2와 Physical CTRV ODE tracking은 대응 artifact가 없어 `not_available`이다.
Stage4의 B2 CT-CV 결과를 Physical CTRV ODE 결과로 오인하지 않는다.
Tracking runtime/FPS는 전체 class의 scene worker-time 합계이며 Car-only FPS가 아니다.
Devkit `eval_time`은 tracking runtime으로 사용하지 않는다. 공통 diagnostic Car threshold는 저장된
B0 기준 **0.4541223510042089**이고, 없는 diagnostic AMOTA/MOTA 등은 빈 값으로 남긴다.

One-step 범위에서 종료한다. Multi-horizon open-loop 및 ADE/FDE는 미구현이며 가상 GT를 만들지 않는다.

검증:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m unittest ctmot.training.test_evaldata ctmot.training.test_history_training \
  ctmot.training.test_training -v

python -m py_compile ctmot/training/extract_evaldata.py ctmot/training/test_evaldata.py
git diff --check
```

단위/회귀21개 및 5개 모델의 실제256쌍 CUDA export 검증을 수행했다.
`Fusion_Poly_EXP/training/evaldata_verified_20261215/`에 smoke 산출물과 재현 검증을 보관한다.
전체 validation은 실행하지 않았고 checkpoint/NPZ/model/Tracker/solver의 보존 해시를 확인했다.
정적 타입 검사는 mypy/pyright 및 설정 부재로 미실행이다.

## Task 3 · Neural ODE V2 tracking 검증

`ctmot.training.tracking_validation`으로 Vanilla High, V1 T3, V2 T3 + V1 fallback 세 실행을 비교한다.
Vanilla는 nominal 0.25초 High B0를 사용한다. V1/V2는 Car에만 CPU float64 per-track RKF45
T3(`rtol=1e-4`, `atol=1e-6`, max step 0.05초)와 같은 variational Jacobian 정책을 적용한다.
Keyframe은 3D detection 기준인 sample timestamp, mid는 가장 늦은 카메라 timestamp를 쓰며,
직전 이벤트의 state 시각에서 현재 query까지 실제 Δt를 계산한다. 기존 V1과 같이 keyframe에서만
`P⁻=F P Fᵀ+Q`를 적용하고 mid의 P는 유지한다. Q/R, correction, association, lifecycle은 기존 경로를 따른다.

V2와 V2.1은 keyframe에서 3D 초기화·보정 상태(U) 또는 보정 전 예측 상태(P)를 global 좌표로
저장한다. 버퍼가 가득 차고 U가 하나 이상 있으면 V2를 사용한다. 최근 세 상태 A, B, C 중
A→B의 XY 거리와 wrapped yaw 차이를 실제 Δt로 나눠 history 속력과 회전율을 구한다.
Mid에서는 버퍼를 그대로 사용한다. P가 버퍼 전체를 채우면 비우고 다음 3D 보정까지 빈 상태를
유지한다. 버퍼가 다시 찰 때까지 V1 T3를 사용한다. Solver 오류나 숫자 이상은 해당 scene 실패로 기록한다.
Preflight의 `--history-size` 기본값과 최솟값은 3이다. 크기를 바꾸면 V2 활성화에 필요한
keyframe 수와 초기화 조건이 바뀐다. 네트워크의 다섯 입력과 A→B 계산에는 최근 세 상태를 사용한다.
크기별로 별도의 출력 경로를 사용한다. `runtime.json`의 `history_buffer_resets`와
`v2_calls_<최근 세 상태>_<key|mid>`에서 초기화와 실제 호출 경로를 확인할 수 있다.

**학습과 추적 입력 차이.** 학습에서는 GT에서 A→B의 속력과 회전율을 만들고 세 번째 특성은 B→C
시간 간격을 사용했다. Task 3에서는 3D 보정 상태와 예측 상태를 쓰며, 세 번째 특성으로
A→B 시간 간격을 사용한다. 따라서 V1과 V2의 성능 차이를 history feature만의 효과로 해석할 수 없다.

**현재 V2.1 추적 비교 기준.** 별도 요청이 있을 때까지 history size 4와 epoch 29
(`Fusion_Poly_EXP/training/neural_ode_v2_1_full/best_moving_xy.pt`)를 사용한다.
V1 fallback은 epoch 36이며, 위의 RKF45 T3와 variational Jacobian 설정을 사용한다.
기준 결과는 `Fusion_Poly_EXP/evaldata/task3_v2_1_tracking_history4`에 있다.
V2.1을 실행할 때는 preflight에 `--history-size 4`와
`--v2-1-checkpoint Fusion_Poly_EXP/training/neural_ode_v2_1_full/best_moving_xy.pt`를 지정한다.
V2.1은 첫 heading 좌표계에서 학습한 가중치를 기존 global tracker state 경로에서 사용한다.
버전별 checkpoint와 해시는 각 실행 manifest에 남는다.
버퍼 크기 비교에서는 같은 checkpoint로 대상 모델만 실행하고, 공식 평가에 `evaluate --standalone`을
추가하면 다른 모델을 다시 추적할 필요가 없다.

저장소 루트의 conda `ctmot`에서 실행한다. 세 방법에 같은 worker 수를 사용한다. 아래는 전체 150 scene의
사용자 실행용 명령이다. 공개할 ZIP에는 tracking 원본이나 로그를 넣지 않는다.

```bash
conda activate ctmot
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(
set -e -o pipefail
run_dir=Fusion_Poly_EXP/evaldata/task3_v2_tracking_history3
mkdir -p "$run_dir/logs"

python -u -m ctmot.training.tracking_validation --output-dir "$run_dir" preflight \
  --dataroot ~/dataset/nuScenes/full_trainval \
  --stage4-config ctmot/stage4/config.yaml \
  --cache-dir ctmot/proto/outputs/stage4/inputs 2>&1 | tee -a "$run_dir/logs/preflight.log"

for model in vanilla_high neural_ode_v1 neural_ode_v2; do
  python -u -m ctmot.training.tracking_validation --output-dir "$run_dir" track \
    --model "$model" --workers 6 2>&1 | tee -a "$run_dir/logs/track_$model.log"
done

for model in vanilla_high neural_ode_v1 neural_ode_v2; do
  python -u -m ctmot.training.tracking_validation --output-dir "$run_dir" evaluate \
    --model "$model" 2>&1 | tee -a "$run_dir/logs/evaluate_$model.log"
done

python -u -m ctmot.training.tracking_validation --output-dir "$run_dir" collect
)
```

Preflight는 checkpoint SHA-256/epoch/class/입력 차원, 원본 High config와 검출 파일 해시, 공식 val의
150 scene·6,019 keyframe과 High cache의 5,869 mid 개수를 확인한다. 추적 시 각 scene cache 내용을
검증하고 세 모드가 동일한 key/mid 시각·순서를 소비했는지 비교한다. 검출이나 출력이 없는 keyframe도
빈 배열로 저장한다. 공식 평가는 세 전체 tracking 실행이 검증된 후 시작하며, devkit
`tracking_nips_2019`로 각 모델의 7개 클래스를 모두 계산한다. 다른 실행에서 클래스 지표를 가져오지 않는다.

`runs/<model>/` 아래에 `scenes/`, `results.json`, `runtime.json`, `evaluation/`이 생긴다. 같은 명령을
다시 실행하면 완료된 scene과 해당 실행에서 저장된 공식 class 결과를 사용한다. 코드를 바꾼 경우
새 실행 디렉터리를 사용한다. `collect`는 미완료 결과에 사유를 남기며, 세 공식 평가가 검증된 경우에만
`share/tracking_validation.zip`을 만든다. ZIP에는 `tracking_summary.csv`, `coverage.csv`, `manifest.json`과
세 모델의 공식 metrics JSON 2개씩이 들어간다. Car 행과 전체 7개 클래스 행은 별도이며, threshold는
클래스별 best-MOTA 값이다. Runtime/FPS는 전체 클래스의 이벤트 처리 시간 합계를 기준으로 하고,
검출 캐시 로딩 및 입력 복사는 제외한다.

소규모 실행에는 각 `track`에 `--scene scene-0099 --workers 1`을 추가하고 별도의 출력 폴더를 사용한다.
2026-12-18 smoke에서 세 모드 모두 39 keyframe과 38 mid를 처리했다. 해당 scene에서 V1은 이전 T3
출력과 일치했고 Vanilla는 원본의 ID를 재현했으며 최대 수치 차이는 약 4.18e-10이었다. V2 실행의
Car 예측 3,105건 중 실제 V2 호출은 1,314건이었다. 전체 tracking 및 공식 평가는 사용자 실행 단계다.
## NN-conditioned Analytic CTRA 학습

`--model nn_conditioned_ctra`는 기존 V2.1의 Car train 345,041쌍, val 66,589쌍을 사용한다.
V2.1과 동일한 첫 관측 heading 좌표계에서 학습하며, 예측 파일은 global 좌표계로 저장한다.
MLP(5 → 32 → 1, Tanh, float64)는 source의 speed/yaw rate와 과거 speed/yaw rate/Δt로
종방향 가속도 하나를 계산한다. Actual Δt 동안 가속도와 yaw rate를 고정한 CTRA 해석식으로 CTRV9를 전이한다.
해석식은 정지 부근에서 속도가 0을 지나가는 경우도 허용하므로, 감속 샘플의 signed longitudinal velocity를
검토할 때 이 조건을 고려한다.

Loss와 가중치는 V2.1과 동일하다. Yaw와 yaw rate 오차는 공통 지표에 포함되며 XY와 speed 오차로
MLP를 학습한다. 최초 검증에서 Physical CTRV와 0 가속도 모델을 같은 행에서 평가한다.
RKF45 호출과 step 수는 0이며, 연산 시간에 MLP와 해석식 비용이 포함된다.

저장소 루트에서 실행한다. 출력 디렉터리는 새 경로를 사용한다.

```bash
conda activate ctmot
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set -o pipefail

python -u -m ctmot.training.train \
  --model nn_conditioned_ctra --full-training \
  --train-data Fusion_Poly_EXP/training/nuscenes_gt_history_v2_1/train_pairs.npz \
  --val-data Fusion_Poly_EXP/training/nuscenes_gt_history_v2_1/val_pairs.npz \
  --output-dir Fusion_Poly_EXP/training/nn_conditioned_ctra_full \
  --device cuda --epochs 80 --patience 10 \
  --batch-size 64 --lr 0.003 --hidden-dim 32 --seed 42 \
  --loss-scales 1 1 1 0.1 0.1 \
  2>&1 | tee /tmp/ctmot_nn_conditioned_ctra_train.log
```

`metrics.json`, `epochs.csv`, `comparison.csv`, 학습 곡선 및 `final_predictions.npz`를 저장한다.
`best_loss.pt`, `best_xy.pt`, `best_moving_xy.pt`, `last.pt`를 각각 기록한다.
CPU에서 소규모 실행을 확인하려면 새 출력 경로를 지정하고 `--full-training`을 빼고
`--device cpu --epochs 2 --max-train-pairs 512 --max-val-pairs 256`을 사용한다.

# 저장된 Motion Prediction 비교 Viewer

`compare_trajectories.py`는 공통 평가 NPZ에 저장된 모델별 예측을 Open3D 한 화면에 누적해 그린다.
선택한 scene/instance의 첫 평가 sample부터 현재 step까지 노드와 같은 색상의 엣지를 표시한다.
각 예측은 매번 GT source에서 출발한 독립 one-step 결과다. 연결선은 시간순 발자취를 읽기 위한
시각화이며, 예측을 다음 입력으로 넘긴 open-loop rollout이나 적분된 중간 궤적이 아니다.
모델을 추론하거나 tracker를 실행하지 않는다. 기본 입력은
`Fusion_Poly_EXP/evaldata/unified_motion_20261215/`이고, metadata/센서 기본 경로는
`~/dataset/nuScenes/full_trainval`이다. 모든 상대 경로는 저장소 루트 기준이다.

## 실행

저장소 루트에서 `ctmot` 환경을 사용한다. 아래 단일 실행과 두 checkpoint 비교는 실제 GUI로 검증했다.

```bash
conda activate ctmot
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# 개선 사례: 같은 source에서 Actual / V1 / V2를 기본 표시한다.
python -m ctmot.viz.compare_trajectories \
  --eval-dir Fusion_Poly_EXP/evaldata/unified_motion_20261215 \
  --case v2_improves_both --index 0

# 누적 예시: 같은 scene-0637 객체의 9번째 step으로 바로 이동한다.
# 첫 step부터 9개의 예측 노드와 8개의 엣지를 복원한다.
python -m ctmot.viz.compare_trajectories \
  --sample-id f119b2c2d2964a96be2cd17f0089bc3c_b0888bc16784436889e4593ea5c49e15

# 두 checkpoint: 기존 V1 epoch36을 alias로 추가하고 V2 epoch29와 비교한다.
python -m ctmot.viz.compare_trajectories \
  --eval-dir Fusion_Poly_EXP/evaldata/unified_motion_20261215 \
  --case v2_improves_both --index 0 \
  --add-run v1_epoch36 Fusion_Poly_EXP/evaldata/unified_motion_20261215 neural_ode_v1 \
  --models neural_ode_v2 v1_epoch36

# 같은 model key를 다른 평가 폴더에서 추가: 실제 공통 ID/서로 다른 행 순서로 검증했다.
# 이 두 실제 export는 모두 V2 epoch29이다. 다른 V2 epoch 결과라고 해석하지 않는다.
python -m ctmot.viz.compare_trajectories \
  --sample-id f94e856487c74f568af47c1741da92dc_6ebd75e6eeec4fa2a1d54423e3a73375 \
  --add-run v2_subset Fusion_Poly_EXP/training/evaldata_verified_20261215 neural_ode_v2 \
  --models neural_ode_v2 v2_subset --no-context
```

다른 V2 checkpoint의 평가 export가 준비되면 `--add-run v2_new NEW_EVAL_DIR neural_ode_v2`처럼
경로와 별칭만 추가한다. `--add-run`은 여러 번 사용할 수 있다. 별칭은 기존 모델 이름을 포함해 중복할 수 없다.
V2.1 평가 export의 모델 키는 `neural_ode_v2_1`이며, 한 export에서 V2와 함께 평가했다면
`--models neural_ode_v2 neural_ode_v2_1`로 두 모델을 표시할 수 있다.
새 모델은 `model_names`에서 자동 발견한다. 표시 설정은
`config/compare_trajectories.yaml`의 `label/color/visible`만 사용한다. 미등록 키/alias에는 안정적인
해시 기반 색과 이름을 부여하므로 viewer 코드 수정이 필요 없다.

`--sample-id`와 `--case CATEGORY --index N`은 시작 sample을 선택하는 두 방식이다. Index는 **0부터**다.
카테고리 이름은 해당 폴더의 `selected_cases.json`에서 읽는다. 파일이 없거나 기본 카테고리가 비었으면
사용 가능한 사례 또는 NPZ 첫 행으로 시작한다. 기본 모델이 없는 파일도 발견된 모델로 동작한다.

## 조작

먼저 3D canvas를 클릭하면 키가 해당 canvas에 전달된다. 우측 상단에는 현재 target keyframe의
`CAM_FRONT` RGB가 표시되고, 아래 설정 패널은 스크롤할 수 있다.

| 키/조작 | 기능 |
|---|---|
| ← / → | 같은 scene/instance의 이전/다음 sample; 첫 sample부터 현재까지 궤적 재구성 |
| ↑ / ↓ | 선택된 case 카테고리의 이전/다음 항목 |
| 카테고리 메뉴 | 파일에 있는 다른 카테고리의 첫 사례 선택 |
| 1–9 | 화면 체크박스 순서의 모델 전체 궤적(노드·엣지) 표시 전환 |
| Tab | 한 모델만 표시하며 다음 모델로 전환 |
| A | 발견된 모델 모두 표시 (선택 모델 포함) |
| G / H | target GT / 실제 과거 GT 표시 전환 |
| C | 하늘색 source 차량 GT 박스·중심점 표시 전환 (ego가 아님) |
| B / E | GT·주변·현재 예측 박스 / target GT와 예측 노드 사이 오차 선분 전환 |
| P / N | source 시점 LiDAR / source 시점 주변 GT 박스 전환 |
| X / M | target의 ego XYZ 축 / `CAM_FRONT` RGB 표시 전환 |
| V | BEV / 자유 3D 시점 전환 |
| F | target GT 중심 확대 전환 (기본 반경 4m) |
| R | target GT 중심에서 현재까지 누적된 궤적 전체가 보이도록 시점 초기화 |
| S | canvas PNG와 sample/source/model/camera JSON 저장 |
| 마우스 드래그 / 휠 | target GT 기준 회전 / 확대·축소 (BEV·3D 모두 지원) |

기본 색: GT 흰색, 공통 source 청록색, Actual 파랑, V1 보라, V2 주황, Vanilla 빨강이다.
Vanilla/Physical ODE는 기본 OFF이고 체크박스로 선택할 수 있다.
하늘색 박스는 예측 출발 시각 `t0`의 **대상 차량 GT**다. Ego pose나 카메라 위치가 아니므로
ego axis로 바꾸지 않는다. `Source car GT (cyan)` 체크박스 또는 `C`로 숨긴다.
모델 예측은 실제 predicted XYZ 중심에 반지름 **0.13m 구형 노드**와 모델 색상의 엣지를 표시한다.
현재 step의 예측 bbox는 모델 색상으로 함께 표시한다. 과거 step은 노드·엣지만 남기고,
현재 결과가 N/A이면 과거 bbox를 대신 표시하지 않는다. `B`는 박스만, 모델 토글은 해당 모델의
현재 bbox와 전체 발자취를 함께 제어한다. Source→prediction 선과 과거 bbox는 그리지 않는다.
박스 엣지는 화면 기준 **4픽셀**로 trajectory 엣지보다 굵게 표시한다. BEV의 기존 선 재질이
두께를 무시하므로 기존 박스 corner/edge 계산을 재사용하고 화면상 두께만 mesh로 확장한다.
회전·줌 때 두께를 유지하며 bbox 중심선, 저장 상태와 오차 계산은 바꾸지 않는다.
현재 target GT 오차 선분은 기본 OFF다.
필요하면 `E`로 오차 선분을 별도로 켠다. GT→모델 노드 선은 실제 3D 중심을 연결하고,
표시되는 XY 오차는 global XY에서 별도로 계산한다. 흰색 GT의 heading·변위선은 유지한다.
Step 이동 시 target GT에 맞춰 카메라만 평행이동하며 기존 회전 방향과 줌은 보존한다.
첫 평가 sample의 source XYZ를 고정 원점으로 사용하므로 과거 노드의 좌표는 움직이지 않는다.
여기서 '첫 프레임'은 **선택 instance가 평가 NPZ에 처음 등장하는 source frame**이다.
원본 scene 첫 ego pose를 원점으로 삼거나 매 step의 ego 상대좌표계로 바꾸는 방식은 아니다.
축 방향은 nuScenes global과 같다. 주변 LiDAR는 현재 source 주변 반경으로 잘라 같은 고정 좌표계에 그린다.
Ego 축과 전방 RGB는 모두 target keyframe에 연결된 `CAM_FRONT` 촬영 기록을 사용한다.
Ego 축은 빨강 X(앞), 초록 Y(왼쪽), 파랑 Z(위)이고, 같은 고정 원점 좌표계로 변환해 그린다.
영상 제목에는 target GT와 실제 카메라 촬영 시각 사이의 차이를 ms로 표시한다.
전방 영상에는 현재 target GT 박스도 같은 초록색으로 표시한다. `G`와 `B`는 3D와 RGB의 박스에 함께 적용된다.
카메라 촬영 시각의 ego pose와 카메라 보정값으로 target keyframe의 GT 큐브를 투영한다.
두 시각 사이의 객체 운동 보정은 적용하지 않는다.
휠을 앞으로 굴리면 확대, 뒤로 굴리면 축소한다. BEV는 orthographic frustum 크기를,
3D는 GT와 카메라 사이 거리를 변경한다. 확대·축소가 좌표나 예측 오차를 변경하지 않는다.
모델별 실제 사용 Δt, XY 오차, wrapped yaw 오차와 source speed/yaw rate를 패널/콘솔에 표시한다.
목표 GT는 항상 공통 target timestamp이며, Vanilla의 저장된 nominal **0.5s**를 보정하지 않는다.

## 좌표와 데이터 대응

- `np.load(..., allow_pickle=False)`, `model_names`, global CTRV9 layout을 확인한다.
  순서는 `[x,y,z,w,l,h,speed,yaw,yaw_rate]`이고 nuScenes Box에는 `[w,l,h]`를 전달한다.
  Box의 로컬 +X가 length, +Y가 width이며 yaw는 global +Z 회전(rad)이다.
- 표시 변환은 `p_view = p_global - first_source_position`이다. 같은 instance의 모든 step에
  동일한 변환을 적용하며 global 축 방향은 유지한다. GT, prediction, LiDAR, 주변 박스도 이 변환을 공유한다.
  현재 GT를 따라 움직이는 것은 카메라다. 좌표를 벌리거나 오차를 배율로 늘리지 않는다.
- LiDAR는 기존 `SceneData.points_global()`을 재사용한다:
  `T_global_ego(lidar capture) @ T_ego_lidar` 후 공통 표시 변환을 적용한다.
  센서 extrinsic과 ego pose를 혼동하지 않는다. 배경은 source sample의 실제 관측/GT만 사용한다.
- 실제 과거 GT는 NPZ의 `history_state`가 표현하는 `t_-1` 위치 하나를 사용한다.
  위치가 저장되지 않은 `t_-2` 점을 추정하거나 중간 점을 생성하지 않는다.
- 다른 파일은 행 번호 대신 `sample_id`로 대응한다. 중복 ID는 모호한 실행으로 거부한다.
  누락 ID는 해당 alias만 **N/A**다. Scene/instance/source 및 target sample token, int64 μs 시각은 정확히 비교한다.
  Source/target GT/history state/context/actual Δt는 **rtol=0, atol=1e-8**로 비교한다.
  각 필드의 단위는 m, m/s, rad, rad/s, s다. Global 원점 크기에 따라 허용치를 늘리지 않는다.
- 상태 정의나 입력이 다르면 해당 alias를 겹쳐 그리지 않고 N/A 사유를 패널·콘솔에 알린다.
  모델 필수 필드/shape/finite/양의 bbox 크기/사용 Δt도 검증한다.
  저장 XY 오차는 그 실행의 원래 global target GT에서 다시 계산하며 `rtol=1e-9, atol=1e-8m`로 확인한다.
  화면의 비교 오차는 공통 기준 GT에서 계산한다. 허용치 내 GT 차이가 있으면 10nm 수준 차이가 있을 수 있다.
- 각 행은 새 source GT에서 시작하는 독립 예측이다. 누적 표시는 그 결과들을 시간순으로 연결한다.
  현재 step보다 뒤의 행은 그리지 않는다. 뒤로 이동하면 이후 노드·엣지는 제거하고,
  다시 앞으로 이동하거나 모델을 껐다 켜도 현재 prefix를 재구성해 중복 없이 복원한다.
  다른 scene/instance는 섞지 않는다. N/A/잘못된 입력/중간 row 누락 또는 비연속 sample 사이에는 엣지를 잇지 않는다.
  `draw_state_series()`는 timestamp 배열과 `(K,9)` 상태 배열을 받는다. 현재 GT는 K=1,
  예측 궤적은 모델별 현재까지 유효한 row 수를 전달한다. 모델의 used Δt와 비교 target 시각은 별도로 보존한다.
  시간 범위 선택은 비활성 상태이고 보간, 적분 내부 스텝, multi-horizon 추론은 포함하지 않는다.

## 캡처와 시점 복원

`--output-dir` 기본값은 `Fusion_Poly_EXP/visualization/motion_prediction_compare`다.
PNG는 3D canvas이며 JSON에 전체 sample ID/시각/오차, 모델 별칭·평가 폴더·키·checkpoint/epoch,
NPZ 해시, 표시 변환, layer/style, source context 설정과 **실제 view/projection/model matrix 및 frustum**을 저장한다.
누적 궤적의 원점 sample/시각, 포함한 sample ID, 모델별 유효 노드·엣지·target 시각·used Δt도 저장한다.
Screenshot 파일명은 timestamp를 포함해 기존 캡처를 덮어쓰지 않는다.

```bash
# S로 저장한 JSON 경로를 사용한다. alias/source/layer/camera도 복원한다.
python -m ctmot.viz.compare_trajectories \
  --restore-view Fusion_Poly_EXP/visualization/motion_prediction_compare_20261216/verified/scene-0637_1537296189900712_20261216_155526_069023.json
```

복원 시 입력 NPZ 해시를 확인하고 다른 base 평가 폴더로의 교체는 거부한다.
이전의 moving-source 원점 캡처는 카메라를 새 고정 좌표계로 변환해 물리적 시점을 유지한다.
nuScenes 데이터 경로는 `--dataroot`로 지정한다. `--no-context`는 NPZ만 사용하는 모드로,
LiDAR·주변 GT·ego 축·전방 RGB를 숨긴다.
Open3D 0.19/NVIDIA에서 Ortho의 `unlitLine`이 희미해지는 현상을 확인해 trajectory/일반선은
BEV에서 native LineSet 재질, 3D에서 기존 line 재질을 사용한다. 박스 엣지는 위의 4픽셀 mesh를 사용한다.
위치·box·오차 계산은 동일하다.
자동 GUI 검증은 마지막 창의 종료를 main-thread 큐로 예약해 tick 중 window iterator 무효화를 방지한다.

## 검증과 산출물

```bash
python -m unittest ctmot.viz.test_compare_trajectories -v
python -m py_compile ctmot/viz/prediction_data.py ctmot/viz/compare_trajectories.py

# 저장된 개선/악화/일반 사례의 수치 검증. 모델 추론 없음.
python -m ctmot.viz.compare_trajectories --validate-only \
  --output-dir Fusion_Poly_EXP/visualization/motion_prediction_compare_20261216

# 실제 GPU에서 키 callback, layer, 시점, 캡처/종료를 검증한다.
python -m ctmot.viz.compare_trajectories --smoke-test \
  --smoke-cases v2_improves_both v2_worsens_both fixed_seed_general \
  --output-dir Fusion_Poly_EXP/visualization/motion_prediction_compare_20261216/verified
```

2026-12-16 검증:

- 임시 fixture 단위 테스트 6개: 미등록 키, 동일 키 다른 alias, 행 순서 변경, 누락/중복 ID,
  상충 source, 잘못된 모델 필드/오차, case ID 대응 및 독립적인 w/l/yaw/좌표 검산 통과.
- 실제 66,589행 파일에서 개선/악화/일반의 **3개 행**을 읽고 5개 모델 끝점의 저장 오차와 global XY 재계산이 일치했다.
- scene-0637: actual Δt **0.550201s**, Vanilla **0.5s**, V2 XY **3.658819677976976m**.
- NVIDIA RTX5070Ti hardware OpenGL, Open3D0.19. 개선/악화/일반 PNG와 JSON을 생성하고 정상 종료(exit0)했다.
- source LiDAR/GT를 devkit과 독립 대조한 box155개에서 최대 좌표 차이 **6.786e-13m**,
  global→view→global 왕복 최대 **1.777e-15m**.
- 실제 capture JSON로 재실행한 camera view/projection matrix 차이 모두 **0**.
- V2 epoch29↔V1 epoch36 비교 GUI 및 동일 V2 key의 두 기존 export 대응 GUI를 확인했다.
  서로 다른 V2 epoch의 실제 export는 아직 없으며 그 구조는 작은 fixture의 alias 대응으로 검증했다.
- 현재 환경에 mypy/pyright/타입 검사 설정이 없어 정적 타입 검사는 미실행이다. `py_compile`은 문법 검사다.
- 기존 단일 모델 viewer, 학습 코드, evaluation 원본은 보존 해시로 확인한다.

최종 증거는 `Fusion_Poly_EXP/visualization/motion_prediction_compare_20261216/` 아래
`verified/`, `two_checkpoints/`, `same_model_other_run/`, `restored/`와 `coordinate_validation.json`에 있다.
처음 재현한 렌더링/종료 오류의 기록과 최종 성공 기록을 구분한다. 전체 재평가·tracking은 실행하지 않았다.

2026-12-16 후속 수정 검증은 `Fusion_Poly_EXP/visualization/motion_prediction_nodes_20261216/`에 저장한다.
단위 테스트는 prediction 노드의 실제 위치 유지·box/선 미생성 검증을 포함해 **7개**다.
`--smoke-test`는 source 토글, 실제 renderer의 BEV/3D 휠 확대·축소,
step 이동 시 GT 화면 중심·카메라 회전·줌 유지와 prediction 노드 전용 표시를 검증한다.

누적 궤적 수정 검증은 `Fusion_Poly_EXP/visualization/motion_prediction_trails_20261216/`에 저장한다.
추가 단위 검증은 시간순 prefix/뒤로 이동, 첫 원점 고정·좌표 왕복, alias의 누락·상충 결과와
비연속 keyframe에서 엣지 단절, 모델별 노드·엣지의 같은 색을 포함한다.
총 10개 단위 테스트를 통과했다.
실행 명령은 동일하며 `--smoke-test`로 실제 GPU에서 궤적 토글·고정 원점·GT 추종 카메라를 검증한다.

현재 prediction bbox 복원 및 박스 두께 검증은
`Fusion_Poly_EXP/visualization/motion_prediction_boxes_20261216/`에 저장한다.
단위 테스트는 **11개**이며 BEV/perspective에서 박스 엣지 4픽셀 두께와 투영 중심·depth 유지도 검증한다.

"""One-step, frozen-model common benchmark/export. Never runs a tracker or training."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
import time

import numpy as np
import torch
import yaml

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ctmot.models import NeuralCTRVDynamics
from ctmot.models.history_dynamics import (FIRST_HEADING_FRAME, HistoryConditionedCTRVDynamics,
                                          history_checkpoint_version)
from ctmot.solvers import RKF45
from ctmot.training.train import (STATE_LAYOUT, load_pairs, subset_pairs, predict_batch,
                                  physical_ctrv, transform_ctrv9)
from ctmot.training.evaluate_tolerance import accuracy, differences, distribution, efficiency, sync
from ctmot.training.reporting import write_json, write_csv

ROOT = Path(__file__).resolve().parents[2]
HISTORY_KINDS = {'neural_ode_v2': 'v2', 'neural_ode_v2_1': 'v2.1'}
KINDS = ('vanilla_ctrv', 'physical_ctrv', 'physical_ctrv_ode', 'neural_ode_v1', *HISTORY_KINDS)
SCALES = np.array([1., 1., 1., .1, .1])
TRACK_METRICS = ('amota', 'amotp', 'mota', 'ids', 'frag', 'fp', 'fn', 'recall', 'lgd')
CLASSES = ('bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck')


def resolve(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else ROOT/path).resolve()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    path = Path(path)
    return yaml.safe_load(path.read_text()) if path.suffix in ('.yaml', '.yml') else json.loads(path.read_text())


def common_data(path, dataroot, maximum, seed, expected):
    """Resolve exact sample tokens from (scene,timestamp), without loading annotation GT."""
    original = load_pairs(path, 'val')
    if len(original.initial) != expected or original.history_context is None:
        raise ValueError('Expected {} V2 history-valid validation pairs'.format(expected))
    if maximum is not None and not 1 <= maximum <= expected:
        raise ValueError('max-samples must be within the dataset')
    pairs, selected = subset_pairs(original, maximum, seed)
    indices = np.arange(expected, dtype=np.int64) if selected is None else np.array(selected, dtype=np.int64)
    fields = ('instance_tokens', 'initial_annotation_tokens', 'target_annotation_tokens',
              'previous_annotation_tokens', 'history_previous_annotation_tokens', 'history_state')
    with np.load(path, allow_pickle=False) as archive:
        if (archive['dataset'].item() != 'nuscenes' or archive['version'].item() != 'v1.0-trainval'
                or archive['source_kind'].item() != 'gt_causal_pretraining'):
            raise ValueError('Expected existing nuScenes GT causal pretraining dataset')
        audit = {k: archive[k][indices] for k in fields}
    if any(len(v) != len(pairs.initial) for v in audit.values()):
        raise ValueError('Audit row count mismatch')
    version = dataroot/'v1.0-trainval'
    scene_names = {s['token']: s['name'] for s in read(version/'scene.json')}
    samples = read(version/'sample.json')
    lookup = {}
    for sample in samples:
        key = (scene_names[sample['scene_token']], int(sample['timestamp']))
        if key in lookup:
            raise ValueError('Ambiguous scene/timestamp sample lookup')
        lookup[key] = sample
    source, target = [], []
    for scene, ts, tq in zip(pairs.scene_names, pairs.timestamps_us, pairs.query_timestamps_us):
        a, b = lookup[(str(scene), int(ts))], lookup[(str(scene), int(tq))]
        if a['next'] != b['token'] or b['prev'] != a['token']:
            raise ValueError('One-step targets must be actual consecutive samples')
        source.append(a['token']); target.append(b['token'])
    sample_ids = np.char.add(np.char.add(audit['initial_annotation_tokens'], '_'), audit['target_annotation_tokens'])
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError('Duplicate sample IDs')
    common = dict(sample_id=sample_ids, source_row=indices, scene_name=pairs.scene_names,
                  instance_token=audit['instance_tokens'], source_sample_token=np.array(source),
                  target_sample_token=np.array(target), source_timestamp_us=pairs.timestamps_us,
                  target_timestamp_us=pairs.query_timestamps_us,
                  actual_prediction_delta_t_s=(pairs.query_timestamps_us-pairs.timestamps_us)*1e-6,
                  source_state=pairs.initial, history_context=pairs.history_context,
                  history_state=audit['history_state'], history_state_timestamps_us=pairs.history_timestamps_us,
                  gt_target_state=pairs.target, moving=pairs.initial[:, 6] >= .5,
                  state_layout=np.array(STATE_LAYOUT), history_layout=np.array(['speed', 'yaw_rate', 'delta_t_s']))
    common.update({k: v for k, v in audit.items() if k not in ('instance_tokens', 'history_state')})
    return pairs, common


def edges(values):
    result = np.array([np.inf if v is None else v for v in values], dtype=float)
    if (len(result) < 2 or result[0] != 0 or not np.isposinf(result[-1])
            or not np.all(np.diff(result) > 0)):
        raise ValueError('Bin edges must strictly increase from 0 to null (+infinity)')
    return result


def motion_groups(common, config):
    """GT analysis labels only; no returned trend/target is fed into prediction."""
    for key in ('acceleration_threshold_m_s2', 'turn_rate_threshold_rad_s', 'yaw_acceleration_threshold_rad_s2'):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError('Motion thresholds must be finite and positive')
    initial, target, context = common['source_state'], common['gt_target_state'], common['history_context']
    actual = common['actual_prediction_delta_t_s']
    # Speed/rate labels are interval secants. Differences use their midpoint separation.
    span = .5*(context[:, 2]+actual)
    old_dt = np.diff(common['history_state_timestamps_us'], axis=1)[:, 0]*1e-6
    old_span = .5*(old_dt+context[:, 2])
    derived = dict(source_to_target_speed_delta_m_s=target[:, 6]-initial[:, 6],
                   source_to_target_yaw_rate_delta_rad_s=target[:, 8]-initial[:, 8],
                   gt_secant_acceleration_m_s2=(target[:, 6]-initial[:, 6])/span,
                   gt_secant_angular_acceleration_rad_s2=(target[:, 8]-initial[:, 8])/span,
                   past_secant_acceleration_m_s2=(initial[:, 6]-context[:, 0])/old_span,
                   past_secant_angular_acceleration_rad_s2=(initial[:, 8]-context[:, 1])/old_span)
    a, alpha = derived['gt_secant_acceleration_m_s2'], derived['gt_secant_angular_acceleration_rad_s2']
    limit = config['acceleration_threshold_m_s2']
    derived.update(acceleration_group=np.where(a > limit, 'accelerating', np.where(a < -limit, 'decelerating', 'constant_speed')),
                   turning_group=np.where(abs(target[:, 8]) >= config['turn_rate_threshold_rad_s'], 'turning', 'straight'),
                   yaw_rate_group=np.where(abs(alpha) > config['yaw_acceleration_threshold_rad_s2'], 'changing', 'constant'))
    masks = [('all', 'all', np.ones(len(initial), dtype=bool)),
             ('moving', 'moving', common['moving']), ('moving', 'stationary_slow', ~common['moving'])]
    for key, values in [('acceleration_group', ('accelerating', 'constant_speed', 'decelerating')),
                        ('turning_group', ('straight', 'turning')), ('yaw_rate_group', ('constant', 'changing'))]:
        masks.extend((key, value, derived[key] == value) for value in values)
    for group, values, field in [('speed_bin_m_s', initial[:, 6], 'speed_edges_m_s'),
                                  ('actual_delta_t_bin_s', actual, 'delta_t_edges_s')]:
        limits = edges(config[field])
        labels = np.empty(len(values), dtype='<U40')
        for low, high in zip(limits, limits[1:]):
            label = '[{:g},{:g})'.format(low, high)
            mask = (values >= low) & (values < high)
            labels[mask] = label
            masks.append((group, label, mask))
        derived[group] = labels
    return derived, masks


def make_model(spec, device):
    """Factory for existing implementations only. Add future kinds here after implementation."""
    kind = spec['kind']
    if kind not in KINDS:
        raise ValueError('Unsupported model kind (no new motion model implemented): '+kind)
    info = dict(kind=kind, dtype='float64', checkpoint=None, epoch=None,
                device='cpu' if kind in KINDS[:2] else str(device),
                context_policy='fixed source-time history' if kind in HISTORY_KINDS else 'history ignored',
                integration_frame=FIRST_HEADING_FRAME if kind == 'neural_ode_v2_1' else 'global_axes')
    if kind in KINDS[:2]:
        return None, info
    if kind == 'physical_ctrv_ode':
        model = NeuralCTRVDynamics()
        info['implementation'] = 'Existing zero-residual NeuralCTRVDynamics, a=alpha=0; includes its MLP forward overhead'
    else:
        if not spec.get('checkpoint'):
            raise ValueError('Specify a checkpoint for '+kind)
        checkpoint_path = resolve(spec['checkpoint'])
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        cls = HistoryConditionedCTRVDynamics if kind in HISTORY_KINDS else NeuralCTRVDynamics
        if checkpoint['model_class'] != cls.__name__:
            raise ValueError('Checkpoint model class does not match '+kind)
        version = history_checkpoint_version(checkpoint) if kind in HISTORY_KINDS else 'v1'
        if kind in HISTORY_KINDS and version != HISTORY_KINDS[kind]:
            raise ValueError(f'Checkpoint version {version} does not match {kind}')
        model = cls(hidden_dim=checkpoint['hidden_dim'])
        model.load_state_dict(checkpoint['model_state_dict'])
        info.update(checkpoint=str(checkpoint_path), checkpoint_sha256=sha256(checkpoint_path),
                    epoch=int(checkpoint['epoch']), model_class=checkpoint['model_class'], model_version=version,
                    training_conditions={k: checkpoint['config'].get(k) for k in
                        ('rtol', 'atol', 'train_count', 'val_count', 'batch_size', 'seed')})
    model.to(device).eval().requires_grad_(False)
    return model, info


def evaluate(spec, model, solver, initial, actual_dt, context, device, batch_size,
             nominal_dt, warmups, repeats, *, first_observed_pose=None):
    """Model-only synchronized wall time; exclude metrics, copies, indexing and file I/O."""
    kind = spec['kind']
    used_dt = np.full(len(actual_dt), nominal_dt) if kind == 'vanilla_ctrv' else actual_dt.copy()
    analytic = kind in KINDS[:2]
    x = initial if analytic else torch.as_tensor(initial, device=device, dtype=torch.float64)
    dt = used_dt if analytic else torch.as_tensor(used_dt, device=device, dtype=torch.float64)
    history = None if analytic else torch.as_tensor(context, device=device, dtype=torch.float64)
    anchor = None
    if kind == 'neural_ode_v2_1':
        if first_observed_pose is None:
            raise ValueError('neural_ode_v2_1 requires v2.1 validation NPZ with first_observed_pose')
        anchor = torch.as_tensor(first_observed_pose, device=device, dtype=torch.float64)
    active = torch.device('cpu') if analytic else device
    batches = [slice(i, min(i+batch_size, len(initial))) for i in range(0, len(initial), batch_size)]
    prediction = np.empty_like(initial)
    all_rows, totals, max_repeat_difference = [], [], 0.
    def forward(bx, bt, bh, pose):
        if analytic:
            return physical_ctrv(bx, bt), dict(nfev=0, accepted_steps=0, rejected_steps=0)
        if pose is not None:
            bx = transform_ctrv9(bx, pose)
        y, stats = predict_batch(model, solver, bx, bt, return_stats=True, history_context=bh,
                                 position_is_local=pose is not None)
        return (transform_ctrv9(y, pose, to_global=True) if pose is not None else y), stats
    with torch.no_grad():
        first = batches[0]
        try:
            for _ in range(warmups):
                forward(x[first], dt[first], None if history is None else history[first],
                        None if anchor is None else anchor[first])
            sync(active)
            for repeat in range(repeats):
                rows = []
                for b, section in enumerate(batches):
                    bx, bt = x[section], dt[section]
                    bh = None if history is None else history[section]
                    pose = None if anchor is None else anchor[section]
                    sync(active); started = time.perf_counter()
                    y, stats = forward(bx, bt, bh, pose)
                    sync(active); seconds = time.perf_counter()-started
                    values = y if analytic else y.cpu().numpy()
                    if not np.isfinite(values).all():
                        raise RuntimeError('NaN/Inf prediction: nan={} inf={}'.format(
                            int(np.isnan(values).sum()), int(np.isinf(values).sum())))
                    if repeat == 0:
                        prediction[section] = values
                    else:
                        max_repeat_difference = max(max_repeat_difference,
                            float(np.abs(values-prediction[section]).max()))
                    rows.append(dict(batch=b, count=section.stop-section.start, seconds=seconds, **stats))
                    if (b+1) % 250 == 0:
                        print('{} repeat {}: {}/{} batches'.format(spec['name'], repeat+1, b+1, len(batches)), flush=True)
                all_rows.append(rows); totals.append(sum(r['seconds'] for r in rows))
                print('{} repeat {}/{}: {:.3f}s'.format(spec['name'], repeat+1, repeats, totals[-1]), flush=True)
        except RuntimeError as error:
            raise RuntimeError('{} forward failed; no samples dropped: {}'.format(spec['name'], error)) from error
    stats = efficiency(all_rows[0])
    median = float(np.median(totals))
    timing = dict(inference_seconds=median, repeat_seconds=totals, repeats=repeats, warmup_batches=warmups,
                  throughput_pairs_s=len(initial)/median, repeat_prediction_max_abs_difference=max_repeat_difference)
    row = dict(nfe_mean_batch=stats['nfe']['mean'], nfe_p95_batch=stats['nfe']['p95'],
               nfe_max_batch=stats['nfe']['max'], accepted_steps=stats['accepted_steps'],
               rejected_steps=stats['rejected_steps'], rejection_ratio=stats['rejection_ratio'],
               inference_seconds=median, inference_min_seconds=min(totals), inference_max_seconds=max(totals),
               throughput_pairs_s=len(initial)/median, mean_batch_seconds=median/len(batches),
               solver_failures=0, nan_count=0, inf_count=0)
    arrays = {key: np.array([[r[key] for r in rows] for rows in all_rows])
              for key in ('nfev', 'accepted_steps', 'rejected_steps', 'seconds', 'count')}
    arrays['start_index'] = np.array([s.start for s in batches], dtype=np.int64)
    return prediction, used_dt, row, timing, arrays


def prediction_metrics(predicted, target, speed):
    if not len(target):
        return dict(sample_count=0, **{k: None for k in ('loss', 'xy_rmse_m', 'moving_car_xy_rmse_m',
            'stationary_car_xy_rmse_m', 'speed_rmse_m_s', 'yaw_rmse_rad', 'yaw_rate_rmse_rad_s',
            'xy_error_mean_m', 'xy_error_median_m', 'xy_error_p95_m', 'xy_error_max_m')})
    metrics = accuracy(predicted, target, speed, SCALES)
    xy = distribution(np.linalg.norm(predicted[:, :2]-target[:, :2], axis=1))
    row = {k: v for k, v in metrics.items() if not isinstance(v, dict) and k != 'count'}
    row.update(sample_count=len(target), xy_error_mean_m=xy['mean'], xy_error_median_m=xy['median'])
    return row


def finite_number(value):
    try:
        return float(value) if math.isfinite(float(value)) else None
    except (TypeError, ValueError):
        return None


def tracking_rows(sources, model_infos):
    """Read existing artifacts only; never instantiate the devkit evaluator/tracker."""
    rows, provenance = [], []
    for spec in sources:
        base = dict(tracking_variant=spec['name'], model_family=spec['model_family'],
                    conditions=spec['conditions'], relation_to_prediction_benchmark='related family, different GT/posterior and tracking conditions')
        record = dict(spec, files={})
        def load(path):
            p = resolve(path)
            record['files'][str(p)] = sha256(p)
            return read(p)
        directory = resolve(spec['evaluation_dir']) if spec.get('evaluation_dir') else None
        if directory is None or not (directory/'metrics_summary.json').is_file():
            for cls in ('overall_7class', *CLASSES):
                rows.append(dict(base, class_name=cls, policy='official', status='not_available',
                                 **{k: None for k in TRACK_METRICS}, tracking_seconds=None, keyframe_fps=None))
            record['status'] = 'not_available'; provenance.append(record); continue
        summary = load(directory/'metrics_summary.json')
        details = load(directory/'metrics_details.json') if (directory/'metrics_details.json').is_file() else {}
        proof = load(directory/'provenance.json') if (directory/'provenance.json').is_file() else {}
        thresholds = {}
        for cls, values in details.items():
            mota = np.array([np.nan if finite_number(x) is None else float(x) for x in values['mota']])
            thresholds[cls] = finite_number(values['confidence'][int(np.nanargmax(mota))]) if np.isfinite(mota).any() else None
        runtime = load(spec['runtime']) if spec.get('runtime') and resolve(spec['runtime']).is_file() else {}
        seconds = runtime.get('tracking_seconds', runtime.get('tracking_cpu_wall_sum_s'))
        runtime_fields = dict(tracking_seconds=seconds, keyframe_fps=runtime.get('keyframe_fps'),
                              event_fps=runtime.get('event_fps'), runtime_scope='all-class sum scene worker wall time; not per-class or prediction-only',
                              runtime_note=runtime.get('note', 'Includes original tracking and timing I/O; preprocessing excluded'))
        if spec.get('rollout_manifest') and resolve(spec['rollout_manifest']).is_file():
            rollout = load(spec['rollout_manifest'])
            record['tracking_checkpoint_sha256'] = rollout.get('checkpoint_sha256')
            family = [m for m in model_infos.values() if m['kind'] == spec['model_family']]
            record['matches_current_prediction_checkpoint'] = any(
                m.get('checkpoint_sha256') == rollout.get('checkpoint_sha256') for m in family)
            base.update(tracking_checkpoint_sha256=record['tracking_checkpoint_sha256'],
                        matches_current_prediction_checkpoint=record['matches_current_prediction_checkpoint'])
        record.update(status='available', official_evaluation_provenance=proof, best_mota_thresholds=thresholds)
        for cls in ('overall_7class', *CLASSES):
            values = {k: finite_number(summary.get(k) if cls == 'overall_7class' else
                       summary.get('label_metrics', {}).get(k, {}).get(cls)) for k in TRACK_METRICS}
            available = any(v is not None for v in values.values())
            if cls == 'overall_7class' and set(summary.get('label_metrics', {}).get('amota', {})) != set(CLASSES):
                values, available = {k: None for k in TRACK_METRICS}, False
            rows.append(dict(base, class_name=cls, policy='official', status='available' if available else 'not_available',
                score_threshold=thresholds.get(cls), score_thresholds_json=json.dumps(thresholds) if cls == 'overall_7class' else '',
                operating_point='AMOTA/AMOTP: threshold sweep; other metrics: own class best-MOTA',
                **values, **runtime_fields))
        if spec.get('diagnostic') and resolve(spec['diagnostic']).is_file():
            diagnostic = load(spec['diagnostic']); key = spec['diagnostic_key']
            valid = (proof.get('result_sha256') is not None and
                     diagnostic['inputs']['source_sha256'].get(key) == proof['result_sha256'])
            if not valid:
                raise ValueError('Saved common-threshold diagnostic does not match tracking results: '+spec['name'])
            rows.append(dict(base, class_name='car', policy='diagnostic_common_b0', status='partial_available',
                score_threshold=diagnostic['threshold'], **{k: None for k in TRACK_METRICS}))
            # Keep the same metric columns; absent AMOTA/MOTA/recall remain empty.
            rows[-1].update(diagnostic['totals'][key])
        if spec.get('scene_diagnostic') and resolve(spec['scene_diagnostic']).is_file():
            scene_rows = [r for r in load(spec['scene_diagnostic']) if r['class_name'] == 'car' and r['policy'] == 'common_b0']
            thresholds_saved = {float(r['threshold']) for r in scene_rows}
            if len(scene_rows) != 150 or len(thresholds_saved) != 1:
                raise ValueError('Expected complete saved 150-scene common-threshold Car diagnostic')
            counts = {key: sum(r[field] for r in scene_rows) for key, field in dict(
                ids='num_switches', frag='num_fragmentations', fp='num_false_positives', fn='num_misses').items()}
            rows.append(dict(base, class_name='car', policy='diagnostic_common_b0', status='partial_available',
                score_threshold=next(iter(thresholds_saved)), **{k: None for k in TRACK_METRICS}))
            rows[-1].update(counts)
        provenance.append(record)
    return rows, provenance


def select_cases(common, errors, seed, count):
    """Small balanced diagnostic selection, not a representative performance estimate."""
    groups = {}
    for kind, version in HISTORY_KINDS.items():
        if all(k in errors for k in (kind, 'neural_ode_v1', 'physical_ctrv')):
            candidate, v1, physical = (errors[k] for k in (kind, 'neural_ode_v1', 'physical_ctrv'))
            improvement = np.minimum(v1-candidate, physical-candidate)
            worsening = candidate-np.maximum(v1, physical)
            prefix = version.replace('.', '_')
            groups[prefix+'_improves_both'] = [int(i) for i in np.argsort(-improvement, kind='stable') if improvement[i] > 0][:count]
            groups[prefix+'_worsens_both'] = [int(i) for i in np.argsort(-worsening, kind='stable') if worsening[i] > 0][:count]
    for key, values in [('large_acceleration_or_deceleration', common['gt_secant_acceleration_m_s2']),
                        ('large_yaw_rate_change', common['gt_secant_angular_acceleration_rad_s2']),
                        ('large_actual_nominal_dt_difference', common['actual_nominal_delta_t_difference_s'])]:
        groups[key] = np.argsort(-np.abs(values), kind='stable')[:count].tolist()
    groups['fixed_seed_general'] = np.sort(np.random.default_rng(seed).choice(len(common['sample_id']),
                                            min(count, len(common['sample_id'])), replace=False)).tolist()
    return dict(seed=seed, per_category=count, policy='Rank individual XY error; both-improved/worsened require comparison to V1 AND Physical. GT trends are analysis-only.',
        cases={name: [dict(sample_id=str(common['sample_id'][i]), sample_index=i, source_row=int(common['source_row'][i]),
            scene_name=str(common['scene_name'][i]), instance_token=str(common['instance_token'][i]),
            source_timestamp_us=int(common['source_timestamp_us'][i]), target_timestamp_us=int(common['target_timestamp_us'][i]),
            xy_error_m={m: float(e[i]) for m, e in errors.items()}) for i in indices] for name, indices in groups.items()})


def write_readme(output, manifest):
    lines = ['# 공통 one-step motion prediction 평가 데이터', '',
        '- 평가 행 수: {} / 원본 {}. 전체 평가 여부: {}.'.format(manifest['dataset']['evaluated_count'],
            manifest['dataset']['source_count'], manifest['dataset']['full_evaluation']),
        '- GT global CTRV9: [x,y,z,w,l,h,speed,yaw,yaw_rate], 단위 m/m·s⁻¹/rad/rad·s⁻¹.',
        '- 모든 모델의 source/target/행 순서가 같다. sample_id는 source/target annotation token 쌍이다.',
        '- Vanilla CTRV nominal Δt={}s; Actual 모델은 저장된 정수 μs 차이를 초로 변환한다.'.format(manifest['nominal_delta_t_s']),
        '- High tracking의 nominal0.25s/event와 GT keyframe0.5s benchmark는 구분한다.',
        '- Physical analytic은 기존 CTRV의 |yaw_rate|<0.001 직선 근사를 포함한다. Physical ODE는 기존 zero-residual 모델이며 NN forward 비용도 포함한다.',
        '- Neural ODE와 Physical ODE는 공통 tolerance와 float64를 사용한다.',
        '- V2와 V2.1의 history context는 적분 구간 동안 고정된다. V2.1은 첫 heading 좌표계에서 적분하고 global로 복원한다.',
        '- Loss = mean(([dx,dy,dv,wrapped_dyaw,domega]/[1,1,1,.1,.1])**2): 각 normalized error를 제곱한 후 5개 성분과 sample에 대해 평균한다.',
        '- XY RMSE=sqrt(mean(dx²+dy²)). Moving은 source speed≥0.5m/s, slow는 <0.5m/s.',
        '- Signed error=prediction−GT. Yaw만 atan2(sin(error),cos(error))로 wrap한다.',
        '- V1/V2 학습 데이터 범위와 training tolerance가 다르므로 architecture-only ablation이 아니다.',
        '', '## 저장 schema', '',
        '- prediction_summary.csv: 모델별 동일 행 prediction 지표와 forward efficiency.',
        '- prediction_samples.npz: pickle 없이 np.load로 연다. common field와 `<model>__...` field로 구성한다.',
        '- Common: sample_id, source_row, scene_name, instance_token, source/target_sample_token, source/target_timestamp_us,',
        '  actual_prediction_delta_t_s, source_state, history_context, history_state, history_state_timestamps_us, gt_target_state, moving, state_layout, annotation tokens.',
        '- 각 모델: used_prediction_delta_t_s, predicted_target_state, error_state(N,9; yaw wrapped), xy_error_m,',
        '  speed_error_m_s, wrapped_yaw_error_rad, yaw_rate_error_rad_s, batch_nfev/accepted_steps/rejected_steps/seconds/count(repeats,batches), batch_start_index.',
        '- Batch NFE는 batch 전체 최대 적분 오차에 따른 RHS 호출 수다. 개별 객체 NFE로 해석하지 않는다.',
        '- motion_group_summary.csv: 공통 GT 기반 mask와 sample_count. 빈 구간은 0개, 지표는 빈 값이다.',
        '- 운동 label: GT source/target speed와 yaw_rate는 구간 평균 secant이다. acceleration은 이 secant들의 midpoint 간격',
        '  0.5*(history_delta_t+prediction_delta_t)로 차분한다. 정확한 순간 가속도 정답이 아니다.',
        '- 가속/등속/감속, straight/turning, constant/changing yaw rate threshold와 speed/Δt bin 경계는 manifest에 저장된다.',
        '- past/GT secant acceleration, speed/yaw-rate 변화량도 NPZ에 저장한다. 미래 GT trend는 분석 label에만 쓰며 모델 입력에는 전달하지 않는다.',
        '- selected_cases.json: 양쪽 baseline 대비 개선/악화, 큰 운동 변화, 큰 Δt 차이, 고정 seed 일반 사례. 전체 통계를 대체하지 않는다.',
        '- tracking_summary.csv: 기존 official artifact만 읽는다. Car 및 7개 class/전체 aggregate를 구분한다.',
        '  AMOTA/AMOTP는 threshold sweep, IDS/FP/FN/Frag/MOTA 등은 class별 own best-MOTA operating point다.',
        '  diagnostic_common_b0는 저장된 공통 threshold count만 제공하며, 없는 AMOTA/MOTA 등은 빈 값이다.',
        '  없는 V2/Physical CTRV ODE tracking은 not_available이며 수치를 0으로 채우지 않는다.',
        '- Tracking runtime/FPS는 전체 class의 sum(scene worker wall time)이다. Car 행에도 동일 runtime_scope를 표시하며 Car-only FPS가 아니다.',
        '  Devkit eval_time을 tracking 시간으로 사용하지 않는다. V1 tracking T3와 prediction T2의 차이 및 checkpoint 연결은 manifest에 기록한다.',
        '', '## 시간 측정과 한계', '',
        '- 첫 공통 batch warm-up 후 반복 측정. CUDA는 forward 전후 synchronize한다. 전체 forward 시간은 반복별 합계의 median이다.',
        '- Input preload/indexing, metric 계산, output copy/파일 저장은 timing에서 제외한다. Analytic 모델은 기존 CPU/NumPy 구현, ODE는 선택한 device다.',
        '- Accepted/rejected/NFE는 첫 measured repeat의 전체 pass 기준이며 시간 반복 횟수를 곱하지 않는다. raw 반복 통계는 NPZ에 보존한다.',
        '- Inference 도중 오류/NaN/Inf면 해당 모델을 실패로 기록하고 중단한다. 실패 sample을 제거하여 유리한 평균을 만들지 않는다.',
        '- Multi-horizon/open-loop ADE/FDE는 이번 one-step exporter에 포함하지 않는다. 가상 GT나 trajectory-level 수치를 생성하지 않는다.',
        '- 새 모델은 factory에 기존 predictor adapter를 등록하고 config에 name/kind/checkpoint를 추가한다. 미구현 CTRA는 현재 지원 모델로 표시하지 않는다.',
        '- 선택한 checkpoint/config/NPZ는 읽기 전용이며 training/tracking을 실행하지 않는다.',
        '- Config의 상대 경로는 저장소 루트 기준이다. YAML/JSON을 지원한다. CLI --models와 --v1/--v2-checkpoint로 선택/교체한다.',
        '', '## 실행 명령', '', '```bash', manifest['command'], '```', '',
        '```python', 'import numpy as np', 'd = np.load("prediction_samples.npz", allow_pickle=False)',
        'ids = d["sample_id"]',
        f'prediction = d["{next(iter(manifest["models"]))}__predicted_target_state"]',
        'gt = d["gt_target_state"]', '```', '']
    (output/'README.md').write_text('\n'.join(lines))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('evaldata_config.yaml'))
    parser.add_argument('--data', type=Path, default=Path('Fusion_Poly_EXP/training/nuscenes_gt_history_v2/val_pairs.npz'))
    parser.add_argument('--dataroot', type=Path, default=Path.home()/'dataset/nuScenes/full_trainval')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--models', nargs='+', help='Configured model names; default models are set by the config')
    parser.add_argument('--v1-checkpoint', type=Path)
    parser.add_argument('--v2-checkpoint', type=Path)
    parser.add_argument('--v2-1-checkpoint', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--expected-pairs', type=int, default=66589)
    parser.add_argument('--max-samples', type=int, help='Seeded subset only for validation/smoke test')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--nominal-delta-t-s', type=float, default=.5)
    parser.add_argument('--rtol', type=float, default=1e-5)
    parser.add_argument('--atol', type=float, default=1e-7)
    parser.add_argument('--max-step-s', type=float, default=.05)
    parser.add_argument('--warmup-batches', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--cases-per-category', type=int, default=3)
    parser.add_argument('--latency-samples', type=int, default=0, help='Optional common seeded subset, batch1; extra CSV')
    return parser


def main():
    args = build_parser().parse_args()
    for key in ('batch_size', 'expected_pairs', 'repeats', 'cases_per_category'):
        if getattr(args, key) < 1:
            raise ValueError(key+' must be positive')
    if min(args.seed, args.latency_samples, args.warmup_batches) < 0:
        raise ValueError('Seed/latency count/warmup must be nonnegative')
    if not math.isfinite(args.nominal_delta_t_s) or args.nominal_delta_t_s <= 0:
        raise ValueError('Nominal dt must be positive and finite')
    out = resolve(args.output_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Output must be new/empty; existing artifacts are preserved')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; use --device cpu explicitly')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.manual_seed(args.seed); torch.use_deterministic_algorithms(True)
    config_path = resolve(args.config); config = read(config_path)
    specs = config['models']
    names = [s['name'] for s in specs]
    if len(set(names)) != len(names) or any(not re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_]*', n) for n in names):
        raise ValueError('Model names must be unique safe array prefixes')
    if args.models and (len(set(args.models)) != len(args.models) or not set(args.models).issubset(names)):
        raise ValueError('Unknown/duplicate configured model names')
    overrides = {'neural_ode_v1': args.v1_checkpoint, 'neural_ode_v2': args.v2_checkpoint,
                 'neural_ode_v2_1': args.v2_1_checkpoint}
    specs = [s.copy() for s in specs if (s['name'] in args.models if args.models is not None else
            s.get('enabled_by_default', True) or overrides.get(s['kind']) is not None)]
    if not specs:
        raise ValueError('At least one model is required')
    for spec in specs:
        override = overrides.get(spec['kind'])
        if override is not None:
            spec['checkpoint'] = str(override)
    data = resolve(args.data); dataroot = resolve(args.dataroot)
    print('Loading common validation rows and exact sample metadata', flush=True)
    pairs, common = common_data(data, dataroot, args.max_samples, args.seed, args.expected_pairs)
    if any(s['kind'] == 'neural_ode_v2_1' for s in specs):
        if pairs.first_observed_pose is None:
            raise ValueError('neural_ode_v2_1 requires v2.1 validation NPZ with first_observed_pose')
        common['first_observed_pose'] = pairs.first_observed_pose
    derived, masks = motion_groups(common, config['motion_groups']); common.update(derived)
    common['actual_nominal_delta_t_difference_s'] = common['actual_prediction_delta_t_s']-args.nominal_delta_t_s
    common['model_names'] = np.array([s['name'] for s in specs])
    solver = RKF45(args.rtol, args.atol, args.max_step_s)
    input_paths = [data, config_path, dataroot/'v1.0-trainval/scene.json', dataroot/'v1.0-trainval/sample.json']
    manifest = dict(schema_version=1, status='running', command=shlex.join([sys.executable]+sys.argv),
        dataset=dict(path=str(data), sha256=sha256(data), source_count=args.expected_pairs,
                     name='nuscenes', version='v1.0-trainval',
                     evaluated_count=len(pairs.initial), full_evaluation=len(pairs.initial) == args.expected_pairs,
                     ordering='original NPZ order; optional seeded choice sorted by source row',
                     coordinate_frame='global', state_layout=STATE_LAYOUT, split='official nuScenes val', object_class='car',
                     state_source=pairs.state_source, history_layout=['speed_m_s', 'yaw_rate_rad_s', 'delta_t_s']),
        nominal_delta_t_s=args.nominal_delta_t_s, seed=args.seed, loss_scales=SCALES.tolist(), moving_speed_threshold_m_s=.5,
        motion_groups=config['motion_groups'], models={}, failures=[],
        case_selection_model_names_by_kind={s['kind']: s['name'] for s in reversed(specs)},
        precision='float64', torch_version=str(torch.__version__), numpy_version=np.__version__,
        cuda_version=torch.version.cuda, device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        multi_horizon='not_implemented; one-step only, no ADE/FDE',
        input_sha256={str(p): sha256(p) for p in input_paths},
        source_sha256={str(p): sha256(p) for p in [Path(__file__), Path(__file__).with_name('train.py'),
            Path(__file__).with_name('reporting.py'), Path(__file__).with_name('evaluate_tolerance.py'),
            ROOT/'ctmot/models/dynamics.py', ROOT/'ctmot/models/history_dynamics.py', ROOT/'ctmot/solvers/rkf45.py',
            ROOT/'motion_module/motion_model.py']})
    out.mkdir(parents=True, exist_ok=True); write_json(out/'manifest.json', manifest)
    summaries, grouped, errors, latency = [], [], {}, []
    latency_idx = np.sort(np.random.default_rng(args.seed+1).choice(len(pairs.initial),
                            min(args.latency_samples, len(pairs.initial)), replace=False))
    if len(latency_idx):
        common['latency_source_indices'] = latency_idx
    try:
        for spec in specs:
            name = spec['name']; model, info = make_model(spec, device)
            info.update(batch_size=args.batch_size, sample_count=len(pairs.initial),
                        tolerance=None if model is None else dict(rtol=solver.rtol, atol=solver.atol, max_step_s=solver.max_step_s),
                        delta_t_policy='nominal' if spec['kind'] == 'vanilla_ctrv' else 'actual',
                        status='running')
            manifest['models'][name] = info; write_json(out/'manifest.json', manifest)
            prediction, used, computational, timing, batches = evaluate(spec, model, solver,
                pairs.initial, common['actual_prediction_delta_t_s'], pairs.history_context, device,
                args.batch_size, args.nominal_delta_t_s, args.warmup_batches, args.repeats,
                first_observed_pose=pairs.first_observed_pose)
            metric = prediction_metrics(prediction, pairs.target, pairs.initial[:, 6])
            summaries.append(dict(model=name, kind=spec['kind'], model_version=info.get('model_version'),
                                  integration_frame=info['integration_frame'], epoch=info['epoch'], dtype='float64',
                                  device=info['device'], batch_size=args.batch_size, **metric, **computational))
            error = differences(prediction, pairs.target); xy = np.linalg.norm(error[:, :2], axis=1)
            common.update({name+'__'+k: v for k, v in dict(predicted_target_state=prediction,
                used_prediction_delta_t_s=used, error_state=error, xy_error_m=xy,
                speed_error_m_s=error[:, 6], wrapped_yaw_error_rad=error[:, 7], yaw_rate_error_rad_s=error[:, 8]).items()})
            common.update({name+'__batch_'+k: v for k, v in batches.items()})
            # Selection uses model kinds; aliases remain independent array prefixes.
            errors.setdefault(spec['kind'], xy)
            for group, label, mask in masks:
                grouped.append(dict(model=name, group=group, label=label,
                    **prediction_metrics(prediction[mask], pairs.target[mask], pairs.initial[mask, 6])))
            info.update(status='complete', timing=timing, numerical_health=dict(solver_failures=0, nan_count=0, inf_count=0))
            if len(latency_idx):
                _, _, cost, timing1, raw_latency = evaluate(spec, model, solver, pairs.initial[latency_idx],
                    common['actual_prediction_delta_t_s'][latency_idx], pairs.history_context[latency_idx],
                    device, 1, args.nominal_delta_t_s, args.warmup_batches, args.repeats,
                    first_observed_pose=None if pairs.first_observed_pose is None else pairs.first_observed_pose[latency_idx])
                latency.append(dict(model=name, sample_count=len(latency_idx), batch_size=1, **cost))
                common.update({name+'__latency_batch_'+k: v for k, v in raw_latency.items()})
                info['single_object_latency'] = timing1
            write_json(out/'manifest.json', manifest)
            write_csv(out/'prediction_summary.csv', summaries)
            del model
        tracking, proofs = tracking_rows(config.get('tracking_sources', []), manifest['models'])
        manifest['tracking_sources'] = proofs
        write_csv(out/'tracking_summary.csv', tracking or [dict(tracking_variant='unconfigured', status='not_available')])
        write_csv(out/'motion_group_summary.csv', grouped)
        write_json(out/'selected_cases.json', select_cases(common, errors, args.seed, args.cases_per_category))
        np.savez_compressed(out/'prediction_samples.npz', **common)
        if latency:
            write_csv(out/'single_object_latency.csv', latency)
        for path, expected in manifest['input_sha256'].items():
            if sha256(path) != expected:
                raise RuntimeError('Evaluation input changed during run: '+path)
        for info in manifest['models'].values():
            if info['checkpoint'] and sha256(info['checkpoint']) != info['checkpoint_sha256']:
                raise RuntimeError('Checkpoint changed during evaluation')
        manifest['status'] = 'complete'
        write_readme(out, manifest)
        manifest['artifacts'] = {p.name: dict(bytes=p.stat().st_size, sha256=sha256(p))
                                  for p in sorted(out.iterdir()) if p.name != 'manifest.json'}
        write_json(out/'manifest.json', manifest)
    except Exception as error:
        manifest['status'] = 'failed'
        manifest['failures'].append(dict(error=repr(error), model=locals().get('name'),
            policy='Stopped without dropping failed samples; incomplete artifacts are not complete evaluation results'))
        if locals().get('name') in manifest['models'] and manifest['models'][name]['status'] == 'running':
            manifest['models'][name]['status'] = 'failed'
        write_json(out/'manifest.json', manifest)
        raise
    print('Saved {} | {} common pairs'.format(out, len(pairs.initial)), flush=True)


if __name__ == '__main__':
    main()

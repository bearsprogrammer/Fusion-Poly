"""Prediction diagnostics and artifacts; these never enter the training loss."""
import csv
import json
from pathlib import Path

import numpy as np

STATE_NAMES = ['x', 'y', 'z', 'w', 'l', 'h', 'speed', 'yaw', 'yaw_rate']
LOSS_INDICES = [0, 1, 6, 7, 8]
SPEED_BINS = [(0., .5, '0-0.5'), (.5, 2., '0.5-2'), (2., 5., '2-5'),
              (5., 10., '5-10'), (10., 20., '10-20'), (20., np.inf, '20+')]


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class Diagnostics:
    def __init__(self, scales):
        self.scales = np.asarray(scales, dtype=float)
        self.squared = np.zeros(9)
        self.count = 0
        self.groups = {name: {'count': 0, 'squared': np.zeros(9)}
                       for name in ['moving', 'stationary'] + [b[2] for b in SPEED_BINS]}
        self.nfe = self.accepted = self.rejected = self.batches = 0
        self.gradient_norms = []
        self.batch_nfe = []

    def add(self, errors, initial_speed, stats, gradient_norm=None):
        sq = np.square(errors)
        self.squared += sq.sum(0)
        self.count += len(sq)
        speed = np.asarray(initial_speed)
        masks = {'moving': speed >= .5, 'stationary': speed < .5}
        masks.update({name: (speed >= low) & (speed < high) for low, high, name in SPEED_BINS})
        for name, mask in masks.items():
            self.groups[name]['count'] += int(mask.sum())
            self.groups[name]['squared'] += sq[mask].sum(0)
        self.nfe += stats['nfev']
        self.batch_nfe.append(stats['nfev'])
        self.accepted += stats['accepted_steps']
        self.rejected += stats['rejected_steps']
        self.batches += 1
        if gradient_norm is not None:
            self.gradient_norms.append(float(gradient_norm))

    def finish(self):
        def summarize(count, squared):
            if not count:
                return {'count': 0, 'loss': None, 'xy_rmse_m': None,
                        'speed_rmse_m_s': None, 'yaw_rmse_rad': None, 'yaw_rate_rmse_rad_s': None}
            mse = squared / count
            return {'count': count, 'loss': float(np.mean(mse[LOSS_INDICES] / self.scales**2)),
                    'xy_rmse_m': float(np.sqrt(mse[:2].sum())),
                    'speed_rmse_m_s': float(np.sqrt(mse[6])), 'yaw_rmse_rad': float(np.sqrt(mse[7])),
                    'yaw_rate_rmse_rad_s': float(np.sqrt(mse[8]))}
        result = summarize(self.count, self.squared)
        result['states'] = {}
        for i, name in enumerate(STATE_NAMES):
            mse = float(self.squared[i] / self.count)
            loss_index = LOSS_INDICES.index(i) if i in LOSS_INDICES else None
            normalized = float(mse / self.scales[loss_index]**2) if loss_index is not None else None
            result['states'][name] = {'mse': mse, 'rmse': float(np.sqrt(mse)),
                                     'normalized_mse': normalized,
                                     'total_loss_contribution': normalized / 5 if normalized is not None else 0.}
        result['moving'] = summarize(**self.groups['moving'])
        result['stationary'] = summarize(**self.groups['stationary'])
        result['speed_bins'] = {name: summarize(**self.groups[name]) for _, _, name in SPEED_BINS}
        result['moving_car_xy_rmse_m'] = result['moving']['xy_rmse_m']
        result['stationary_car_xy_rmse_m'] = result['stationary']['xy_rmse_m']
        result['solver'] = {'forward_nfe': self.nfe, 'batches': self.batches,
                            'forward_nfe_per_batch': self.nfe / self.batches,
                            'forward_nfe_p95_per_batch': float(np.percentile(self.batch_nfe, 95)),
                            'forward_nfe_max_per_batch': int(max(self.batch_nfe)),
                            'accepted_steps': self.accepted, 'rejected_steps': self.rejected}
        norms = self.gradient_norms
        result['gradient'] = {'preclip_norm_mean': float(np.mean(norms)) if norms else None,
                              'preclip_norm_max': max(norms) if norms else None,
                              'clipped_batches': sum(g > 10 for g in norms),
                              'measured_batches': len(norms)}
        return result


class EarlyStopping:
    """Strict validation-loss improvement; epoch-zero is part of the reference."""
    def __init__(self, initial_loss, patience):
        self.best = initial_loss
        self.patience = patience
        self.bad_epochs = 0

    def update(self, loss):
        if loss < self.best:
            self.best, self.bad_epochs = loss, 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def epoch_csv_rows(report):
    rows, bins = [], []
    for record in report['epochs']:
        for split in ('train', 'validation'):
            metrics = record[split]
            row = {'epoch': record['epoch'], 'split': split,
                   'epoch_wall_seconds': record.get('epoch_wall_seconds')}
            row.update({k: v for k, v in metrics.items() if not isinstance(v, dict)})
            for state, values in metrics['states'].items():
                row.update({state + '_' + k: v for k, v in values.items()})
            for group in ('solver', 'gradient', 'health'):
                if group not in metrics:
                    continue
                row.update({group + '_' + k: v for k, v in metrics[group].items()})
            rows.append(row)
            for name, values in metrics['speed_bins'].items():
                bins.append({'epoch': record['epoch'], 'split': split, 'speed_bin_m_s': name, **values})
    return rows, bins


def plot_curves(output, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fields = [('loss', 'Total loss'), ('xy_rmse_m', 'XY RMSE (m)'),
              ('speed_rmse_m_s', 'Speed RMSE (m/s)'),
              ('moving_car_xy_rmse_m', 'Moving XY RMSE (m)'),
              ('stationary_car_xy_rmse_m', 'Stationary/slow XY RMSE (m)'),
              ('yaw_rmse_rad', 'Yaw RMSE (rad)'), ('yaw_rate_rmse_rad_s', 'Yaw rate RMSE (rad/s)')]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True)
    for ax, (field, label) in zip(axes.flat, fields):
        for split in ('train', 'validation'):
            x = [r['epoch'] for r in report['epochs']]
            y = [r[split][field] for r in report['epochs']]
            ax.plot(x, y, label=split)
        if report['physical_ctrv'][field] is not None:
            ax.axhline(report['physical_ctrv'][field], color='black', ls='--', label='Physical CTRV (val)')
        ax.set(xlabel='Epoch', ylabel=label)
        ax.grid(alpha=.25)
    axes.flat[0].legend(fontsize=8)
    axes.flat[-1].axis('off')
    fig.savefig(output / 'learning_curves.png', dpi=160)
    fig.savefig(output / 'learning_curves.pdf')
    plt.close(fig)


COMPARISON_FIELDS = ['loss', 'xy_rmse_m', 'speed_rmse_m_s', 'yaw_rmse_rad',
                     'yaw_rate_rmse_rad_s', 'moving_car_xy_rmse_m', 'stationary_car_xy_rmse_m']


def improvement(reference, value):
    return 100 * (reference - value) / reference if reference is not None and reference > 0 and value is not None else None


def final_comparison(output, pairs, predictions, metrics, source_rows, audit=None):
    """All checkpoint variants against the same frozen Physical CTRV predictions."""
    reference = metrics['physical_ctrv']
    ref_xy = np.linalg.norm(predictions['physical_ctrv'][:, :2] - pairs.target[:, :2], axis=1)
    summary, table, speed_rows, state_rows, scene_rows, cases = {}, [], [], [], [], []
    for name, values in metrics.items():
        summary[name] = {'metrics': values, 'improvement_percent': {
            field: improvement(reference[field], values[field]) for field in COMPARISON_FIELDS}}
        summary[name]['state_rmse_improvement_percent'] = {
            state: improvement(reference['states'][state]['rmse'], data['rmse'])
            for state, data in values['states'].items()}
        for state, data in values['states'].items():
            state_rows.append({'variant': name, 'state': state, **data,
                               'rmse_improvement_percent': summary[name]['state_rmse_improvement_percent'][state]})
        table.append({'variant': name, **{field: values[field] for field in COMPARISON_FIELDS},
                      **{field + '_improvement_percent': summary[name]['improvement_percent'][field]
                         for field in COMPARISON_FIELDS}})
        for speed_bin, group in values['speed_bins'].items():
            speed_rows.append({'variant': name, 'speed_bin_m_s': speed_bin, **group,
                               **{field + '_improvement_percent': improvement(
                                   reference['speed_bins'][speed_bin][field], group[field])
                                  for field in ('loss', 'xy_rmse_m', 'speed_rmse_m_s',
                                                'yaw_rmse_rad', 'yaw_rate_rmse_rad_s')}})
        xy = np.linalg.norm(predictions[name][:, :2] - pairs.target[:, :2], axis=1)
        delta = xy - ref_xy
        summary[name]['xy_cases'] = {'improved': int((delta < -1e-9).sum()),
                                     'worsened': int((delta > 1e-9).sum()),
                                     'unchanged_within_1e_9_m': int((np.abs(delta) <= 1e-9).sum())}
        for scene in sorted(set(pairs.scene_names)):
            mask = pairs.scene_names == scene
            base, value = float(np.sqrt(np.mean(ref_xy[mask]**2))), float(np.sqrt(np.mean(xy[mask]**2)))
            scene_rows.append({'variant': name, 'scene': str(scene), 'count': int(mask.sum()),
                               'physical_xy_rmse_m': base, 'xy_rmse_m': value,
                               'xy_improvement_percent': improvement(base, value)})
        if name not in ('physical_ctrv', 'neural_before'):
            for index in np.argsort(-delta)[:min(50, len(delta))]:
                if delta[index] <= 1e-9:
                    continue
                record = {'variant': name, 'source_row': int(source_rows[index]),
                          'scene': str(pairs.scene_names[index]),
                          'state_timestamp_us': int(pairs.timestamps_us[index]),
                          'query_timestamp_us': int(pairs.query_timestamps_us[index]),
                          'initial_speed_m_s': float(pairs.initial[index, 6]),
                          'physical_xy_error_m': float(ref_xy[index]), 'xy_error_m': float(xy[index]),
                          'xy_error_increase_m': float(delta[index])}
                if audit:
                    record.update({key: str(value[index]) for key, value in audit.items()})
                cases.append(record)
    write_json(output / 'comparison.json', summary)
    write_csv(output / 'comparison.csv', table)
    write_csv(output / 'comparison_speed_bins.csv', speed_rows)
    write_csv(output / 'comparison_states.csv', state_rows)
    write_csv(output / 'comparison_scenes.csv', scene_rows)
    write_csv(output / 'degraded_cases.csv', cases or [{'variant': '', 'note': 'No XY degradation > 1e-9 m'}])
    history = {} if pairs.history_context is None else dict(
        history_context=pairs.history_context, history_state_timestamps_us=pairs.history_timestamps_us)
    np.savez_compressed(output / 'final_predictions.npz', source_rows=source_rows,
                        initial_state=pairs.initial, target_state=pairs.target,
                        state_timestamp_us=pairs.timestamps_us, query_timestamp_us=pairs.query_timestamps_us,
                        **history, **predictions)
    lines = ['Physical CTRV 대비 prediction 비교: 개선율 양수는 개선, 음수는 악화.',
             '초기 causal 속력 기준 moving >=0.5 m/s, stationary/slow <0.5 m/s.',
             'Validation으로 선택한 checkpoint 결과이며 독립 test 성능이나 AMOTA/IDS 개선을 의미하지 않음.']
    for name in metrics:
        if name == 'physical_ctrv':
            continue
        changes = summary[name]['improvement_percent']
        lines += ['', name + ':']
        for field, change in changes.items():
            lines.append('  {}: {}'.format(field, '정의 불가 (빈 구간 또는 기준값 0)' if change is None
                                          else '{:+.4f}%'.format(change)))
        lines.append('  쌍별 XY 개선/악화 수: ' + str(summary[name]['xy_cases']))
        lines.append('  현재 validation의 전체 XY RMSE 감소 여부 (유의성 미검증): ' +
                     str(changes['xy_rmse_m'] is not None and changes['xy_rmse_m'] > 0))
    lines += ['', 'Total Loss 감소만으로 위치 예측 개선을 판단하지 않는다.',
              '속력·yaw rate 라벨은 후방 구간 평균 차분으로 추정하며 정확한 순간 미분값이 아니다.',
              ('GT 사전학습과 실제 tracker posterior의 입력 분포는 다르며 현재 모델에는 history 입력이 없다.'
               if pairs.history_context is None else
               '이 모델은 source 시점까지의 history를 사용한다. GT 사전학습과 tracker posterior의 입력 분포는 다르다.'),
              '속력 구간·scene별 변화와 degraded_cases.csv를 함께 확인한다. 오차만으로 악화의 인과 원인을 확정하지 않는다.']
    (output / 'analysis.txt').write_text('\n'.join(lines) + '\n')
    plot_comparison(output, metrics, summary)


def plot_comparison(output, metrics, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [name for name in metrics if name != 'physical_ctrv']
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    x = np.arange(len(COMPARISON_FIELDS))
    for j, name in enumerate(names):
        values = [summary[name]['improvement_percent'][field] for field in COMPARISON_FIELDS]
        ax.bar(x + (j - (len(names)-1)/2) * .15,
               [np.nan if v is None else v for v in values], width=.14, label=name)
    ax.axhline(0, color='black', lw=1)
    ax.set_xticks(x, [f.replace('_', '\n') for f in COMPARISON_FIELDS], fontsize=8)
    ax.set_ylabel('Improvement vs Physical CTRV (%)')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=.2)
    fig.savefig(output / 'comparison.png', dpi=160)
    fig.savefig(output / 'comparison.pdf')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    labels = [b[2] for b in SPEED_BINS]
    for name, values in metrics.items():
        axes[0].plot(labels, [values['speed_bins'][b]['xy_rmse_m'] for b in labels], marker='o', label=name)
    axes[0].set(xlabel='Initial speed (m/s)', ylabel='XY RMSE (m)')
    axes[0].legend(fontsize=7)
    counts = [metrics['physical_ctrv']['speed_bins'][b]['count'] for b in labels]
    axes[1].bar(labels, counts)
    axes[1].set(xlabel='Initial speed (m/s)', ylabel='Validation pair count')
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
    fig.savefig(output / 'speed_bins.png', dpi=160)
    fig.savefig(output / 'speed_bins.pdf')
    plt.close(fig)

def write_history_readme(output, config, report, metrics):
    """Run-specific, same-row comparison; full results are analyzed after user training."""
    analytic_ctra = config.get('prediction_method') == 'analytic_ctra'
    model_name = 'NN-conditioned Analytic CTRA' if analytic_ctra else f'Neural ODE {config["model_version"]}'
    lines = [f'# {model_name} GT history 학습', '',
             f'- 학습 좌표계 `{config["training_coordinate_frame"]}`. 저장한 예측 좌표계 `global`.',
             '- 학습/검증 쌍: {}/{}. CUDA={}, float64, seed={}.'.format(
                 config['train_count'], config['val_count'], config['device'], config['seed']),
             '- MLP 5 → {} → {} (Tanh), 파라미터 {}개, 출력층 0 초기화.'.format(
                 config['hidden_dim'], 1 if analytic_ctra else 2, config['parameter_count']),
             '- 입력은 current speed/yaw rate와 history speed/yaw rate/Δt다.',
             ('- Source에서 종방향 가속도를 한 번 계산하고 고정 yaw rate와 Actual Δt로 CTRV9를 전이한다.'
              if analytic_ctra else
              '- 적분 중 current state는 변하고 history context는 고정된다. State는 기존 CTRV9이다.'),
             '- Loss scales {}, Adam {}, batch {}, clip 10.'.format(
                 config['loss_scales'], config['lr'], config['batch_size']),
             ('- Yaw와 yaw rate loss는 공통 지표에 포함된다. 가속도 학습에는 XY와 speed만 기여한다.'
              if analytic_ctra else '- RKF45 T2는 rtol=1e-5, atol=1e-7, max_step=0.05 s를 사용한다.'),
             ('- Solver NFE와 step 수는 0으로 기록한다. MLP는 batch당 한 번 실행한다.'
              if analytic_ctra else '- NFE는 batch별 RHS 호출 수다.'),
             '- Moving 구간은 source speed ≥0.5 m/s다.',
             '- 상태: {}; 완료 epoch: {}; best epoch: {}.'.format(
                 report['status'], len(report['epochs']), report['best_epochs']),
             '', '## 동일 validation 쌍 비교', '',
             '| Variant | Loss | XY RMSE (m) | Moving XY (m) | Slow XY (m) | Mean NFE/batch |',
             '|---|---:|---:|---:|---:|---:|']
    def number(value):
        return 'n/a' if value is None else '{:.6f}'.format(value)
    for name, value in metrics.items():
        lines.append('| {} | {} | {} | {} | {} | {} |'.format(name, *[
            number(value[k]) for k in ('loss', 'xy_rmse_m', 'moving_car_xy_rmse_m',
                                       'stationary_car_xy_rmse_m')],
            number(value['solver']['forward_nfe_per_batch'])))
    lines += ['', '## 해석과 재현', '',
              '- 소규모 sanity test는 학습 동작 확인용이며 모델 우위의 증거가 아니다.' if not config['full_training'] else
              '- 전체 학습 결과이다. Total Loss와 위치 예측 개선을 구분하고 속력별 악화 사례를 확인한다.',
              '- 모든 비교는 동일한 V2 history-valid 행, source/target, actual prediction Δt를 사용한다.',
              ('- Physical CTRV와 epoch 0 모델은 작은 회전율을 처리하는 수식에서 차이가 날 수 있다.'
               if analytic_ctra else
               '- 기존 V1은 다른 데이터 범위와 tolerance로 학습되었으므로 architecture-only ablation이 아니다.'),
              '- Positive XY speed와 구간 평균 backward-difference 라벨을 재사용한다. 순간 속도/가속도 정답이 아니다.',
              ('- 첫 관측 위치와 heading으로 학습·검증의 고정 좌표계를 정의한다.'
               if config['training_coordinate_frame'] == 'first_observed_heading' else
               '- Global 축을 유지하고 적분 시 source 위치를 원점으로 옮긴다.'),
              '- Tracker/association/covariance/Jacobian은 변경하거나 이 모델에 연결하지 않았다.',
              '- config.json에 실행 조건, 명령, 입력 해시, subset 원본 행을 저장한다.',
              '- epochs.csv/metrics.json: RMSE, state loss, NFE mean/P95/max, steps, gradient norm, epoch time.',
              '- 오류 발생 시 첫 실패에서 중단하며 failure.json에 batch 행과 원인을 남긴다.',
              '- Checkpoint: best_loss/best_xy/best_moving_xy/last.pt. Epoch 0도 best 선택에 포함.',
              '- Checkpoint에 optimizer, CPU/CUDA RNG, shuffle generator 상태를 저장한다.',
              '- comparison*.csv/json, degraded_cases.csv, final_predictions.npz: 동일 행별 최종 비교.',
              '- learning_curves.png/pdf, comparison.png/pdf, speed_bins.png/pdf.',
              '', '```bash', config['command'], '```', '']
    (output / 'README.md').write_text('\n'.join(lines))

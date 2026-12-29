"""Extract causal Car GT pretraining pairs; no sensors/detections/tracker needed."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from pyquaternion import Quaternion
from nuscenes.eval.common.utils import quaternion_yaw
from nuscenes.utils.splits import create_splits_scenes

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ctmot.training.train import MotionPairs, STATE_LAYOUT
from ctmot.models.history_dynamics import FIRST_HEADING_FRAME, FIRST_HEADING_VERSION, HISTORY_MODEL_VERSIONS


SOURCE = ('GT causal pretraining, NOT tracker posterior; global current annotation xyz/wlh/yaw; '
          'speed=norm(backward XY difference); yaw_rate=wrapped backward yaw difference; '
          'exactly 2 consecutive keyframes through each state timestamp; '
          'target=next keyframe GT with backward-difference speed/yaw_rate; '
          'future target only enters supervised loss; no mid interpolation')
HISTORY_SOURCE = SOURCE + ('; V2 fixed context from t_-2 -> t_-1; current from t_-1 -> source; '
                          '4 consecutive same-instance keyframe annotations, no future input')


def causal_state(previous: dict, current: dict, previous_us: int, current_us: int) -> np.ndarray:
    """Read ONLY previous/current annotation. Yaw is global projected body-X heading.

    Backward differences estimate interval-average velocity, not exact endpoint
    derivatives. Positive XY speed matches the baseline's initialization convention;
    reversing/lateral motion is not fully represented by this CTRV9 convention.
    """
    if current_us <= previous_us or previous['instance_token'] != current['instance_token']:
        raise ValueError('Expected increasing timestamps for the same instance')
    dt = (int(current_us) - int(previous_us)) * 1e-6
    yaw0 = quaternion_yaw(Quaternion(previous['rotation']))
    yaw1 = quaternion_yaw(Quaternion(current['rotation']))
    velocity = (np.asarray(current['translation']) - np.asarray(previous['translation'])) / dt
    yaw_rate = math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0)) / dt
    state = np.r_[current['translation'], current['size'], np.linalg.norm(velocity[:2]), yaw1, yaw_rate]
    if state.shape != (9,) or not np.isfinite(state).all() or np.any(state[3:6] <= 0):
        raise ValueError('Invalid annotation geometry/state')
    return state


def extract_pairs(tables: dict, scene_names: list, split: str, max_gap_s: float):
    scenes, samples, anns = tables['scene'], tables['sample'], tables['sample_annotation']
    instances, categories = tables['instance'], tables['category']
    scene_set = set(scene_names)
    rows, counts = [], Counter()
    for current in anns.values():
        sample = samples[current['sample_token']]
        scene = scenes[sample['scene_token']]['name']
        if scene not in scene_set:
            continue
        instance = instances[current['instance_token']]
        if categories[instance['category_token']]['name'] != 'vehicle.car':
            continue
        counts['car_anchors_considered'] += 1
        if not current['prev'] or not current['next']:
            counts['missing_previous_or_next_annotation'] += 1
            continue
        previous, future = anns[current['prev']], anns[current['next']]
        ps, fs = samples[previous['sample_token']], samples[future['sample_token']]
        if not (previous['instance_token'] == current['instance_token'] == future['instance_token']
                and previous['next'] == current['token'] == future['prev']
                and ps['scene_token'] == sample['scene_token'] == fs['scene_token']):
            raise ValueError('Broken annotation instance/scene chain: ' + current['token'])
        if ps['next'] != sample['token'] or sample['next'] != fs['token']:
            counts['nonconsecutive_keyframes'] += 1
            continue
        tp, t0, tq = (int(s['timestamp']) for s in (ps, sample, fs))
        if not (0 < t0-tp <= max_gap_s*1e6 and 0 < tq-t0 <= max_gap_s*1e6):
            counts['invalid_or_long_time_gap'] += 1
            continue
        try:
            initial = causal_state(previous, current, tp, t0)
            target = causal_state(current, future, t0, tq)
        except ValueError:
            counts['invalid_geometry'] += 1
            continue
        rows.append((initial, target, tp, t0, tq, scene, current['instance_token'],
                     previous['token'], current['token'], future['token']))
    if not rows:
        raise ValueError('No usable Car pairs for ' + split)
    # Stable ordering independent of source JSON row order.
    rows.sort(key=lambda r: (r[5], r[6], r[3]))
    pairs = MotionPairs(np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]),
                        np.array([r[3] for r in rows], dtype=np.int64),
                        np.array([r[4] for r in rows], dtype=np.int64),
                        np.array([r[5] for r in rows]), split, SOURCE)
    pairs.validate()
    audit = {'history_timestamp_us': np.array([[r[2], r[3]] for r in rows], dtype=np.int64),
             'instance_tokens': np.array([r[6] for r in rows]),
             'previous_annotation_tokens': np.array([r[7] for r in rows]),
             'initial_annotation_tokens': np.array([r[8] for r in rows]),
             'target_annotation_tokens': np.array([r[9] for r in rows])}
    dt = (pairs.query_timestamps_us - pairs.timestamps_us) * 1e-6
    summary = dict(counts)
    summary.update(pairs=len(rows), scenes_requested=scene_names,
                   scenes_with_pairs=sorted(set(pairs.scene_names)),
                   instances=len(set(audit['instance_tokens'])),
                   delta_t_s_min=float(dt.min()), delta_t_s_max=float(dt.max()),
                   delta_t_s_mean=float(dt.mean()),
                   initial_speed_m_s_percentiles=np.percentile(pairs.initial[:, 6], [0, 50, 95, 100]).tolist())
    return pairs, audit, summary


def extract_history_pairs(tables: dict, scene_names: list, split: str, max_gap_s: float, *,
                          model_version: str = 'v2'):
    """Reuse every V1 state/target/filter, then require one more causal keyframe."""
    base, audit, summary = extract_pairs(tables, scene_names, split, max_gap_s)
    anns, samples = tables['sample_annotation'], tables['sample']
    indices, contexts, histories, times, tokens = [], [], [], [], []
    first_poses = []
    for i, token in enumerate(audit['previous_annotation_tokens']):
        previous = anns[str(token)]
        if not previous['prev']:
            summary['missing_history_previous_annotation'] = summary.get('missing_history_previous_annotation', 0) + 1
            continue
        oldest = anns[previous['prev']]
        current, future = (anns[str(audit[k][i])] for k in
                           ('initial_annotation_tokens', 'target_annotation_tokens'))
        chain = [oldest, previous, current, future]
        sample_chain = [samples[a['sample_token']] for a in chain]
        if (len({a['instance_token'] for a in chain}) != 1
                or len({s['scene_token'] for s in sample_chain}) != 1
                or any(a['next'] != b['token'] or b['prev'] != a['token']
                       for a, b in zip(chain, chain[1:]))):
            raise ValueError('Broken V2 instance/scene/annotation chain: ' + str(token))
        if any(a['next'] != b['token'] or b['prev'] != a['token']
               for a, b in zip(sample_chain, sample_chain[1:])):
            summary['history_nonconsecutive_keyframes'] = summary.get('history_nonconsecutive_keyframes', 0) + 1
            continue
        timestamps = np.array([int(s['timestamp']) for s in sample_chain], dtype=np.int64)
        gaps = np.diff(timestamps)
        if np.any(gaps <= 0) or np.any(gaps > max_gap_s * 1e6):
            summary['history_invalid_or_long_time_gap'] = summary.get('history_invalid_or_long_time_gap', 0) + 1
            continue
        try:
            history = causal_state(oldest, previous, int(timestamps[0]), int(timestamps[1]))
            if model_version == FIRST_HEADING_VERSION:
                first_pose = np.r_[oldest['translation'], quaternion_yaw(Quaternion(oldest['rotation']))]
                if first_pose.shape != (4,) or not np.isfinite(first_pose).all():
                    raise ValueError('Invalid first history pose')
                first_poses.append(first_pose)
        except ValueError:
            summary['history_invalid_geometry'] = summary.get('history_invalid_geometry', 0) + 1
            continue
        indices.append(i)
        histories.append(history)
        contexts.append([history[6], history[8], (int(timestamps[2])-int(timestamps[1])) * 1e-6])
        times.append(timestamps[:2])
        tokens.append(oldest['token'])
    if not indices:
        raise ValueError('No usable V2 Car history pairs for ' + split)
    idx = np.array(indices)
    pairs = MotionPairs(base.initial[idx], base.target[idx], base.timestamps_us[idx],
                        base.query_timestamps_us[idx], base.scene_names[idx], split, HISTORY_SOURCE,
                        history_context=np.array(contexts, dtype=np.float64),
                        history_timestamps_us=np.array(times, dtype=np.int64),
                        first_observed_pose=np.stack(first_poses) if first_poses else None)
    pairs.validate()
    audit = {k: v[idx] for k, v in audit.items()}
    audit.update(history_previous_annotation_tokens=np.array(tokens), history_state=np.stack(histories))
    exclusions = {k: int(v) for k, v in summary.items() if k in (
        'missing_previous_or_next_annotation', 'nonconsecutive_keyframes', 'invalid_or_long_time_gap',
        'invalid_geometry', 'missing_history_previous_annotation', 'history_nonconsecutive_keyframes',
        'history_invalid_or_long_time_gap', 'history_invalid_geometry')}
    if summary['car_anchors_considered'] != len(indices) + sum(exclusions.values()):
        raise RuntimeError('V2 extraction accounting mismatch')
    dt = (pairs.query_timestamps_us-pairs.timestamps_us) * 1e-6
    summary.update(pairs=len(indices), excluded_samples=sum(exclusions.values()), exclusion_reasons=exclusions,
                   scenes_with_pairs=sorted(set(pairs.scene_names)), instances=len(set(audit['instance_tokens'])),
                   delta_t_s_min=float(dt.min()), delta_t_s_max=float(dt.max()), delta_t_s_mean=float(dt.mean()),
                   initial_speed_m_s_percentiles=np.percentile(pairs.initial[:, 6], [0, 50, 95, 100]).tolist(),
                   history_distributions={name: dict(min=float(x.min()), mean=float(x.mean()),
                       p50=float(np.median(x)), p95=float(np.percentile(x, 95)), max=float(x.max()))
                       for name, x in zip(['speed_m_s', 'yaw_rate_rad_s', 'delta_t_s'], pairs.history_context.T)},
                   time_order_violations=0, invalid_context_rows=0,
                   input_policy='t_-2,t_-1,source only; future annotation used only for target')
    return pairs, audit, summary


def write_pairs(path: Path, pairs: MotionPairs, audit: dict) -> None:
    model_version = 'v1'
    if pairs.history_context is not None:
        model_version = 'v2'
        audit = dict(audit, history_context=pairs.history_context,
                     history_state_timestamps_us=pairs.history_timestamps_us,
                     history_layout=np.array(['speed', 'yaw_rate', 'delta_t_s']))
    if pairs.first_observed_pose is not None:
        model_version = FIRST_HEADING_VERSION
        audit = dict(audit, first_observed_pose=pairs.first_observed_pose)
    np.savez_compressed(path, initial_state=pairs.initial, target_state=pairs.target,
                        state_timestamp_us=pairs.timestamps_us, query_timestamp_us=pairs.query_timestamps_us,
                        scene_names=pairs.scene_names, split=pairs.split, coordinate_frame='global',
                        state_layout=np.array(STATE_LAYOUT), object_class='car', state_source=pairs.state_source,
                        dataset='nuscenes', version='v1.0-trainval', model_version=model_version,
                        source_kind='gt_causal_pretraining', **audit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataroot', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model', choices=['v1', *HISTORY_MODEL_VERSIONS], default='v1',
                        help='v2 uses global axes; v2.1 records the first observed heading for training')
    parser.add_argument('--train-scenes', nargs='+', help='Default: all 700 official train scenes')
    parser.add_argument('--val-scenes', nargs='+', help='Default: all 150 official val scenes')
    parser.add_argument('--max-gap-s', type=float, default=1.0, help='Upper bound on each adjacent interval')
    args = parser.parse_args()
    if not math.isfinite(args.max_gap_s) or args.max_gap_s <= 0:
        parser.error('--max-gap-s must be finite and positive')
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error('Output directory must be new or empty')
    splits = create_splits_scenes()
    selected = {}
    for split in ('train', 'val'):
        names = getattr(args, split + '_scenes') or splits[split]
        if len(set(names)) != len(names) or not set(names).issubset(splits[split]):
            parser.error('Invalid/duplicate official ' + split + ' scenes')
        selected[split] = sorted(names)
    started = time.perf_counter()
    tables, hashes = {}, {}
    for name in ('scene', 'sample', 'instance', 'category', 'sample_annotation'):
        path = args.dataroot / 'v1.0-trainval' / (name + '.json')
        print('Reading ' + str(path), flush=True)
        raw = path.read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        records = json.loads(raw)
        tables[name] = {r['token']: r for r in records}
        if len(tables[name]) != len(records):
            raise ValueError('Duplicate tokens in ' + name)
        del raw, records
    available = {s['name'] for s in tables['scene'].values()}
    if not (set(selected['train']) | set(selected['val'])).issubset(available):
        raise ValueError('Requested scene metadata missing')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {'dataset': 'nuscenes', 'version': 'v1.0-trainval', 'source_kind': 'gt_causal_pretraining',
              'dataroot': str(args.dataroot.resolve()), 'state_source': SOURCE,
              'coordinate_frame': 'global', 'state_layout': STATE_LAYOUT, 'model': args.model,
              'training_coordinate_frame': FIRST_HEADING_FRAME if args.model == FIRST_HEADING_VERSION else 'global',
              'max_gap_s': args.max_gap_s, 'history_keyframes': 2, 'prediction_keyframes': 1,
              'source_sha256': hashes, 'command': shlex.join([sys.executable] + sys.argv), 'splits': {}}
    uses_history = args.model in HISTORY_MODEL_VERSIONS
    if uses_history:
        report.update(state_source=HISTORY_SOURCE, history_keyframes=3,
                      full_official_splits=all(selected[s] == sorted(splits[s]) for s in ('train', 'val')))
    for split in ('train', 'val'):
        if uses_history:
            pairs, audit, summary = extract_history_pairs(
                tables, selected[split], split, args.max_gap_s, model_version=args.model)
        else:
            pairs, audit, summary = extract_pairs(tables, selected[split], split, args.max_gap_s)
        path = args.output_dir / (split + '_pairs.npz')
        write_pairs(path, pairs, audit)
        summary['output_bytes'] = path.stat().st_size
        summary['output_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        report['splits'][split] = summary
        print('{}: {} pairs, {} scenes, {:.1f} MiB'.format(
            split, summary['pairs'], len(summary['scenes_with_pairs']), path.stat().st_size/2**20), flush=True)
        del pairs, audit
    report['elapsed_seconds'] = time.perf_counter() - started
    (args.output_dir / 'extraction.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Saved ' + str(args.output_dir), flush=True)


if __name__ == '__main__':
    main()

"""Task 3 preflight, scene tracking, official evaluation and artifact collection."""
import argparse
import copy
import fcntl
import hashlib
import json
import multiprocessing as mp
import platform
import shlex
import socket
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import metadata
from numbers import Integral
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
import yaml
from nuscenes.utils.splits import create_splits_scenes

from ctmot.main.ct_motion import CTMotionPrediction
from ctmot.models.dynamics import NeuralCTRVDynamics
from ctmot.models.history_dynamics import (FIRST_HEADING_VERSION, HistoryConditionedCTRVDynamics,
                                          history_checkpoint_version)
from ctmot.proto.validate_history import sha256 as digest
from ctmot.solvers import RKF45
from ctmot.stage4.common import input_provenance, load_config, load_pickle, sorted_output
from ctmot.training.evaluate_tolerance import TOLERANCES
from ctmot.training.reporting import write_csv, write_json
from ctmot.training.stage1_tracking import timing_path
from ctmot.training.v2_tracking import DEFAULT_HISTORY_SIZE, CountingTracker, HistoryTracker

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'Fusion_Poly_EXP'
PREDICTION_REF = EXP / 'evaldata/unified_motion_20261215/manifest.json'
V1_REF = EXP / 'training/stage1_variational_20261212/full/manifest.json'
MODELS = ('vanilla_high', 'neural_ode_v1', 'neural_ode_v2')
V2_1_MODEL = 'neural_ode_v2_1'
HISTORY_MODELS = ('neural_ode_v2', V2_1_MODEL)
LEARNED = {
    'neural_ode_v1': (NeuralCTRVDynamics, 36, 2, EXP / 'training/neural_ode_v1_full/best_moving_xy.pt'),
    'neural_ode_v2': (HistoryConditionedCTRVDynamics, 29, 5, EXP / 'training/neural_ode_v2_full/best_moving_xy.pt'),
}
COVERAGE_FIELDS = ('scenes', 'keyframes', 'mid_events', 'missing_tokens', 'duplicate_tokens',
                   'extra_tokens', 'workers', 'car_predictions', 'car_key_predictions', 'car_mid_predictions',
                   'v2_calls_key', 'v2_calls_mid', 'fallback_initial_key', 'fallback_initial_mid',
                   'fallback_after_miss_key', 'fallback_after_miss_mid', 'v2_usage_key', 'v2_usage_mid')
POLICY = {
    'vanilla_high': 'Original Fusion-Poly High B0. Nominal 0.25 s/event.',
    'neural_ode_v1': 'V1 T3 per track on Car. Actual dt and variational flow Jacobian.',
    'neural_ode_v2': 'V2 T3 per track on Car with V1 T3 fallback for insufficient history.',
    V2_1_MODEL: 'V2.1 first-heading-trained weights, global tracker state, Car T3 per track with V1 T3 fallback.',
}
NUSC_VERSION = 'v1.0-trainval'
EVAL_CONFIG = 'tracking_nips_2019'
WORKER = {}


def read_json(path):
    def unique(pairs):
        values = {}
        for key, value in pairs:
            if key in values:
                raise ValueError(f'Duplicate JSON key {key!r} in {path}')
            values[key] = value
        return values
    with Path(path).open() as stream:
        return json.load(stream, object_pairs_hook=unique)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def official_samples(dataroot):
    """Read scene/sample tables only. No annotation GT is loaded for tracking."""
    names = set(create_splits_scenes()['val'])
    tables = dataroot / NUSC_VERSION
    scenes = {s['name']: s for s in read_json(tables / 'scene.json') if s['name'] in names}
    samples = {s['token']: s for s in read_json(tables / 'sample.json')}
    result, seen = {}, set()
    for name in sorted(scenes):
        scene = scenes[name]
        token, previous, records = scene['first_sample_token'], '', []
        while token:
            sample = samples[token]
            if token in seen or sample['scene_token'] != scene['token'] or sample['prev'] != previous:
                raise ValueError(f'Broken official sample chain in {name}')
            seen.add(token)
            records.append([token, sample['timestamp']])
            previous, token = token, sample['next']
        if len(records) != scene['nbr_samples'] or previous != scene['last_sample_token']:
            raise ValueError(f'Wrong official sample count in {name}')
        result[name] = {'scene_token': scene['token'], 'samples': records}
    if set(result) != names or len(result) != 150 or len(seen) != 6019:
        raise ValueError('Expected official nuScenes val: 150 scenes, 6019 keyframes')
    return result


def checkpoint_spec(name, v2_1_checkpoint=None):
    if name in LEARNED:
        return LEARNED[name]
    if name == V2_1_MODEL and v2_1_checkpoint is not None:
        return HistoryConditionedCTRVDynamics, None, 5, Path(v2_1_checkpoint)
    raise ValueError(f'{name} requires preflight --v2-1-checkpoint')


def load_model(name, expected_hash, v2_1_checkpoint=None):
    cls, epoch, inputs, path = checkpoint_spec(name, v2_1_checkpoint)
    if digest(path) != expected_hash:
        raise ValueError(f'{name} checkpoint SHA-256 mismatch: {path}')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    weights = checkpoint['model_state_dict']
    if ((epoch is not None and checkpoint['epoch'] != epoch) or checkpoint['model_class'] != cls.__name__
            or weights['hidden.weight'].shape != (checkpoint['hidden_dim'], inputs)):
        raise ValueError(f'{name} checkpoint epoch, model class or input width mismatch')
    if name in HISTORY_MODELS:
        expected_version = FIRST_HEADING_VERSION if name == V2_1_MODEL else 'v2'
        if history_checkpoint_version(checkpoint) != expected_version:
            raise ValueError(f'Checkpoint version does not match {name}')
    if any(t.dtype != torch.float64 or not torch.isfinite(t).all() for t in weights.values()):
        raise ValueError(f'{name} checkpoint parameters must be finite float64')
    model = cls(hidden_dim=checkpoint['hidden_dim'])
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False), checkpoint['config']['max_step_s'], checkpoint['epoch']


def source_hashes():
    paths = [ROOT / name for name in ('ctmot/main/ct_motion.py', 'ctmot/stage4/common.py',
                                     'ctmot/proto/association_replay.py')]
    paths += [ROOT / 'ctmot/training' / name for name in
              ('tracking_validation.py', 'stage1_tracking.py', 'v2_tracking.py', 'stage1_evaluation.py',
               'extract_evaldata.py', 'reporting.py')]
    for directory in ('ctmot/models', 'ctmot/solvers', 'tracking', 'motion_module',
                      'dataloader', 'pre_processing', 'geometry', 'utils'):
        paths.extend(sorted((ROOT / directory).rglob('*.py')))
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def preflight(args):
    cfg = load_config(str(args.stage4_config))
    cache = args.cache_dir.resolve()
    root = args.dataroot.resolve()
    cached = read_json(cache / 'manifest.json')
    hashes = input_provenance(cfg)
    ref_v1 = read_json(V1_REF)
    if hashes != cached['input_hashes'] or hashes != ref_v1['input_hashes']:
        raise ValueError('Detection, token, baseline or High config hashes differ from Stage 1/cache')
    config = yaml.safe_load(Path(cfg['tracker_config']).read_text())
    if config['basic']['LiDAR_interval'] != .25 or ref_v1['jacobian_method'] != 'variational':
        raise ValueError('Expected nominal High B0 and previous variational V1')
    samples = official_samples(root)
    for scene, expected in samples.items():
        record = cached['scenes'][scene]
        if record['keyframes'] != len(expected['samples']) or not (cache / f'{scene}.pkl').is_file():
            raise ValueError(f'Incomplete cache for {scene}')
        expected.update(cache_sha256=record['cache_sha256'], events=record['steps'])
    if sum(v['events'] - len(v['samples']) for v in samples.values()) != 5869:
        raise ValueError('Expected 5869 High mid events')
    models = {}
    ref = read_json(PREDICTION_REF)['models']
    for name, (cls, epoch, inputs, path) in LEARNED.items():
        spec = ref[name]
        if spec['model_class'] != cls.__name__ or spec['epoch'] != epoch:
            raise ValueError(f'Prediction manifest model/epoch mismatch for {name}')
        expected_hash = spec['checkpoint_sha256']
        _, max_step, _ = load_model(name, expected_hash)
        if name == 'neural_ode_v1' and (expected_hash, epoch) != (ref_v1['checkpoint_sha256'], ref_v1['checkpoint_epoch']):
            raise ValueError('V1 checkpoint differs from previous tracking')
        models[name] = dict(path=str(path), sha256=expected_hash, epoch=epoch,
                            model_class=cls.__name__, input_dim=inputs, training_max_step_s=max_step)
    if args.v2_1_checkpoint is not None:
        path = args.v2_1_checkpoint.resolve()
        expected_hash = digest(path)
        _, max_step, epoch = load_model(V2_1_MODEL, expected_hash, path)
        models[V2_1_MODEL] = dict(path=str(path), sha256=expected_hash, epoch=epoch,
                                 model_class=HistoryConditionedCTRVDynamics.__name__, input_dim=5,
                                 model_version=FIRST_HEADING_VERSION, training_max_step_s=max_step)
    max_step = models['neural_ode_v1']['training_max_step_s']
    if any(spec['training_max_step_s'] != max_step for spec in models.values()):
        raise ValueError('Checkpoint max step differs; review before comparing')
    record = dict(dataroot=str(root), cache_dir=str(cache), tracker_config=str(Path(cfg['tracker_config']).resolve()),
                  stage4_config_sha256=digest(args.stage4_config), cache_manifest_sha256=digest(cache / 'manifest.json'),
                  input_hashes=hashes, metadata_sha256={file: digest(root / NUSC_VERSION / file)
                    for file in ('scene.json', 'sample.json')}, scenes=samples, models=models,
                  solver=dict(method='RKF45', rtol=TOLERANCES['T3'][0], atol=TOLERANCES['T3'][1],
                              max_step_s=max_step, max_steps=RKF45().max_steps, jacobian='variational'),
                  policies={name: POLICY[name] for name in comparison_models({'models': models})},
                  original_manifest_sha256=digest(V1_REF), prediction_manifest_sha256=digest(PREDICTION_REF),
                  timing_policy='Cached sample / 3D detection timestamp for keyframes; max(camera timestamps) for mid',
                  covariance_policy='Same Stage 1 V1: key F P F.T + Q, mid P retained; original Q/R and updates',
                  history_size=args.history_size,
                  history_policy=('Full keyframe buffer of 3D posteriors and predictions on misses; clear when all entries are predicted. '
                                  'Use A→B from the latest three states A,B,C for XY speed, wrapped yaw-rate and dt_AB. Hold through mid.'),
                  training_history_difference=('Training uses consecutive GT poses and dt_BC. Tracking uses filtered or predicted '
                                               'states and dt_AB.'),
                  source_sha256=source_hashes(), code_commit=subprocess.check_output(
                      ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  device='cpu', dtype='float64', torch_threads=1, split='val', version=NUSC_VERSION)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'preflight.json'
    if path.exists() and read_json(path) != record:
        raise ValueError('Preflight conditions changed. Choose a fresh output directory.')
    write_json(path, record)
    print(f'PREFLIGHT PASS 150 scenes / 6019 keyframes / 5869 mid; {path}', flush=True)


def comparison_models(record):
    return (*MODELS, V2_1_MODEL) if V2_1_MODEL in record['models'] else MODELS


def get_preflight(output, *, check_current_sources=True):
    record = read_json(output / 'preflight.json')
    if check_current_sources and source_hashes() != record['source_sha256']:
        raise ValueError('Source changed since preflight; use a fresh output directory')
    if digest(record['tracker_config']) != record['input_hashes']['tracker_config']:
        raise ValueError('Tracker config changed since preflight')
    root = Path(record['dataroot']) / record['version']
    if any(digest(root / name) != sha for name, sha in record['metadata_sha256'].items()):
        raise ValueError('Official sample metadata changed since preflight')
    return record


def check_cached_scene(cached, scene, expected):
    if (cached['scene'] != scene or cached['scene_token'] != expected['scene_token']
            or [[s['token'], s['timestamp']] for s in cached['samples']] != expected['samples']):
        raise ValueError(f'Cache split/sample metadata mismatch: {scene}')
    schedule, key_tokens, previous_time = [], [], None
    official = dict(expected['samples'])
    steps = cached['steps']
    for index, step in enumerate(steps):
        data = step['data']
        stamp, token, is_key = step['timestamp_us'], data['sample_token'], data['is_key_frame']
        cameras = step['camera_times']
        if (isinstance(stamp, bool) or not isinstance(stamp, Integral) or
                (previous_time is not None and stamp <= previous_time) or
                bool(data['is_first_frame']) != (index == 0) or
                data['frame_id'] != index + 1 or bool(is_key) != (index % 2 == 0)):
            raise ValueError(f'Invalid event order/timestamp in {scene} at {index}')
        if is_key:
            if official.get(token) != stamp:
                raise ValueError(f'Invalid detection/keyframe timestamp {token}')
            key_tokens.append(token)
        elif (not cameras or max(cameras.values()) != stamp or
              not token.endswith('_mid') or index + 1 >= len(steps) or
              token[:-4] != steps[index + 1]['data']['sample_token']):
            raise ValueError(f'Invalid mid camera timestamp or sample order {token}')
        if any(isinstance(t, bool) or not isinstance(t, Integral) for t in cameras.values()):
            raise ValueError(f'Invalid camera timestamp type {token}')
        schedule.append([token, bool(is_key), int(stamp), {k: int(v) for k, v in cameras.items()}])
        previous_time = stamp
    if key_tokens != list(official) or len(schedule) != expected['events']:
        raise ValueError(f'Missing, additional or duplicate events in {scene}')
    return fingerprint(schedule)


def init_worker(record, name, output):
    torch.set_num_threads(1)
    adapters = {}
    needed = ('neural_ode_v1', name) if name in HISTORY_MODELS else (name,) if name in LEARNED else ()
    for model_name in needed:
        spec = record['models'][model_name]
        model, _, epoch = load_model(model_name, spec['sha256'], spec['path'])
        if epoch != spec['epoch']:
            raise ValueError(f'Checkpoint epoch differs from preflight: {model_name}')
        p = record['solver']
        solver = RKF45(p['rtol'], p['atol'], p['max_step_s'], p['max_steps'])
        adapters[model_name] = CTMotionPrediction(model, solver, 'variational')
    WORKER.update(record=record, name=name, output=output, adapters=adapters)


def v2_counter_check(counters, name):
    for event in ('key', 'mid'):
        if name in HISTORY_MODELS:
            count = sum(counters[f'{key}_{event}'] for key in ('v2_calls', 'fallback_initial', 'fallback_after_miss'))
            if count != counters[f'{event}_predictions']:
                raise ValueError(f'V2 {event} prediction accounting mismatch')
    if counters['car_predictions'] != counters['key_predictions'] + counters['mid_predictions']:
        raise ValueError('Car prediction accounting mismatch')


def scene_job(scene):
    record, name, output, adapters = (WORKER[key] for key in ('record', 'name', 'output', 'adapters'))
    expected = record['scenes'][scene]
    cache = Path(record['cache_dir']) / f'{scene}.pkl'
    if digest(cache) != expected['cache_sha256']:
        raise ValueError(f'Cached detection input SHA-256 mismatch: {scene}')
    cached = load_pickle(cache)
    schedule = check_cached_scene(cached, scene, expected)
    config = yaml.safe_load(Path(record['tracker_config']).read_text())
    timing_path(output, scene)
    v1 = adapters.get('neural_ode_v1')
    tracker = (HistoryTracker(config, v1, adapters[name], history_size=record['history_size']) if name in HISTORY_MODELS else
               CountingTracker(config, v1, original=name == 'vanilla_high'))
    results, elapsed = {}, 0.
    for step in cached['steps']:
        data = copy.deepcopy(step['data'])
        started = time.perf_counter()
        tracker.advance(data, step['timestamp_us'])
        elapsed += time.perf_counter() - started
        if data['is_key_frame']:
            results[data['sample_token']] = sorted_output(data)
    v2_counter_check(tracker.counters, name)
    write_json(output / 'scenes' / f'{scene}.json', dict(results=results, tracking_seconds=elapsed,
               counters=tracker.counters, health=tracker.health if name != 'vanilla_high' else None,
               schedule_sha256=schedule, cache_sha256=expected['cache_sha256'],
               keyframes=len(results), events=len(cached['steps'])))
    return scene, round(elapsed, 2), tracker.counters['car_predictions']


def tracking_manifest(args, record, scenes):
    name = args.model
    checkpoints = {k: record['models'][k] for k in comparison_models(record)[1:]
                   if name == k or (name in HISTORY_MODELS and k == 'neural_ode_v1')}
    history = {k: record[k] for k in ('history_size', 'history_policy')} if name in HISTORY_MODELS else {}
    return dict(model=name, policy=POLICY[name], code_commit=record['code_commit'], **history,
                preflight_sha256=digest(args.output_dir / 'preflight.json'), workers=args.workers,
                scenes=scenes, command=shlex.join([sys.executable, '-m', __spec__.name, *sys.argv[1:]]),
                runtime_scope='sum of per-event worker wall time, all classes; includes prediction, association, correction and timing I/O; excludes loading/deepcopy',
                host=socket.gethostname(), cpu=platform.processor(), logical_cpus=mp.cpu_count(),
                torch=str(torch.__version__), checkpoints=checkpoints)


def verify_tokens(results, expected_tokens):
    actual = set(results)
    expected = set(expected_tokens)
    if len(expected) != len(expected_tokens) or actual != expected:
        raise ValueError(f'Keyframe coverage mismatch: missing={len(expected-actual)} extra={len(actual-expected)}')
    for token, boxes in results.items():
        if not isinstance(boxes, list) or any(box['sample_token'] != token for box in boxes):
            raise ValueError(f'Invalid result payload mapping: {token}')


def assemble(run, record, scenes, name):
    results, schedules, seconds = {}, {}, 0.
    counters = Counter()
    for scene in scenes:
        row = read_json(run / 'scenes' / f'{scene}.json')
        expected = record['scenes'][scene]
        tokens = [s[0] for s in expected['samples']]
        verify_tokens(row['results'], tokens)
        if results.keys() & row['results'].keys():
            raise ValueError(f'Duplicate sample tokens across scenes: {scene}')
        if (row['cache_sha256'] != expected['cache_sha256'] or row['events'] != expected['events']
                or row['keyframes'] != len(tokens)):
            raise ValueError(f'Coverage or cache mismatch: {scene}')
        results.update(row['results'])
        schedules[scene] = row['schedule_sha256']
        counters.update(row['counters'])
        seconds += row['tracking_seconds']
    events = sum(record['scenes'][scene]['events'] for scene in scenes)
    v2_counter_check(counters, name)
    write_json(run / 'results.json', dict(results=results, meta=dict(
        use_camera=True, use_lidar=True, use_radar=False, use_map=False, use_external=False)))
    write_json(run / 'runtime.json', dict(tracking_seconds=seconds, keyframe_fps=len(results) / seconds,
                                         event_fps=events / seconds, counters=dict(counters)))
    return dict(status='complete', scenes=len(scenes), keyframes=len(results), mid_events=events-len(results),
                missing_tokens=0, duplicate_tokens=0, extra_tokens=0, schedules=schedules,
                results_sha256=digest(run / 'results.json'), runtime_sha256=digest(run / 'runtime.json'))


def track(args):
    if args.workers < 1:
        raise ValueError('Workers must be positive')
    record = get_preflight(args.output_dir)
    scenes = [args.scene] if args.scene else sorted(record['scenes'])
    if not set(scenes) <= record['scenes'].keys():
        raise ValueError('Tracking accepts official val scenes only')
    name = args.model
    if name not in comparison_models(record):
        raise ValueError(f'{name} requires preflight --v2-1-checkpoint')
    run = args.output_dir / 'runs' / name
    (run / 'scenes').mkdir(parents=True, exist_ok=True)
    with (run / '.tracking.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = run / 'manifest.json'
        manifest = tracking_manifest(args, record, scenes)
        if path.exists():
            previous = read_json(path)
            if {k: v for k, v in previous.items() if k != 'command'} != {k: v for k, v in manifest.items() if k != 'command'}:
                raise ValueError('Incompatible rollout, use a fresh output directory')
        else:
            write_json(path, manifest)
        status_path = run / 'status.json'
        if status_path.exists() and read_json(status_path)['status'] == 'complete':
            verified_run(args.output_dir, name, record, require_full=False)
            print(f'REUSE COMPLETE {name}', flush=True)
            return
        todo = [scene for scene in scenes if not (run / 'scenes' / f'{scene}.json').exists()]
        write_json(status_path, dict(status='running', pending=len(todo), saved=len(scenes)-len(todo)))
        wall = time.perf_counter()
        try:
            if todo:
                with ProcessPoolExecutor(max_workers=min(args.workers, len(todo)),
                        mp_context=mp.get_context('fork'), initializer=init_worker,
                        initargs=(record, name, run)) as pool:
                    jobs = {pool.submit(scene_job, scene): scene for scene in todo}
                    for job in as_completed(jobs):
                        scene = jobs[job]
                        try:
                            print('TRACK',name,*job.result(),flush=True)
                        except Exception as error:
                            raise RuntimeError(f'{name} tracking failed in {scene}: {error}') from error
            status = assemble(run, record, scenes, name)
        except (Exception, KeyboardInterrupt) as error:
            write_json(status_path, dict(status='failed', reason=str(error) or type(error).__name__,
                        saved=sum((run / 'scenes' / f'{scene}.json').exists() for scene in scenes)))
            raise
        status['invocation_wall_seconds'] = time.perf_counter() - wall
        write_json(status_path, status)
        print(f'TRACK COMPLETE {name} {len(scenes)} scenes', flush=True)


def verified_run(output, name, record, require_full=True):
    run = output / 'runs' / name
    manifest = read_json(run / 'manifest.json')
    status = read_json(run / 'status.json')
    if status['status'] != 'complete':
        raise ValueError(status.get('reason') or f'Tracking status is {status["status"]}')
    if manifest['model'] != name or manifest['preflight_sha256'] != digest(output / 'preflight.json'):
        raise ValueError('Run and preflight provenance mismatch')
    scenes = manifest['scenes']
    if require_full and scenes != sorted(record['scenes']):
        raise ValueError('Official comparison requires the complete 150-scene val split')
    if set(status['schedules']) != set(scenes) or len(scenes) != status['scenes']:
        raise ValueError('Missing scene schedule fingerprints')
    if any(status[k] != 0 for k in ('missing_tokens', 'duplicate_tokens', 'extra_tokens')):
        raise ValueError('Invalid keyframe coverage')
    tokens = [t for scene in scenes for t, _ in record['scenes'][scene]['samples']]
    mid = sum(record['scenes'][scene]['events'] for scene in scenes) - len(tokens)
    if status['keyframes'] != len(tokens) or status['mid_events'] != mid:
        raise ValueError('Run coverage does not match preflight')
    for filename, key in [('results.json','results_sha256'), ('runtime.json','runtime_sha256')]:
        if digest(run / filename) != status[key]:
            raise ValueError(f'Run artifact changed: {filename}')
    runtime = read_json(run / 'runtime.json')
    v2_counter_check(runtime['counters'], name)
    return run, manifest, status, runtime


def shared_scope(runs, expected_models=MODELS):
    if set(runs) != set(expected_models):
        raise ValueError('Full tracking runs required for: '+', '.join(expected_models))
    base = runs['vanilla_high'][2]['schedules']
    for model, (_, _, status, _) in runs.items():
        if status['schedules'] != base:
            raise ValueError(f'Key/mid token, timestamp or order mismatch for {model}')
    return fingerprint(base)


def evaluator_provenance(dataroot):
    from nuscenes.eval.common import loaders
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.tracking import algo, data_classes, evaluate, metrics, mot
    from ctmot.training import stage1_evaluation
    return dict(split='val', version=NUSC_VERSION, config=EVAL_CONFIG,
                config_sha256=fingerprint(config_factory(EVAL_CONFIG).serialize()),
                devkit_version=metadata.version('nuscenes-devkit'), motmetrics_version=metadata.version('motmetrics'),
                devkit_source_sha256={module.__name__: digest(module.__file__) for module in
                                      (loaders, algo, data_classes, evaluate, metrics, mot, stage1_evaluation)},
                gt_sha256={name: digest(Path(dataroot) / NUSC_VERSION / name) for name in
                           ('sample_annotation.json', 'instance.json', 'category.json', 'sample_data.json', 'ego_pose.json')},
                noncar_reused=False)


def eval_files(path):
    return {filename: digest(path / filename) for filename in ('metrics_summary.json', 'metrics_details.json')}


def evaluate(args):
    from nuscenes.eval.common.config import config_factory
    from ctmot.training.stage1_evaluation import ReusingEvaluator
    record = get_preflight(args.output_dir)
    models = comparison_models(record)
    if args.model not in models:
        raise ValueError(f'{args.model} requires preflight --v2-1-checkpoint')
    if args.standalone:
        run, _, status, _ = verified_run(args.output_dir, args.model, record)
        schedule_hash = fingerprint(status['schedules'])
    else:
        runs = {name: verified_run(args.output_dir, name, record) for name in models}
        schedule_hash = shared_scope(runs, models)
        run, _, status, _ = runs[args.model]
    path = run / 'evaluation'
    path.mkdir(exist_ok=True)
    with (path / '.evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs = dict(result_sha256=status['results_sha256'], common_schedule_sha256=schedule_hash,
                      **evaluator_provenance(record['dataroot']))
        spec_path = path / 'input.json'
        if spec_path.exists() and read_json(spec_path) != inputs:
            raise ValueError('Evaluation inputs changed; select a fresh output directory')
        if (path / 'provenance.json').exists():
            proof = read_json(path / 'provenance.json')
            if proof['inputs'] != inputs or proof['metrics_sha256'] != eval_files(path):
                raise ValueError('Completed evaluation provenance mismatch')
            print(f'REUSE COMPLETE OFFICIAL {args.model}', flush=True)
            return
        write_json(spec_path, inputs)
        started = time.perf_counter()
        status_path = path / 'status.json'
        write_json(status_path, dict(status='running'))
        try:
            evaluator = ReusingEvaluator(config=config_factory(EVAL_CONFIG), result_path=str(run / 'results.json'),
                                         eval_set='val', output_dir=str(path), nusc_version=NUSC_VERSION,
                                         nusc_dataroot=record['dataroot'], verbose=False, render_classes=[])
            evaluator.reuse_verified = False
            samples = {t for scene in record['scenes'].values() for t, _ in scene['samples']}
            scenes = {scene['scene_token'] for scene in record['scenes'].values()}
            if set(evaluator.tracks_gt) != scenes or set(evaluator.sample_tokens) != samples:
                raise ValueError('Devkit does not cover the official val split')
            evaluator.main(render_curves=False)
        except (Exception, KeyboardInterrupt) as error:
            write_json(status_path, dict(status='failed', reason=str(error) or type(error).__name__))
            raise
        write_json(path / 'provenance.json', dict(inputs=inputs, metrics_sha256=eval_files(path),
                   scene_count=150, sample_count=6019, noncar_reused=False,
                   result_sha256=status['results_sha256'], seconds=time.perf_counter() - started,
                   command=shlex.join([sys.executable, '-m', __spec__.name, *sys.argv[1:]])))
        write_json(status_path, dict(status='complete'))
        print(f'OFFICIAL COMPLETE {args.model}', flush=True)


def missing_metric_rows(name, reason):
    from ctmot.training.extract_evaldata import CLASSES, TRACK_METRICS
    return [dict(tracking_variant=name, model_family=name, conditions=POLICY[name], class_name=cls,
                 policy='official', status='not_available', reason=reason,
                 **dict.fromkeys((*TRACK_METRICS, 'score_threshold', 'tracking_seconds', 'keyframe_fps', 'event_fps')))
            for cls in ('overall_7class', *CLASSES)]


def collect(args):
    from ctmot.training.extract_evaldata import CLASSES, tracking_rows
    # Reuse archived results using their saved hashes and official evaluation proof.
    record = get_preflight(args.output_dir, check_current_sources=False)
    output = args.output_dir / 'share'
    output.mkdir(exist_ok=True)
    reports, runs, coverage, summary = {}, {}, [], []
    models = comparison_models(record)
    for name in models:
        try:
            runs[name] = verified_run(args.output_dir, name, record)
        except (OSError, ValueError, KeyError) as error:
            reports[name] = dict(status='not_available', reason=str(error))
    try:
        schedule = shared_scope(runs, models)
    except ValueError as error:
        schedule = None
        comparison_reason = str(error)
    else:
        comparison_reason = None
    machine_keys = ('host', 'cpu', 'logical_cpus', 'workers', 'runtime_scope', 'torch')
    comparable = bool(schedule) and len({tuple(run[1][k] for k in machine_keys) for run in runs.values()}) == 1
    for name in models:
        if name not in runs:
            reason = reports[name]['reason']
            coverage.append(dict(model=name, status='not_available', reason=reason, **dict.fromkeys(COVERAGE_FIELDS)))
            summary.extend(missing_metric_rows(name, reason))
            continue
        run, manifest, status, runtime = runs[name]
        coverage_row = dict(model=name, status='complete', scenes=status['scenes'], keyframes=status['keyframes'],
                            mid_events=status['mid_events'], missing_tokens=status['missing_tokens'],
                            duplicate_tokens=status['duplicate_tokens'], extra_tokens=status['extra_tokens'],
                            workers=manifest['workers'])
        counters = runtime['counters']
        coverage_row.update(car_predictions=counters['car_predictions'], car_key_predictions=counters['key_predictions'],
                            car_mid_predictions=counters['mid_predictions'])
        if name in HISTORY_MODELS:
            for event in ('key', 'mid'):
                for key in ('v2_calls', 'fallback_initial', 'fallback_after_miss'):
                    coverage_row[f'{key}_{event}'] = counters[f'{key}_{event}']
                total = counters[f'{event}_predictions']
                coverage_row[f'v2_usage_{event}'] = counters[f'v2_calls_{event}'] / total if total else None
        coverage.append(coverage_row)
        path = run / 'evaluation'
        try:
            proof = read_json(path / 'provenance.json')
            if (not schedule or proof['inputs']['common_schedule_sha256'] != schedule
                    or proof['result_sha256'] != status['results_sha256']
                    or proof['noncar_reused'] or proof['scene_count'] != 150 or proof['sample_count'] != 6019
                    or proof['metrics_sha256'] != eval_files(path)):
                raise ValueError('Official evaluation provenance mismatch')
            if set(read_json(path / 'metrics_details.json')) != set(CLASSES):
                raise ValueError('Missing class metrics')
            rows, _ = tracking_rows([dict(name=name, model_family=name, conditions=POLICY[name],
                                          evaluation_dir=str(path), runtime=str(run / 'runtime.json'))], {})
        except (OSError, ValueError, KeyError) as error:
            reason = str(error)
            if not (path / 'provenance.json').is_file() and (path / 'status.json').is_file():
                evaluation = read_json(path / 'status.json')
                reason = evaluation.get('reason') or f'Evaluation status is {evaluation["status"]}'
            reports[name] = dict(status='not_available', reason=reason, tracking=manifest, coverage=coverage_row)
            summary.extend(missing_metric_rows(name, reason))
        else:
            for row in rows:
                row.update(runtime_comparable=comparable, noncar_reused=False)
            summary.extend(rows)
            reports[name] = dict(status='available', tracking=manifest, coverage=coverage_row, evaluation=proof)
    eval_versions = {fingerprint({k:v for k,v in report['evaluation']['inputs'].items()
                                 if k not in ('result_sha256',)})
                     for report in reports.values() if report['status'] == 'available'}
    if len(eval_versions) > 1:
        comparison_reason = 'Official evaluation code, config or GT hashes differ'
    complete = bool(schedule) and comparison_reason is None and all(x['status'] == 'available' for x in reports.values())
    bundle = output / 'tracking_validation.zip'
    if bundle.exists():
        if not complete:
            raise ValueError('An earlier complete ZIP exists but verification now failed')
        print(f'REUSE COMPLETE ZIP {bundle}', flush=True)
        return
    write_csv(output / 'tracking_summary.csv', summary)
    write_csv(output / 'coverage.csv', coverage)
    write_json(output / 'manifest.json', dict(status='complete' if complete else 'incomplete',
               reason=comparison_reason, common_schedule_sha256=schedule, runtime_comparable=comparable,
               preflight_sha256=digest(args.output_dir / 'preflight.json'), experiment=record, models=reports))
    if not complete:
        print(f'INCOMPLETE: see {output / "manifest.json"}', flush=True)
        return
    temp = bundle.with_suffix('.tmp')
    with ZipFile(temp, 'w', ZIP_DEFLATED) as archive:
        for filename in ('tracking_summary.csv', 'coverage.csv', 'manifest.json'):
            archive.write(output / filename, filename)
        for name, (run, _, _, _) in runs.items():
            path = run / 'evaluation'
            for filename in eval_files(path):
                archive.write(path / filename, f'{name}/{filename}')
    temp.replace(bundle)
    print(f'COMPLETE ZIP {bundle}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    commands = parser.add_subparsers(dest='action', required=True)
    check = commands.add_parser('preflight')
    check.add_argument('--stage4-config', type=Path, default=ROOT / 'ctmot/stage4/config.yaml')
    check.add_argument('--cache-dir', type=Path, default=ROOT / 'ctmot/proto/outputs/stage4/inputs')
    check.add_argument('--dataroot', type=Path, default=Path.home() / 'dataset/nuScenes/full_trainval')
    check.add_argument('--v2-1-checkpoint', type=Path, help='Include an explicit v2.1 checkpoint in the comparison')
    check.add_argument('--history-size', type=int, default=DEFAULT_HISTORY_SIZE,
                       help='Number of keyframes required in the V2/V2.1 history buffer (minimum 3)')
    launch = commands.add_parser('track')
    launch.add_argument('--model', choices=(*MODELS, V2_1_MODEL), required=True)
    launch.add_argument('--workers', type=int, default=6)
    launch.add_argument('--scene', help='Single official val scene for smoke tests')
    official = commands.add_parser('evaluate')
    official.add_argument('--model', choices=(*MODELS, V2_1_MODEL), required=True)
    official.add_argument('--standalone', action='store_true',
                          help='Evaluate a single completed 150-scene run without other model runs')
    commands.add_parser('collect')
    args = parser.parse_args()
    if args.action == 'preflight' and args.history_size < 3:
        check.error('--history-size must be >= 3')
    args.output_dir = args.output_dir.resolve()
    {'preflight': preflight, 'track': track, 'evaluate': evaluate, 'collect': collect}[args.action](args)


if __name__ == '__main__':
    main()

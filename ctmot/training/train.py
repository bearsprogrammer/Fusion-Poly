"""Train CTRV9 predictors with Neural ODE or closed-form CTRA.

Run from the repository root: python -m ctmot.training.train --help
The NPZ pair contract and supervised-target policy are in README.md here.
"""
import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import sys
import time
from typing import Optional

import numpy as np
import torch

# Support both python -m ... and python ctmot/training/train.py.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ctmot.models import NeuralCTRVDynamics
from ctmot.models.conditioned_ctra import HistoryConditionedCTRA
from ctmot.models.history_dynamics import (FIRST_HEADING_FRAME, FIRST_HEADING_VERSION,
                                          HISTORY_MODEL_VERSIONS, HistoryConditionedCTRVDynamics)
from ctmot.solvers import RKF45
from ctmot.training.reporting import (Diagnostics, EarlyStopping, epoch_csv_rows,
                                     write_json, write_csv, plot_curves, final_comparison)


STATE_LAYOUT = ['x', 'y', 'z', 'w', 'l', 'h', 'speed', 'yaw', 'yaw_rate']
LOSS_FIELDS = ['x', 'y', 'speed', 'yaw', 'yaw_rate']
CTRA_MODEL = 'nn_conditioned_ctra'


@dataclass
class MotionPairs:
    initial: np.ndarray
    target: np.ndarray
    timestamps_us: np.ndarray
    query_timestamps_us: np.ndarray
    scene_names: np.ndarray
    split: str
    state_source: str
    history_context: Optional[np.ndarray] = None
    history_timestamps_us: Optional[np.ndarray] = None
    first_observed_pose: Optional[np.ndarray] = None

    def validate(self) -> None:
        n = len(self.initial)
        for name, values in [('initial', self.initial), ('target', self.target)]:
            if values.shape != (n, 9) or n == 0 or not np.isfinite(values).all():
                raise ValueError(name + ' must be a nonempty finite (N, 9) array')
            if np.any(values[:, 3:6] <= 0):
                raise ValueError(name + ' box dimensions must be positive')
        for values in (self.timestamps_us, self.query_timestamps_us):
            if values.shape != (n,) or values.dtype != np.int64 or np.any(values < 0):
                raise ValueError('Timestamps must be nonnegative int64 microseconds (N,)')
        if np.any(self.query_timestamps_us <= self.timestamps_us):
            raise ValueError('Every query timestamp must be strictly later than its initial state')
        if (self.scene_names.shape != (n,) or self.scene_names.dtype.kind != 'U'
                or np.any(self.scene_names == '')):
            raise ValueError('scene_names must be nonempty Unicode scene names (N,)')
        if self.split not in ('train', 'val') or not self.state_source.strip():
            raise ValueError('Expected split train/val and a nonempty state_source description')
        if (self.history_context is None) != (self.history_timestamps_us is None):
            raise ValueError('History context and timestamps must be supplied together')
        if self.history_context is not None:
            context, times = self.history_context, self.history_timestamps_us
            if context.shape != (n, 3) or not np.isfinite(context).all() or np.any(context[:, 0] < 0):
                raise ValueError('History context must be finite (N,3) with nonnegative speed')
            if (times.shape != (n, 2) or times.dtype != np.int64 or np.any(times < 0)
                    or np.any(times[:, 0] >= times[:, 1])
                    or np.any(times[:, 1] >= self.timestamps_us)):
                raise ValueError('Expected int64 history t_-2 < t_-1 < source < query')
            expected = (self.timestamps_us - times[:, 1]) * 1e-6
            if not np.allclose(context[:, 2], expected, rtol=0, atol=1e-12):
                raise ValueError('History delta_t must match source - history timestamp in seconds')
        if self.first_observed_pose is not None:
            if (self.history_context is None or self.first_observed_pose.shape != (n, 4)
                    or not np.isfinite(self.first_observed_pose).all()):
                raise ValueError('Expected one finite first history pose [x, y, z, yaw] per pair')


def load_pairs(path: Path, split: str) -> MotionPairs:
    with np.load(path, allow_pickle=False) as data:
        required = {'initial_state', 'target_state', 'state_timestamp_us',
                    'query_timestamp_us', 'scene_names', 'split', 'coordinate_frame',
                    'state_layout', 'state_source', 'object_class'}
        if not required.issubset(data.files):
            raise ValueError('Missing NPZ fields: ' + str(sorted(required - set(data.files))))
        if data['coordinate_frame'].item() != 'global':
            raise ValueError('Both states must use the same global frame, meters/radians/seconds')
        if data['state_layout'].tolist() != STATE_LAYOUT or data['object_class'].item() != 'car':
            raise ValueError('Expected CTRV9 layout and car-only training pairs')
        if 'dataset' in data and data['dataset'].item() == 'nuscenes':
            from nuscenes.utils.splits import create_splits_scenes
            if data['version'].item() != 'v1.0-trainval':
                raise ValueError('Expected nuScenes v1.0-trainval')
            if not set(data['scene_names']).issubset(create_splits_scenes()[split]):
                raise ValueError('Scene outside the official nuScenes ' + split + ' split')
        pairs = MotionPairs(data['initial_state'].astype(np.float64),
                            data['target_state'].astype(np.float64),
                            data['state_timestamp_us'], data['query_timestamp_us'],
                            data['scene_names'], data['split'].item(),
                            data['state_source'].item())
        if 'history_context' in data:
            if data['history_layout'].tolist() != ['speed', 'yaw_rate', 'delta_t_s']:
                raise ValueError('Unexpected history context units/layout')
            pairs.history_context = data['history_context'].astype(np.float64)
            pairs.history_timestamps_us = data['history_state_timestamps_us']
            history_state = data['history_state']
            if history_state.shape != pairs.initial.shape or not np.isfinite(history_state).all():
                raise ValueError('Invalid history state audit')
            if not np.array_equal(history_state[:, [6, 8]], pairs.history_context[:, :2]):
                raise ValueError('History features must match the causal history state')
        if 'first_observed_pose' in data:
            pairs.first_observed_pose = data['first_observed_pose'].astype(np.float64)
        if 'model_version' in data:
            expected = (FIRST_HEADING_VERSION if pairs.first_observed_pose is not None
                        else 'v2' if pairs.history_context is not None else 'v1')
            if data['model_version'].item() != expected:
                raise ValueError('NPZ model version does not match its history and first-heading fields')
    pairs.validate()
    if pairs.split != split:
        raise ValueError('Expected {} split in {}'.format(split, path))
    return pairs


def subset_pairs(pairs: MotionPairs, limit, seed: int):
    """Reproducible optional smoke-test subset, with source row indices recorded."""
    if limit is None or limit >= len(pairs.initial):
        return pairs, None
    indices = np.sort(np.random.default_rng(seed).choice(len(pairs.initial), limit, replace=False))
    subset = replace(pairs, initial=pairs.initial[indices], target=pairs.target[indices],
                     timestamps_us=pairs.timestamps_us[indices],
                     query_timestamps_us=pairs.query_timestamps_us[indices],
                     scene_names=pairs.scene_names[indices],
                     history_context=None if pairs.history_context is None else pairs.history_context[indices],
                     history_timestamps_us=None if pairs.history_timestamps_us is None else pairs.history_timestamps_us[indices],
                     first_observed_pose=None if pairs.first_observed_pose is None else pairs.first_observed_pose[indices])
    return subset, indices.tolist()


def toy_pairs(count: int, seed: int, split: str) -> MotionPairs:
    """Independent analytic teacher: a=0.8 m/s^2, alpha=0.15 rad/s^2.

    XY uses 32-node Gauss-Legendre quadrature, not the trained RKF45 solver.
    Initial states never contain the future target or teacher accelerations.
    """
    rng = np.random.default_rng(seed)
    initial = np.zeros((count, 9), dtype=np.float64)
    initial[:, :3] = rng.uniform(-500, 500, (count, 3))
    initial[:, 3:6] = [1.8, 4.2, 1.6]
    initial[:, 6] = rng.uniform(2, 18, count)
    initial[:, 7] = rng.uniform(-np.pi, np.pi, count)
    initial[:, 8] = rng.uniform(-0.3, 0.3, count)
    t0 = np.full(count, 1542799702398403, dtype=np.int64)
    tq = t0 + rng.integers(150000, 750001, count, dtype=np.int64)
    dt = (tq - t0) * 1e-6
    nodes, weights = np.polynomial.legendre.leggauss(32)
    t = dt[:, None] * (nodes + 1) / 2
    speed = initial[:, 6, None] + 0.8 * t
    yaw = initial[:, 7, None] + initial[:, 8, None] * t + 0.075 * t**2
    target = initial.copy()
    target[:, 0] += dt / 2 * ((speed * np.cos(yaw)) @ weights)
    target[:, 1] += dt / 2 * ((speed * np.sin(yaw)) @ weights)
    target[:, 6] += 0.8 * dt
    target[:, 7] = (target[:, 7] + target[:, 8] * dt + 0.075 * dt**2 + np.pi) % (2*np.pi) - np.pi
    target[:, 8] += 0.15 * dt
    pairs = MotionPairs(initial, target, t0, tq, np.full(count, 'toy-' + split), split,
                        'synthetic causal initial state; analytic accelerating/turning target')
    pairs.validate()
    return pairs


def transform_ctrv9(states: torch.Tensor, first_pose: torch.Tensor, *,
                    to_global: bool = False) -> torch.Tensor:
    """Convert CTRV9 states to/from a fixed frame at the first observed box pose."""
    origin, heading = first_pose[:, :3], first_pose[:, 3]
    position = states[:, :3] if to_global else states[:, :3] - origin
    rotation = heading if to_global else -heading
    cos, sin = rotation.cos(), rotation.sin()
    x, y, z = position.unbind(dim=1)
    position = torch.stack((cos*x - sin*y, sin*x + cos*y, z), dim=1)
    if to_global:
        position = position + origin
    yaw = states[:, 7] + rotation
    wrapped_yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    return torch.cat((position, states[:, 3:7], wrapped_yaw[:, None], states[:, 8:]), dim=1)


def predict_batch(model: torch.nn.Module, solver: Optional[RKF45],
                  initial: torch.Tensor, delta_t_s: torch.Tensor, return_stats=False,
                  history_context=None, *, position_is_local: bool = False):
    """Predict a batch at its actual horizons in the supplied coordinate frame.

    Neural ODEs center global input at the source and integrate s in [0,1]:
    dx/ds = dt_i * f(dt_i*s, x). Keep the physical RKF45 max step bound.
    """
    if (initial.ndim != 2 or initial.shape[1] != 9 or delta_t_s.shape != initial.shape[:1]
            or not torch.isfinite(delta_t_s).all() or torch.any(delta_t_s <= 0)):
        raise ValueError('Expected (N,9) states and positive finite (N,) durations')
    history_ode = isinstance(model, HistoryConditionedCTRVDynamics)
    analytic_ctra = isinstance(model, HistoryConditionedCTRA)
    if history_ode or analytic_ctra:
        if (history_context is None or history_context.shape != (len(initial), 3)
                or not torch.isfinite(history_context).all() or torch.any(history_context[:, 2] <= 0)):
            raise ValueError('History prediction requires finite causal (N,3) history context')
    if analytic_ctra:
        prediction = model(initial, delta_t_s, history_context)
        stats = dict(nfev=0, accepted_steps=0, rejected_steps=0)
        return (prediction, stats) if return_stats else prediction
    if solver is None:
        raise ValueError('Neural ODE prediction requires an RKF45 solver')
    local = initial if position_is_local else torch.cat(
        (torch.zeros_like(initial[:, :3]), initial[:, 3:]), dim=-1)
    normalized_solver = RKF45(solver.rtol, solver.atol,
                             solver.max_step_s / delta_t_s.max().item(), solver.max_steps)

    def rhs(elapsed: float, state: torch.Tensor) -> torch.Tensor:
        if history_ode:
            derivative = model(elapsed * delta_t_s, state, history_context)
        else:
            derivative = model(elapsed * delta_t_s, state)
        return delta_t_s[:, None] * derivative
    result, stats = normalized_solver.integrate(rhs, local, 1.0)
    prediction = result if position_is_local else torch.cat(
        (result[:, :3] + initial[:, :3], result[:, 3:]), dim=-1)
    return (prediction, stats) if return_stats else prediction


def residual(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    yaw = prediction[:, 7] - target[:, 7]
    wrapped_yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
    return torch.stack((prediction[:, 0] - target[:, 0],
                        prediction[:, 1] - target[:, 1],
                        prediction[:, 6] - target[:, 6], wrapped_yaw,
                        prediction[:, 8] - target[:, 8]), dim=-1)


def physical_ctrv(initial, delta_t_s):
    """Original Fusion-Poly transition including its |omega|<.001 straight approximation."""
    import pre_processing  # Original geometry import initialization order.
    from motion_module.motion_model import CTRV
    return np.stack([np.asarray(CTRV(True, False, False, float(dt)).stateTransition(
        np.matrix(state).T)).reshape(9) for state, dt in zip(initial, delta_t_s)])


def run_epoch(model: torch.nn.Module, solver: Optional[RKF45], pairs: MotionPairs,
              batch_size: int, scales: torch.Tensor,
              optimizer=None, generator=None, collect_predictions=False,
              physical=False, progress_every=0, label='', failure_path=None, *,
              first_heading_frame: bool = False):
    training = optimizer is not None
    analytic_ctra = isinstance(model, HistoryConditionedCTRA)
    if (analytic_ctra or isinstance(model, HistoryConditionedCTRVDynamics)) and pairs.history_context is None:
        raise ValueError('History-conditioned training requires a history-valid dataset')
    frame_poses = pairs.first_observed_pose if first_heading_frame else None
    if first_heading_frame and frame_poses is None:
        raise ValueError('First-heading training requires first_observed_pose in the v2.1 dataset')
    if physical and training:
        raise ValueError('Physical baseline cannot train')
    model.train(training)
    n = len(pairs.initial)
    order = torch.randperm(n, generator=generator).numpy() if training else np.arange(n)
    device = next(model.parameters()).device
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    diagnostics = Diagnostics(scales.detach().cpu().numpy())
    total_loss = 0.0
    predictions = np.empty_like(pairs.initial) if collect_predictions else None
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        initial = torch.as_tensor(pairs.initial[idx], dtype=torch.float64, device=device)
        target = torch.as_tensor(pairs.target[idx], dtype=torch.float64, device=device)
        first_pose = None
        if frame_poses is not None:
            first_pose = torch.as_tensor(frame_poses[idx], dtype=torch.float64, device=device)
            initial = transform_ctrv9(initial, first_pose)
            target = transform_ctrv9(target, first_pose)
        # Subtract integer timestamps before converting to floating-point seconds.
        dt = torch.as_tensor((pairs.query_timestamps_us[idx] - pairs.timestamps_us[idx]) * 1e-6,
                             dtype=torch.float64, device=device)
        gradient_norm = None
        with torch.set_grad_enabled(training):
            if physical:
                prediction = torch.as_tensor(physical_ctrv(initial.cpu().numpy(), dt.cpu().numpy()),
                                             device=device, dtype=torch.float64)
                stats = dict(nfev=0, accepted_steps=0, rejected_steps=0)
            else:
                context = None if pairs.history_context is None else torch.as_tensor(
                    pairs.history_context[idx], dtype=torch.float64, device=device)
                try:
                    prediction, stats = predict_batch(model, solver, initial, dt, return_stats=True,
                                                       history_context=context,
                                                       position_is_local=first_heading_frame)
                except RuntimeError as error:
                    if failure_path is not None:
                        write_json(failure_path, dict(label=label, source_rows=idx.tolist(),
                                   error=str(error),
                                   kind='analytic_prediction_failure' if analytic_ctra else 'solver_failure',
                                   completed_batches=diagnostics.batches))
                    raise
            errors = residual(prediction, target)
            loss = ((errors / scales)**2).mean()
            if not torch.isfinite(prediction).all() or not torch.isfinite(loss):
                if failure_path is not None:
                    write_json(failure_path, dict(label=label, source_rows=idx.tolist(),
                               kind='nonfinite_prediction_or_loss',
                               nan_count=int(torch.isnan(prediction).sum()),
                               inf_count=int(torch.isinf(prediction).sum())))
                raise RuntimeError('Non-finite training/validation loss')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                try:
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 10.0, error_if_nonfinite=True).item()
                except RuntimeError as error:
                    if failure_path is not None:
                        write_json(failure_path, dict(label=label, source_rows=idx.tolist(),
                                   kind='nonfinite_gradient', error=str(error)))
                    raise
                optimizer.step()
        total_loss += loss.detach().item() * len(idx)
        errors9 = (prediction - target).detach().cpu().numpy()
        errors9[:, 7] = errors[:, 3].detach().cpu().numpy()
        diagnostics.add(errors9, pairs.initial[idx, 6], stats, gradient_norm)
        if predictions is not None:
            global_prediction = (transform_ctrv9(prediction.detach(), first_pose, to_global=True)
                                 if first_pose is not None else prediction.detach())
            predictions[idx] = global_prediction.cpu().numpy()
        if progress_every and diagnostics.batches % progress_every == 0:
            print('{} {}/{} pairs | {:.1f}s'.format(label, min(start+batch_size, n), n,
                                                   time.perf_counter()-started), flush=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    result = diagnostics.finish()
    result['loss'] = total_loss / n  # Preserve the original training loss/reduction exactly.
    result['seconds'] = time.perf_counter() - started
    result['pairs_per_second'] = n / result['seconds']
    result['health'] = dict(solver_failures=0, nan_predictions=0, inf_predictions=0,
                           policy='Successful epoch only; first failure aborts and is logged when failure_path is set')
    return (result, predictions) if collect_predictions else result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--toy', action='store_true', help='Synthetic smoke test, not nuScenes training')
    parser.add_argument('--model', choices=['v1', *HISTORY_MODEL_VERSIONS, CTRA_MODEL], default='v1',
                        help='v2.1 and nn_conditioned_ctra train in the first observed object heading frame')
    parser.add_argument('--v1-checkpoint', type=Path, help='Frozen trained V1 reference for v2 and v2.1')
    parser.add_argument('--train-data', type=Path)
    parser.add_argument('--val-data', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True, help='New or empty output directory')
    parser.add_argument('--device', default='cuda', choices=['cpu', 'cuda'])
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--patience', type=int, default=10, help='Strict validation-loss early stopping')
    parser.add_argument('--full-training', action='store_true', help='Require the selected model full-data protocol')
    parser.add_argument('--log-every-batches', type=int, default=250)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.003)
    parser.add_argument('--hidden-dim', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--toy-train-size', type=int, default=128)
    parser.add_argument('--toy-val-size', type=int, default=64)
    parser.add_argument('--max-train-pairs', type=int, help='Optional seeded subset for a smoke test')
    parser.add_argument('--max-val-pairs', type=int, help='Optional seeded subset for a smoke test')
    parser.add_argument('--loss-scales', nargs=5, type=float, default=[1., 1., 1., 0.1, 0.1],
                        metavar='SCALE', help='Units for normalized x/y/speed/yaw/yaw_rate loss')
    parser.add_argument('--rtol', type=float, help='RKF45 relative tolerance (default 1e-7)')
    parser.add_argument('--atol', type=float, help='RKF45 absolute tolerance (default 1e-9)')
    parser.add_argument('--max-step-s', type=float, help='RKF45 max step in seconds (default 0.05)')
    return parser


def validate_v2_full_data(paths, pair_sets, model_version='v2'):
    """Require completed full official extraction; never hardcode V1 row counts."""
    from nuscenes.utils.splits import create_splits_scenes
    official = create_splits_scenes()
    for split, path, pairs in zip(('train', 'val'), paths, pair_sets):
        report = json.loads(path.with_name('extraction.json').read_text())
        entry = report['splits'][split]
        if (report.get('model') != model_version or not report.get('full_official_splits')
                or report.get('dataset') != 'nuscenes' or report.get('version') != 'v1.0-trainval'
                or report.get('max_gap_s') != 1.0 or pairs.history_context is None
                or set(entry['scenes_requested']) != set(official[split])
                or entry['pairs'] != len(pairs.initial)
                or entry['output_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError(f'{model_version} full training requires complete official, '
                             f'hash-matched {model_version} extraction: {split}')


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    analytic_ctra = args.model == CTRA_MODEL
    history_ode = args.model in HISTORY_MODEL_VERSIONS
    uses_history = history_ode or analytic_ctra
    first_heading_frame = args.model == FIRST_HEADING_VERSION or analytic_ctra
    if analytic_ctra:
        if args.toy:
            parser.error(f'{CTRA_MODEL} requires v2.1 history data')
        if any(option is not None for option in (args.rtol, args.atol, args.max_step_s)):
            parser.error(f'{CTRA_MODEL} uses a closed-form transition. Omit RKF45 options.')
    else:
        args.rtol = 1e-7 if args.rtol is None else args.rtol
        args.atol = 1e-9 if args.atol is None else args.atol
        args.max_step_s = 0.05 if args.max_step_s is None else args.max_step_s
    # Required by deterministic CUDA backward, before CUDA context creation.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    for name in ('epochs', 'batch_size', 'hidden_dim', 'toy_train_size', 'toy_val_size'):
        if getattr(args, name) < 1:
            parser.error(name + ' must be positive')
    if args.patience < 1 or args.log_every_batches < 0:
        parser.error('patience must be positive; log interval must be nonnegative')
    if args.seed < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('seed must be nonnegative; lr must be positive and finite')
    if any(x is not None and x < 1 for x in (args.max_train_pairs, args.max_val_pairs)):
        parser.error('Pair limits must be positive')
    if any(not math.isfinite(x) or x <= 0 for x in args.loss_scales):
        parser.error('loss scales must be finite and positive')
    if args.toy and (args.train_data or args.val_data):
        parser.error('--toy cannot be combined with real data')
    if not args.toy and (args.train_data is None or args.val_data is None):
        parser.error('Supply --toy or both --train-data and --val-data')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; explicitly use --device cpu for a CPU test')
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error('output directory is nonempty; choose a new path to preserve prior runs')
    if history_ode:
        if args.toy or args.v1_checkpoint is None:
            parser.error(f'{args.model} requires real history pairs and --v1-checkpoint for the frozen comparison')
        if (args.hidden_dim != 32 or args.batch_size != 64 or args.lr != .003 or args.seed != 42
                or args.epochs > 80 or args.patience != 10 or args.loss_scales != [1., 1., 1., .1, .1]
                or (args.rtol, args.atol, args.max_step_s) != (1e-5, 1e-7, .05)):
            parser.error(f'{args.model} requires the specified 258-parameter, float64, seed42, Adam/T2 protocol')
    elif args.v1_checkpoint is not None:
        parser.error('--v1-checkpoint is a frozen comparison for v2 and v2.1')
    if args.full_training:
        if (args.toy or args.max_train_pairs is not None or args.max_val_pairs is not None
                or args.epochs > 80 or args.patience != 10 or args.hidden_dim != 32
                or args.batch_size != 64 or args.lr != 0.003 or args.seed != 42
                or args.loss_scales != [1., 1., 1., .1, .1]
                or (not analytic_ctra and (args.rtol, args.atol, args.max_step_s) != (
                    (1e-7, 1e-9, .05) if args.model == 'v1' else (1e-5, 1e-7, .05)))):
            parser.error('--full-training requires unchanged {} conditions, <=80 epochs, patience 10, no subsampling'.format(args.model.upper()))
    solver = None if analytic_ctra else RKF45(args.rtol, args.atol, args.max_step_s)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    if args.toy:
        train = toy_pairs(args.toy_train_size, args.seed, 'train')
        val = toy_pairs(args.toy_val_size, args.seed + 1, 'val')
    else:
        train, val = load_pairs(args.train_data, 'train'), load_pairs(args.val_data, 'val')
    if set(train.scene_names) & set(val.scene_names):
        raise ValueError('Train/validation scene overlap is forbidden')
    if uses_history and (train.history_context is None or val.history_context is None):
        parser.error(f'{args.model} requires both train and validation history datasets')
    if first_heading_frame and (train.first_observed_pose is None or val.first_observed_pose is None):
        parser.error(f'{args.model} requires first_observed_pose in both NPZs. '
                     'Extract with ctmot.training.extract_nuscenes --model v2.1 into a new directory.')
    if args.full_training and uses_history:
        dataset_version = FIRST_HEADING_VERSION if analytic_ctra else args.model
        validate_v2_full_data((args.train_data, args.val_data), (train, val), dataset_version)
    if args.full_training and args.model == 'v1' and (len(train.initial), len(val.initial)) != (366549, 70835):
        parser.error('Full protocol expects exactly 366549 train and 70835 validation pairs')
    source_counts = {'train': len(train.initial), 'val': len(val.initial)}
    train, train_indices = subset_pairs(train, args.max_train_pairs, args.seed)
    val, val_indices = subset_pairs(val, args.max_val_pairs, args.seed + 1)
    if analytic_ctra:
        model_type = HistoryConditionedCTRA
    elif history_ode:
        model_type = HistoryConditionedCTRVDynamics
    else:
        model_type = NeuralCTRVDynamics
    model = model_type(hidden_dim=args.hidden_dim).to(args.device)
    frozen_v1 = None
    reference_info = None
    if history_ode:
        checkpoint = torch.load(args.v1_checkpoint, map_location='cpu', weights_only=True)
        if checkpoint['model_class'] != 'NeuralCTRVDynamics' or checkpoint['hidden_dim'] != 32:
            raise ValueError('Expected the existing trained 2D V1 checkpoint')
        with torch.random.fork_rng(devices=[]):
            frozen_v1 = NeuralCTRVDynamics(hidden_dim=checkpoint['hidden_dim']).to(args.device)
        frozen_v1.load_state_dict(checkpoint['model_state_dict'])
        frozen_v1.requires_grad_(False)
        reference_info = dict(path=str(args.v1_checkpoint.resolve()), epoch=checkpoint['epoch'],
                             sha256=hashlib.sha256(args.v1_checkpoint.read_bytes()).hexdigest(),
                             training_rtol=checkpoint['config'].get('rtol'),
                             training_atol=checkpoint['config'].get('atol'),
                             training_count=checkpoint['config'].get('train_count'),
                             evaluation_rtol=args.rtol, evaluation_atol=args.atol,
                             caveat='Different original training extent/tolerance; not architecture-only ablation')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scales = torch.tensor(args.loss_scales, dtype=torch.float64, device=args.device)
    generator = torch.Generator().manual_seed(args.seed)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(state_layout=STATE_LAYOUT, loss_fields=LOSS_FIELDS, model_version=args.model,
                  coordinate_frame='global', object_class='car', dtype='float64',
                  training_coordinate_frame=FIRST_HEADING_FRAME if first_heading_frame else 'global',
                  train_count=len(train.initial), val_count=len(val.initial),
                  source_pair_counts=source_counts,
                  optimizer='Adam', optimizer_betas=[.9, .999], optimizer_eps=1e-8,
                  weight_decay=0, gradient_clip_norm=10.,
                  moving_threshold_m_s=.5, speed_bins_m_s=['0-0.5', '0.5-2', '2-5', '5-10', '10-20', '20+'],
                  early_stopping_monitor='validation.loss', early_stopping_min_delta=0.,
                  gradient_norm_policy='pre-clipping L2 norm, aggregate across batches',
                  nfe_policy='forward RHS calls per batch; backward uses stored autograd graph',
                  parameter_count=sum(p.numel() for p in model.parameters()),
                  source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (Path(__file__).resolve(),
                                           Path(__file__).with_name('reporting.py').resolve(),
                                           Path(__file__).resolve().parents[1] / 'models/dynamics.py',
                                           Path(__file__).resolve().parents[1] / 'solvers/rkf45.py')},
                  selected_source_rows={'train': train_indices, 'val': val_indices},
                  train_scenes=sorted({str(name) for name in train.scene_names}),
                  val_scenes=sorted({str(name) for name in val.scene_names}),
                  state_sources={'train': train.state_source, 'val': val.state_source},
                  torch_version=str(torch.__version__), numpy_version=np.__version__,
                  python_version=sys.version, cuda_version=torch.version.cuda,
                  cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                  device_name=torch.cuda.get_device_name(0) if args.device == 'cuda' else 'cpu',
                  command=shlex.join([sys.executable] + sys.argv), input_sha256={})
    if uses_history:
        config.update(model_class=type(model).__name__, input_layout=[
            'current_speed', 'current_yaw_rate', 'history_speed', 'history_yaw_rate', 'history_delta_t_s'],
            context_policy='source-time fixed history; current speed/yaw_rate read from integrated state',
            frozen_v1=reference_info, initialization='fresh PyTorch hidden; zero output weights/bias')
        if first_heading_frame:
            config['training_frame_anchor'] = 'per-window object pose at t_-2, with its box heading as +X'
        model_source = 'conditioned_ctra.py' if analytic_ctra else 'history_dynamics.py'
        for path in (Path(__file__).resolve().parents[1] / 'models' / model_source,
                     Path(__file__).with_name('extract_nuscenes.py').resolve()):
            config['source_sha256'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if analytic_ctra:
        config.update(prediction_method='analytic_ctra', dataset_model_version=FIRST_HEADING_VERSION,
                      output_layout=['longitudinal_acceleration_m_s2'],
                      context_policy='MLP evaluated at source time; acceleration and yaw rate fixed for each interval',
                      nfe_policy='No numerical integration; 0 ODE RHS calls, one MLP forward per batch',
                      loss_gradient_fields=['x', 'y', 'speed'])
    for path in (args.train_data, args.val_data):
        if path is not None:
            with path.open('rb') as stream:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            config['input_sha256'][str(path.resolve())] = digest.hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Optional failure log, isolated to this run, with no solver/tracker changes.
    from functools import partial
    evaluate = partial(run_epoch, failure_path=args.output_dir / 'failure.json',
                       first_heading_frame=first_heading_frame)
    write_json(args.output_dir / 'config.json', config)
    started = time.perf_counter()
    print('Starting {} training / {} validation pairs on {} (batch {})'.format(
        len(train.initial), len(val.initial), args.device, args.batch_size), flush=True)
    physical, physical_predictions = evaluate(
        model, solver, val, args.batch_size, scales, collect_predictions=True, physical=True,
        progress_every=args.log_every_batches, label='Physical CTRV baseline')
    initial_val, initial_predictions = evaluate(
        model, solver, val, args.batch_size, scales, collect_predictions=True,
        progress_every=args.log_every_batches,
        label='Zero-acceleration analytic baseline' if analytic_ctra else 'Neural ODE baseline')
    baselines = {'physical_ctrv': physical, 'neural_before': initial_val}
    v1_predictions = None
    if frozen_v1 is not None:
        v1_metrics, v1_predictions = evaluate(
            frozen_v1, solver, val, args.batch_size, scales, collect_predictions=True,
            progress_every=args.log_every_batches, label='Frozen V1 / same V2 rows / T2')
        baselines['neural_v1'] = v1_metrics
    write_json(args.output_dir / 'baselines.json', baselines)
    best_criteria = {'best_loss': 'loss', 'best_xy': 'xy_rmse_m',
                     'best_moving_xy': 'moving_car_xy_rmse_m'}
    best_values = {name: initial_val[field] for name, field in best_criteria.items()}
    best_epochs = {name: 0 for name in best_criteria}

    def save_checkpoint(name: str, epoch: int, metrics: dict) -> None:
        destination = args.output_dir / (name + '.pt')
        temporary = destination.with_suffix('.pt.tmp')
        payload = {'model_state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                   'model_class': type(model).__name__, 'hidden_dim': args.hidden_dim,
                   'epoch': epoch, 'validation': metrics, 'config': config}
        if uses_history:
            payload.update(optimizer_state_dict=optimizer.state_dict(),
                           torch_rng_state=torch.get_rng_state(), generator_state=generator.get_state(),
                           cuda_rng_states=torch.cuda.get_rng_state_all() if args.device == 'cuda' else [],
                           rng_policy='torch CPU/CUDA plus dedicated shuffle generator; NumPy subset uses recorded rows')
        torch.save(payload, temporary)
        temporary.replace(destination)

    for name in best_criteria:
        save_checkpoint(name, 0, initial_val)
    # Keep legacy best.pt as the exact validation-loss checkpoint.
    save_checkpoint('best', 0, initial_val)
    stopping = EarlyStopping(initial_val['loss'], args.patience)
    report = {'initial_validation': initial_val, 'physical_ctrv': physical,
              'epochs': [], 'best_epochs': best_epochs, 'status': 'running'}
    print('Baseline val loss={:.6g}, XY={:.6g} m | physical XY={:.6g} m'.format(
        initial_val['loss'], initial_val['xy_rmse_m'], physical['xy_rmse_m']), flush=True)
    write_json(args.output_dir / 'metrics.json', report)
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_metrics = evaluate(model, solver, train, args.batch_size, scales, optimizer, generator,
                                  progress_every=args.log_every_batches, label='Epoch {} train'.format(epoch))
        val_metrics = evaluate(model, solver, val, args.batch_size, scales,
                                progress_every=args.log_every_batches, label='Epoch {} val'.format(epoch))
        for name, field in best_criteria.items():
            value = val_metrics[field]
            if value is not None and (best_values[name] is None or value < best_values[name]):
                best_values[name], best_epochs[name] = value, epoch
                save_checkpoint(name, epoch, val_metrics)
                if name == 'best_loss':
                    save_checkpoint('best', epoch, val_metrics)
        save_checkpoint('last', epoch, val_metrics)
        stop = stopping.update(val_metrics['loss'])
        report['epochs'].append({'epoch': epoch, 'train': train_metrics, 'validation': val_metrics})
        report.update(best_epoch=best_epochs['best_loss'], best_validation_loss=best_values['best_loss'],
                      best_epochs=best_epochs.copy(), bad_epochs=stopping.bad_epochs,
                      elapsed_seconds=time.perf_counter() - started)
        plot_curves(args.output_dir, report)
        epoch_seconds = time.perf_counter() - epoch_start
        report['epochs'][-1]['epoch_wall_seconds'] = epoch_seconds
        rows, bins = epoch_csv_rows(report)
        write_csv(args.output_dir / 'epochs.csv', rows)
        write_csv(args.output_dir / 'epoch_speed_bins.csv', bins)
        if epoch == 1:
            report['first_epoch_timing'] = {'train_seconds': train_metrics['seconds'],
                                           'validation_seconds': val_metrics['seconds'],
                                           'wall_seconds_including_artifacts': epoch_seconds,
                                           'train_pairs': len(train.initial), 'val_pairs': len(val.initial),
                                           'full_data': bool(args.full_training) if uses_history else
                                                        (len(train.initial), len(val.initial)) == (366549, 70835)}
            write_json(args.output_dir / 'first_epoch_timing.json', report['first_epoch_timing'])
        write_json(args.output_dir / 'metrics.json', report)
        print('epoch {} | train={:.6g} val={:.6g} XY={:.6g} m moving={} | train {:.1f}s val {:.1f}s wall {:.1f}s | patience {}/{}'.format(
            epoch, train_metrics['loss'], val_metrics['loss'], val_metrics['xy_rmse_m'],
            val_metrics['moving_car_xy_rmse_m'], train_metrics['seconds'], val_metrics['seconds'],
            epoch_seconds, stopping.bad_epochs, args.patience), flush=True)
        if stop:
            report['status'] = 'early_stopped'
            break
    else:
        report['status'] = 'max_epochs_reached'
    report['finalization_status'] = 'running'
    write_json(args.output_dir / 'metrics.json', report)
    predictions = {'physical_ctrv': physical_predictions, 'neural_before': initial_predictions}
    metrics = {'physical_ctrv': physical, 'neural_before': initial_val}
    if frozen_v1 is not None:
        metrics['neural_v1'], predictions['neural_v1'] = baselines['neural_v1'], v1_predictions
    cache = {0: (initial_val, initial_predictions)}
    for name in [*best_criteria, 'last']:
        checkpoint = torch.load(args.output_dir / (name + '.pt'), map_location='cpu', weights_only=True)
        checkpoint_epoch = checkpoint['epoch']
        if checkpoint_epoch not in cache:
            model.load_state_dict(checkpoint['model_state_dict'])
            cache[checkpoint_epoch] = evaluate(
                model, solver, val, args.batch_size, scales, collect_predictions=True,
                progress_every=args.log_every_batches, label='Final ' + name)
        values, prediction = cache[checkpoint_epoch]
        for field in ('loss', 'xy_rmse_m'):
            if not np.isclose(values[field], checkpoint['validation'][field], rtol=1e-10, atol=1e-12):
                raise RuntimeError('Checkpoint metric reproduction failed: ' + name)
        metrics[name], predictions[name] = values, prediction
    source_rows = np.arange(len(val.initial)) if val_indices is None else np.array(val_indices)
    audit = {}
    if args.val_data is not None:
        with np.load(args.val_data, allow_pickle=False) as archive:
            for key in ('instance_tokens', 'initial_annotation_tokens', 'target_annotation_tokens'):
                if key in archive:
                    audit[key] = archive[key][source_rows]
    final_comparison(args.output_dir, val, predictions, metrics, source_rows, audit)
    report['finalization_status'] = 'complete'
    report['elapsed_seconds'] = time.perf_counter() - started
    write_json(args.output_dir / 'metrics.json', report)
    if uses_history:
        from ctmot.training.reporting import write_history_readme
        write_history_readme(args.output_dir, config, report, metrics)
    print('Saved {} | {} | best epochs {}'.format(args.output_dir, report['status'], best_epochs), flush=True)


if __name__ == '__main__':
    main()

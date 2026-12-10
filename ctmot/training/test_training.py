"""Small deterministic checks: python -m unittest ctmot.training.test_training -v"""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from ctmot.models import NeuralCTRVDynamics
from ctmot.solvers import RKF45
from ctmot.training.reporting import Diagnostics, EarlyStopping, SPEED_BINS
from ctmot.training.train import (build_parser, physical_ctrv, predict_batch, residual,
                                 run_epoch, toy_pairs)


class TrainingDiagnosticsTests(unittest.TestCase):
    def test_weighted_loss_and_speed_boundaries(self):
        speeds = np.array([0., .5, 2., 5., 10., 20.])
        errors = np.arange(54, dtype=float).reshape(6, 9) / 10
        scales = np.array([1., 1., 1., .1, .1])
        accumulator = Diagnostics(scales)
        accumulator.add(errors[:2], speeds[:2], dict(nfev=12, accepted_steps=1, rejected_steps=1), 12.)
        accumulator.add(errors[2:], speeds[2:], dict(nfev=6, accepted_steps=1, rejected_steps=0), 3.)
        m = accumulator.finish()
        expected = np.mean((errors[:, [0, 1, 6, 7, 8]] / scales)**2)
        self.assertAlmostEqual(m['loss'], expected)
        self.assertAlmostEqual(sum(v['total_loss_contribution'] for v in m['states'].values()), expected)
        self.assertAlmostEqual(m['xy_rmse_m'], np.sqrt(np.mean((errors[:, :2]**2).sum(1))))
        self.assertEqual(m['moving']['count'], 5)
        self.assertEqual(m['stationary']['count'], 1)
        self.assertEqual(sum(b['count'] for b in m['speed_bins'].values()), 6)
        self.assertTrue(all(m['speed_bins'][b[2]]['count'] == 1 for b in SPEED_BINS))
        self.assertEqual(m['solver']['forward_nfe'], 18)
        self.assertEqual(m['gradient']['clipped_batches'], 1)
        self.assertEqual(m['gradient']['preclip_norm_mean'], 7.5)
        self.assertIsNone(m['states']['z']['normalized_mse'])
        # Checkpoints must support torch.load(weights_only=True).
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'm.pt'
            torch.save(m, path)
            self.assertEqual(torch.load(path, weights_only=True)['loss'], m['loss'])

    def test_early_stopping_strict_patience_and_reset(self):
        stopping = EarlyStopping(1., 10)
        for _ in range(9):
            self.assertFalse(stopping.update(1.))
        self.assertTrue(stopping.update(1.))
        self.assertFalse(stopping.update(.9))
        self.assertEqual(stopping.bad_epochs, 0)
        self.assertFalse(stopping.update(.95))
        self.assertEqual(stopping.best, .9)

    def test_diagnostics_leave_original_training_update_identical(self):
        torch.manual_seed(42)
        model = NeuralCTRVDynamics()
        reference = copy.deepcopy(model)
        pairs = toy_pairs(9, 3, 'train')
        scales = torch.tensor([1., 1., 1., .1, .1], dtype=torch.float64)
        optimizer = torch.optim.Adam(model.parameters(), lr=.003)
        ref_optimizer = torch.optim.Adam(reference.parameters(), lr=.003)
        generator = torch.Generator().manual_seed(42)
        ref_generator = torch.Generator().manual_seed(42)
        m = run_epoch(model, RKF45(), pairs, 4, scales, optimizer, generator)
        order = torch.randperm(9, generator=ref_generator).numpy()
        expected_loss = 0.
        for start in range(0, 9, 4):
            idx = order[start:start+4]
            x = torch.tensor(pairs.initial[idx]); target = torch.tensor(pairs.target[idx])
            dt = torch.tensor((pairs.query_timestamps_us[idx]-pairs.timestamps_us[idx])*1e-6)
            predicted = predict_batch(reference, RKF45(), x, dt)
            loss = ((residual(predicted, target)/scales)**2).mean()
            ref_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reference.parameters(), 10., error_if_nonfinite=True)
            ref_optimizer.step()
            expected_loss += loss.item()*len(idx)
        self.assertAlmostEqual(m['loss'], expected_loss/9, places=14)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, reference.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(m['count'], 9)  # The final short batch is not dropped.
        self.assertEqual(m['gradient']['measured_batches'], 3)

    def test_physical_and_ode_match_except_original_tiny_yaw_approximation(self):
        pairs = toy_pairs(4, 5, 'val')
        pairs.initial[:, 8] = [0., .0005, .01, -.1]
        dt = (pairs.query_timestamps_us-pairs.timestamps_us)*1e-6
        physical = physical_ctrv(pairs.initial, dt)
        model = NeuralCTRVDynamics()
        with torch.no_grad():
            ode = predict_batch(model, RKF45(), torch.tensor(pairs.initial), torch.tensor(dt)).numpy()
        np.testing.assert_allclose(ode[[0, 2, 3]], physical[[0, 2, 3]], rtol=0, atol=1e-8)
        self.assertGreater(np.linalg.norm(ode[1, :2]-physical[1, :2]), 1e-7)

    def test_empty_speed_groups_are_null(self):
        m = run_epoch(NeuralCTRVDynamics(), RKF45(), toy_pairs(3, 4, 'val'), 2,
                      torch.tensor([1., 1., 1., .1, .1], dtype=torch.float64))
        self.assertIsNone(m['stationary_car_xy_rmse_m'])
        self.assertIsNone(m['gradient']['preclip_norm_mean'])
        self.assertEqual(m['moving']['count'], 3)
        json.dumps(m, allow_nan=False)

    def test_full_protocol_rejects_subsampling_or_changed_learning_rate(self):
        with tempfile.TemporaryDirectory() as root:
            common = [sys.executable, '-m', 'ctmot.training.train', '--device', 'cpu',
                      '--full-training', '--train-data', 'unused.npz', '--val-data', 'unused.npz',
                      '--output-dir', root]
            for options in (['--max-train-pairs', '128'], ['--lr', '.01'], ['--epochs', '81']):
                result = subprocess.run(common+options, text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('unchanged V1 conditions', result.stderr)
        defaults = build_parser().parse_args(['--toy', '--output-dir', 'unused'])
        self.assertEqual((defaults.epochs, defaults.patience, defaults.batch_size), (80, 10, 64))

    def test_end_to_end_early_stop_checkpoint_and_artifacts(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)/'run'
            result = subprocess.run([sys.executable, '-m', 'ctmot.training.train',
                '--toy', '--device', 'cpu', '--epochs', '5', '--patience', '2', '--lr', '1e-300',
                '--toy-train-size', '4', '--toy-val-size', '4', '--output-dir', str(output)],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((output/'metrics.json').read_text())
            self.assertEqual(report['status'], 'early_stopped')
            self.assertEqual(report['finalization_status'], 'complete')
            self.assertEqual(len(report['epochs']), 2)
            for name in ('best', 'best_loss', 'best_xy', 'best_moving_xy', 'last'):
                checkpoint = torch.load(output/(name+'.pt'), weights_only=True)
                self.assertEqual(checkpoint['epoch'], 2 if name == 'last' else 0)
            for name in ('epochs.csv', 'epoch_speed_bins.csv', 'baselines.json',
                         'comparison.csv', 'comparison.json', 'comparison_scenes.csv',
                         'degraded_cases.csv', 'final_predictions.npz', 'analysis.txt',
                         'learning_curves.png', 'comparison.png', 'speed_bins.png',
                         'learning_curves.pdf', 'comparison.pdf', 'speed_bins.pdf'):
                self.assertTrue((output/name).stat().st_size > 0, name)
            self.assertFalse(report['first_epoch_timing']['full_data'])


if __name__ == '__main__':
    unittest.main()

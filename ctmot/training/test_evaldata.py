"""Common benchmark contracts, existing evaluator equivalence, artifact-only tracking."""
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ctmot.models import NeuralCTRVDynamics
from ctmot.models.history_dynamics import HistoryConditionedCTRVDynamics
from ctmot.solvers import RKF45
from ctmot.training.extract_nuscenes import extract_history_pairs, write_pairs
from ctmot.training.test_history_training import annotation_fixture
from ctmot.training.train import run_epoch, physical_ctrv
from ctmot.training.extract_evaldata import (common_data, motion_groups, evaluate, prediction_metrics,
    make_model, select_cases, tracking_rows, read, ROOT, sha256)


class EvalDataTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.tables, self.scenes = annotation_fixture('val')
        self.pairs, self.audit, _ = extract_history_pairs(self.tables, self.scenes, 'val', 1.)
        self.settings = read(ROOT/'ctmot/training/evaldata_config.yaml')

    def prepare_data(self, root):
        path = root/'pairs.npz'; write_pairs(path, self.pairs, self.audit)
        version = root/'dataset/v1.0-trainval'; version.mkdir(parents=True)
        for name in ('scene', 'sample'):
            rows = [dict(value, token=token) for token, value in self.tables[name].items()]
            (version/(name+'.json')).write_text(json.dumps(rows))
        return path, version.parent

    def test_common_identity_timestamps_and_immutable_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            path, data = self.prepare_data(Path(directory)); before = sha256(path)
            pairs, common = common_data(path, data, 2, 42, 3)
            _, repeated = common_data(path, data, 2, 42, 3)
            np.testing.assert_array_equal(common['sample_id'], repeated['sample_id'])
            np.testing.assert_array_equal(common['source_state'], self.pairs.initial[common['source_row']])
            self.assertEqual(len(set(common['sample_id'])), 2)
            for source, target in zip(common['source_sample_token'], common['target_sample_token']):
                self.assertEqual(self.tables['sample'][source]['next'], target)
            self.assertEqual(sha256(path), before)
            with self.assertRaisesRegex(ValueError, 'Expected 66589'):
                common_data(path, data, None, 42, 66589)

    def test_neural_metrics_match_existing_training_evaluator(self):
        p = self.pairs; device = torch.device('cpu'); solver = RKF45(1e-5, 1e-7, .05)
        dt = (p.query_timestamps_us-p.timestamps_us)*1e-6
        scales = torch.tensor([1., 1., 1., .1, .1], dtype=torch.float64)
        for kind, model in [('neural_ode_v1', NeuralCTRVDynamics()),
                             ('neural_ode_v2', HistoryConditionedCTRVDynamics())]:
            with torch.no_grad():
                model.output.bias.copy_(torch.tensor([.2, -.03]))
            model.requires_grad_(False)
            expected, predictions = run_epoch(model, solver, p, 2, scales, collect_predictions=True)
            with contextlib.redirect_stdout(io.StringIO()):
                actual, used, cost, timing, batches = evaluate(dict(name=kind, kind=kind), model,
                    solver, p.initial, dt, p.history_context, device, 2, .5, 1, 2)
            np.testing.assert_array_equal(actual, predictions)
            np.testing.assert_array_equal(used, dt)
            measured = prediction_metrics(actual, p.target, p.initial[:, 6])
            for key in ('loss', 'xy_rmse_m', 'speed_rmse_m_s', 'yaw_rmse_rad', 'yaw_rate_rmse_rad_s'):
                self.assertAlmostEqual(measured[key], expected[key], places=12)
            self.assertEqual(cost['nfe_mean_batch'], expected['solver']['forward_nfe_per_batch'])
            self.assertEqual(cost['accepted_steps'], expected['solver']['accepted_steps'])
            self.assertEqual(timing['repeat_prediction_max_abs_difference'], 0)
            self.assertEqual(batches['nfev'].shape, (2, 2))
            self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_nominal_actual_and_existing_zero_ode(self):
        p = self.pairs; dt = (p.query_timestamps_us-p.timestamps_us)*1e-6
        with contextlib.redirect_stdout(io.StringIO()):
            for kind in ('vanilla_ctrv', 'physical_ctrv'):
                y, used, cost, _, _ = evaluate(dict(name=kind, kind=kind), None, RKF45(),
                    p.initial, dt, p.history_context, torch.device('cpu'), 2, .5, 0, 1)
                expected = np.full(3, .5) if kind == 'vanilla_ctrv' else dt
                np.testing.assert_array_equal(used, expected)
                np.testing.assert_array_equal(y, physical_ctrv(p.initial, expected))
                self.assertEqual(cost['nfe_mean_batch'], 0)
        model, info = make_model(dict(kind='physical_ctrv_ode'), torch.device('cpu'))
        self.assertEqual(int(torch.count_nonzero(model.output.weight)), 0)
        self.assertIsNone(info['checkpoint'])
        with self.assertRaisesRegex(ValueError, 'no new motion model'):
            make_model(dict(kind='physical_ctra'), torch.device('cpu'))

    def test_group_boundaries_counts_and_empty_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            path, data = self.prepare_data(Path(directory))
            _, common = common_data(path, data, None, 42, 3)
        original = copy.deepcopy(common)
        common['source_state'][:, 6] = [1., 2., 3.]
        span = .5*(common['history_context'][:, 2]+common['actual_prediction_delta_t_s'])
        common['gt_target_state'][:, 6] = common['source_state'][:, 6]+span*np.array([-.6, 0., .6])
        derived, masks = motion_groups(common, self.settings['motion_groups'])
        self.assertEqual(derived['acceleration_group'].tolist(), ['decelerating', 'constant_speed', 'accelerating'])
        for group in ('acceleration_group', 'turning_group', 'yaw_rate_group', 'speed_bin_m_s', 'actual_delta_t_bin_s'):
            self.assertEqual(sum(int(mask.sum()) for name, _, mask in masks if name == group), 3)
        empty = prediction_metrics(np.zeros((0, 9)), np.zeros((0, 9)), np.zeros(0))
        self.assertEqual(empty['sample_count'], 0); self.assertIsNone(empty['loss'])
        np.testing.assert_array_equal(common['history_context'], original['history_context'])

    def test_balanced_case_selection_and_forward_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path, data = self.prepare_data(Path(directory))
            p, common = common_data(path, data, None, 42, 3)
        derived, _ = motion_groups(common, self.settings['motion_groups']); common.update(derived)
        common['actual_nominal_delta_t_difference_s'] = common['actual_prediction_delta_t_s']-.5
        errors = dict(neural_ode_v2=np.array([.1, 1., .4]), neural_ode_v1=np.array([1., .1, .3]),
                      physical_ctrv=np.array([.8, .2, .5]))
        a = select_cases(common, errors, 42, 1); b = select_cases(common, errors, 42, 1)
        self.assertEqual(a, b)
        self.assertEqual(a['cases']['v2_improves_both'][0]['sample_index'], 0)
        self.assertEqual(a['cases']['v2_worsens_both'][0]['sample_index'], 1)
        with patch('ctmot.training.extract_evaldata.predict_batch', side_effect=RuntimeError('max steps')):
            with self.assertRaisesRegex(RuntimeError, 'no samples dropped'):
                evaluate(dict(name='v2', kind='neural_ode_v2'), HistoryConditionedCTRVDynamics(), RKF45(),
                    p.initial, common['actual_prediction_delta_t_s'], p.history_context, torch.device('cpu'), 2, .5, 0, 1)

    def test_saved_tracking_not_available_and_operating_points(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = dict(amota=.7, ids=9., label_metrics=dict(amota={'car': .8}, ids={'car': 4.}))
            (root/'metrics_summary.json').write_text(json.dumps(summary))
            (root/'metrics_details.json').write_text(json.dumps({'car': {'mota': [.2, .4], 'confidence': [.1, .3]}}))
            (root/'provenance.json').write_text(json.dumps({'result_sha256': 'saved_result_hash'}))
            (root/'diagnostic.json').write_text(json.dumps(dict(threshold=.25,
                inputs=dict(source_sha256={'X':'saved_result_hash'}),
                totals={'X':dict(ids=5, frag=2, fp=6, fn=8)})))
            specs = [dict(name='saved', model_family='neural_ode_v1', evaluation_dir=str(root), conditions='test',
                          diagnostic=str(root/'diagnostic.json'), diagnostic_key='X'),
                     dict(name='missing', model_family='neural_ode_v2', evaluation_dir=None, conditions='absent')]
            rows, proofs = tracking_rows(specs, {})
            official = next(r for r in rows if r['tracking_variant'] == 'saved' and r['class_name'] == 'car' and r['policy'] == 'official')
            diagnostic = next(r for r in rows if r['policy'] == 'diagnostic_common_b0')
            self.assertEqual(official['ids'], 4); self.assertEqual(official['score_threshold'], .3)
            self.assertEqual(diagnostic['ids'], 5); self.assertIsNone(diagnostic['amota'])
            missing = [r for r in rows if r['tracking_variant'] == 'missing']
            self.assertEqual(len(missing), 8); self.assertTrue(all(r['status'] == 'not_available' and r['ids'] is None for r in missing))

    def test_cli_artifacts_and_checkpoint_class_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); data, dataset = self.prepare_data(root)
            config = copy.deepcopy(self.settings); config['tracking_sources'] = []
            config['models'] = [s for s in config['models'] if s['kind'] in ('vanilla_ctrv', 'physical_ctrv_ode')]
            config_path = root/'config.json'; config_path.write_text(json.dumps(config))
            output = root/'export'
            command = [sys.executable, '-m', 'ctmot.training.extract_evaldata', '--config', str(config_path),
                '--data', str(data), '--dataroot', str(dataset), '--expected-pairs', '3', '--output-dir', str(output),
                '--device', 'cpu', '--batch-size', '2', '--warmup-batches', '0', '--repeats', '1', '--latency-samples', '1']
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(read(output/'manifest.json')['status'], 'complete')
            for filename in ('manifest.json', 'prediction_summary.csv', 'prediction_samples.npz',
                             'motion_group_summary.csv', 'tracking_summary.csv', 'selected_cases.json', 'README.md', 'single_object_latency.csv'):
                self.assertGreater((output/filename).stat().st_size, 0)
            with np.load(output/'prediction_samples.npz', allow_pickle=False) as archive:
                self.assertEqual(archive['vanilla_ctrv__batch_nfev'].shape, (1, 2))
                self.assertEqual(archive['physical_ctrv_ode__predicted_target_state'].shape, (3, 9))
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0); self.assertIn('new/empty', result.stderr)
            checkpoint = root/'wrong_class.pt'
            torch.save(dict(model_class='NeuralCTRVDynamics', model_state_dict={}, hidden_dim=32), checkpoint)
            with self.assertRaisesRegex(ValueError, 'model class'):
                make_model(dict(kind='neural_ode_v2', checkpoint=str(checkpoint)), torch.device('cpu'))
            for version, frame, kind, wrong in (
                    ('v2', 'global', 'neural_ode_v2', 'neural_ode_v2_1'),
                    ('v2.1', 'first_observed_heading', 'neural_ode_v2_1', 'neural_ode_v2')):
                checkpoint = root / (version+'.pt')
                torch.save(dict(model_class='HistoryConditionedCTRVDynamics',
                                model_state_dict=HistoryConditionedCTRVDynamics().state_dict(),
                                hidden_dim=32, epoch=1, config=dict(model_version=version,
                                training_coordinate_frame=frame)), checkpoint)
                _, info = make_model(dict(kind=kind, checkpoint=str(checkpoint)), torch.device('cpu'))
                self.assertEqual(info['model_version'], version)
                with self.assertRaisesRegex(ValueError, 'Checkpoint version'):
                    make_model(dict(kind=wrong, checkpoint=str(checkpoint)), torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()

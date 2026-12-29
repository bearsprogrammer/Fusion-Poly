"""V2 model/data contracts and V1 compatibility. No real-data full run here."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from nuscenes.utils.splits import create_splits_scenes

from ctmot.models import NeuralCTRVDynamics
from ctmot.models.history_dynamics import HistoryConditionedCTRVDynamics
from ctmot.solvers import RKF45
from ctmot.training.extract_nuscenes import extract_pairs, extract_history_pairs, write_pairs
from ctmot.training.train import (load_pairs, predict_batch, run_epoch, subset_pairs,
                                 toy_pairs, transform_ctrv9, validate_v2_full_data)


def annotation_fixture(split='train'):
    """Unequal real-time gaps, independently specified geometry, wrapped headings."""
    scene_name = create_splits_scenes()[split][0]
    times = np.array([0, 400000, 950000, 1250000, 1800000, 2300000], dtype=np.int64) + 1542799700000000
    samples, annotations = {}, {}
    yaw = [3.1, -3.12, -3.0, -2.9, -2.85, -2.7]
    for i, timestamp in enumerate(times):
        sample, token = 's'+str(i), 'a'+str(i)
        samples[sample] = dict(token=sample, timestamp=int(timestamp), scene_token='scene',
                               prev='s'+str(i-1) if i else '', next='s'+str(i+1) if i < 5 else '')
        annotations[token] = dict(token=token, sample_token=sample, instance_token='instance',
            translation=[float(i*i), float(i), .5], size=[2., 4., 1.5],
            rotation=[np.cos(yaw[i]/2), 0., 0., np.sin(yaw[i]/2)],
            prev='a'+str(i-1) if i else '', next='a'+str(i+1) if i < 5 else '')
    tables = dict(scene={'scene': dict(name=scene_name)}, sample=samples, sample_annotation=annotations,
                  instance={'instance': dict(category_token='category')},
                  category={'category': dict(name='vehicle.car')})
    return tables, [scene_name]


class HistoryDynamicsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = HistoryConditionedCTRVDynamics()
        self.solver = RKF45(1e-5, 1e-7, .05)
        self.initial = torch.tensor(toy_pairs(4, 3, 'train').initial)
        self.dt = torch.tensor([.3, .4, .6, .55], dtype=torch.float64)
        self.context = torch.tensor([[1., .1, .5], [2., -.1, .45], [3., .2, .6], [4., 0., .4]])
        self.context = self.context.to(torch.float64)

    def test_first_heading_axes_and_inverse(self):
        first = torch.tensor([[10., 20., 3., np.pi/2],
                              [10., 20., 3., 3*np.pi/4]], dtype=torch.float64)
        states = torch.tensor([[9., 22., 4., 2., 4., 1.5, 6., np.pi/2, .15],
                               [10., 20., 3., 2., 4., 1.5, 0., -3*np.pi/4, -.2]],
                              dtype=torch.float64)
        expected = states.clone()
        expected[:, :3] = torch.tensor([[2., 1., 1.], [0., 0., 0.]])
        expected[:, 7] = torch.tensor([0., np.pi/2], dtype=torch.float64)
        local = transform_ctrv9(states, first)
        torch.testing.assert_close(local, expected, rtol=0, atol=1e-14)
        torch.testing.assert_close(transform_ctrv9(local, first, to_global=True),
                                   states, rtol=0, atol=1e-14)

    def test_architecture_initialization_and_analytic_ctrv(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 258)
        self.assertEqual(tuple(self.model.hidden.weight.shape), (32, 5))
        self.assertTrue(all(p.dtype == torch.float64 for p in self.model.parameters()))
        self.assertEqual(int(torch.count_nonzero(self.model.output.weight)), 0)
        self.assertEqual(int(torch.count_nonzero(self.model.output.bias)), 0)
        result = predict_batch(self.model, self.solver, self.initial, self.dt, history_context=self.context)
        reference = predict_batch(NeuralCTRVDynamics(), self.solver, self.initial, self.dt)
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
        # Independent closed-form continuous CTRV, without baseline's tiny-omega shortcut.
        x = self.initial.numpy(); dt = self.dt.numpy(); omega = x[:, 8]; yaw = x[:, 7]
        expected = x.copy()
        expected[:, 0] += x[:, 6]/omega * (np.sin(yaw+omega*dt)-np.sin(yaw))
        expected[:, 1] += x[:, 6]/omega * (np.cos(yaw)-np.cos(yaw+omega*dt))
        expected[:, 7] += omega*dt
        np.testing.assert_allclose(result.detach().numpy(), expected, rtol=0, atol=1e-8)
        translated = self.initial.clone(); translated[:, :3] += torch.tensor([30., -10., 3.])
        moved = predict_batch(self.model, self.solver, translated, self.dt, history_context=self.context)
        torch.testing.assert_close(moved[:, :3]-result[:, :3],
                                   torch.tensor([30., -10., 3.], dtype=torch.float64).expand(4, 3))

    def test_current_features_evolve_and_context_is_fixed(self):
        with torch.no_grad():
            self.model.output.bias.copy_(torch.tensor([.8, .1]))
        observed = []
        hook = self.model.hidden.register_forward_pre_hook(lambda module, args: observed.append(args[0].detach().clone()))
        before = self.context.clone()
        result, stats = predict_batch(self.model, self.solver, self.initial, self.dt, True, self.context)
        hook.remove()
        self.assertEqual(result.shape, (4, 9))
        self.assertEqual(stats['nfev'], len(observed))
        for features in observed:
            torch.testing.assert_close(features[:, 2:], before, rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(features[:, 0], observed[0][:, 0]) for features in observed))
        self.assertTrue(any(not torch.equal(features[:, 1], observed[0][:, 1]) for features in observed))
        torch.testing.assert_close(self.context, before, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, 'requires finite causal'):
            predict_batch(self.model, self.solver, self.initial, self.dt)

    def test_history_affects_gradients_updates_and_expressiveness(self):
        initial = self.initial[:1].repeat(2, 1)
        context = self.context[:2]
        with torch.no_grad():
            self.model.hidden.weight.zero_(); self.model.hidden.bias.zero_()
            self.model.hidden.weight[0, 2] = 1.
            self.model.output.weight[0, 0] = 1.
        derivative = self.model(0., initial, context)
        self.assertNotEqual(derivative[0, 6].item(), derivative[1, 6].item())
        fresh = HistoryConditionedCTRVDynamics()
        optimizer = torch.optim.Adam(fresh.parameters(), lr=.003)
        history_weights = fresh.hidden.weight[:, 2:].detach().clone()
        for _ in range(2):
            prediction = predict_batch(fresh, self.solver, initial, self.dt[:2], history_context=context)
            loss = ((prediction[:, 6] - initial[:, 6] - 1.)**2).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        self.assertGreater(fresh.hidden.weight.grad[:, 2:].abs().sum().item(), 0.)
        self.assertFalse(torch.equal(history_weights, fresh.hidden.weight[:, 2:]))


class HistoryDatasetTests(unittest.TestCase):
    def test_four_keyframes_actual_time_wrap_and_v1_target_consistency(self):
        tables, scenes = annotation_fixture()
        v1, _, _ = extract_pairs(tables, scenes, 'train', 1.)
        pairs, audit, report = extract_history_pairs(tables, scenes, 'train', 1., model_version='v2.1')
        global_pairs, _, _ = extract_history_pairs(tables, scenes, 'train', 1.)
        self.assertIsNone(global_pairs.first_observed_pose)
        np.testing.assert_array_equal(global_pairs.initial, pairs.initial)
        np.testing.assert_array_equal(global_pairs.target, pairs.target)
        self.assertEqual(len(pairs.initial), 3)
        self.assertEqual(report['car_anchors_considered'], report['pairs']+report['excluded_samples'])
        np.testing.assert_array_equal(pairs.initial, v1.initial[1:])
        np.testing.assert_array_equal(pairs.target, v1.target[1:])
        self.assertAlmostEqual(pairs.history_context[0, 0], np.sqrt(2)/.4)
        self.assertAlmostEqual(pairs.history_context[0, 1], ((-3.12-3.1+np.pi)%(2*np.pi)-np.pi)/.4)
        self.assertAlmostEqual(pairs.history_context[0, 2], .55)
        self.assertAlmostEqual((pairs.query_timestamps_us[0]-pairs.timestamps_us[0])*1e-6, .3)
        self.assertEqual(audit['history_previous_annotation_tokens'][0], 'a0')
        np.testing.assert_allclose(pairs.first_observed_pose[0], [0., 0., .5, 3.1])
        np.testing.assert_allclose(pairs.first_observed_pose[1], [1., 1., .5, -3.12])
        # Alter ONLY last future target. No source/context row can depend on it.
        changed = copy.deepcopy(tables)
        changed['sample_annotation']['a5']['translation'][0] += 10
        modified, _, _ = extract_history_pairs(changed, scenes, 'train', 1., model_version='v2.1')
        np.testing.assert_array_equal(pairs.initial, modified.initial)
        np.testing.assert_array_equal(pairs.history_context, modified.history_context)
        np.testing.assert_array_equal(pairs.first_observed_pose, modified.first_observed_pose)
        self.assertFalse(np.array_equal(pairs.target, modified.target))
        broken = copy.deepcopy(tables)
        broken['instance']['other'] = dict(category_token='category')
        broken['sample_annotation']['a0']['instance_token'] = 'other'
        with self.assertRaisesRegex(ValueError, 'Broken .*chain'):
            extract_history_pairs(broken, scenes, 'train', 1.)

    def test_npz_contract_subset_leakage_and_timestamp_guard(self):
        tables, scenes = annotation_fixture()
        pairs, audit, _ = extract_history_pairs(tables, scenes, 'train', 1., model_version='v2.1')
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'train_pairs.npz'
            write_pairs(path, pairs, audit)
            with np.load(path) as archive:
                self.assertEqual(archive['model_version'].item(), 'v2.1')
            loaded = load_pairs(path, 'train')
            np.testing.assert_array_equal(loaded.history_context, pairs.history_context)
            np.testing.assert_array_equal(loaded.first_observed_pose, pairs.first_observed_pose)
            subset, idx = subset_pairs(loaded, 2, 42)
            subset.validate()
            np.testing.assert_array_equal(subset.history_context, pairs.history_context[idx])
            np.testing.assert_array_equal(subset.first_observed_pose, pairs.first_observed_pose[idx])
            with self.assertRaisesRegex(ValueError, 'outside the official'):
                load_pairs(path, 'val')
            loaded.history_context[0, 2] = .3  # Incorrectly using prediction horizon.
            with self.assertRaisesRegex(ValueError, 'History delta_t'):
                loaded.validate()

    def test_train_and_validation_use_first_heading_frame(self):
        tables, scenes = annotation_fixture()
        pairs, _, _ = extract_history_pairs(tables, scenes, 'train', 1., model_version='v2.1')
        model = HistoryConditionedCTRVDynamics()
        solver = RKF45(1e-5, 1e-7)
        scales = torch.tensor([1., 1., 1., .1, .1], dtype=torch.float64)
        global_metrics, expected = run_epoch(model, solver, pairs, 3, scales, collect_predictions=True)
        seen = []
        hook = model.register_forward_pre_hook(lambda module, args: seen.append(args[1].detach().clone()))
        local_metrics, actual = run_epoch(model, solver, pairs, 3, scales, collect_predictions=True,
                                          first_heading_frame=True)
        hook.remove()
        # In the first row A=(0,0) at heading 3.1, while source C=(4,2).
        c, s = np.cos(3.1), np.sin(3.1)
        torch.testing.assert_close(seen[0][0, [0, 1, 7]],
                                   torch.tensor([4*c + 2*s, -4*s + 2*c, 2*np.pi - 6.1]),
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual[:, :7], expected[:, :7], rtol=0, atol=1e-7)
        np.testing.assert_allclose(np.cos(actual[:, 7]), np.cos(expected[:, 7]), rtol=0, atol=1e-7)
        np.testing.assert_allclose(np.sin(actual[:, 7]), np.sin(expected[:, 7]), rtol=0, atol=1e-7)
        self.assertAlmostEqual(local_metrics['loss'], global_metrics['loss'], places=7)
        optimizer = torch.optim.Adam(model.parameters(), lr=.003)
        original = model.output.weight.detach().clone()
        run_epoch(model, solver, pairs, 3, scales, optimizer, first_heading_frame=True)
        self.assertFalse(torch.equal(original, model.output.weight))
        pairs.first_observed_pose = None
        with self.assertRaisesRegex(ValueError, 'requires first_observed_pose'):
            run_epoch(model, solver, pairs, 3, scales, first_heading_frame=True)

    def test_full_protocol_uses_manifest_and_rejects_subsets(self):
        tables, scenes = annotation_fixture()
        pairs, audit, summary = extract_history_pairs(tables, scenes, 'train', 1.)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'train_pairs.npz'; write_pairs(path, pairs, audit)
            import hashlib
            summary.update(scenes_requested=create_splits_scenes()['train'],
                           output_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            report = dict(model='v2', full_official_splits=True, dataset='nuscenes',
                          version='v1.0-trainval', max_gap_s=1., splits={'train': summary})
            manifest = path.with_name('extraction.json')
            manifest.write_text(json.dumps(report))
            # One split for this small fixture; production main always verifies both.
            validate_v2_full_data([path], [pairs])
            with self.assertRaisesRegex(ValueError, 'hash-matched v2.1'):
                validate_v2_full_data([path], [pairs], 'v2.1')
            report['full_official_splits'] = False; manifest.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'complete official'):
                validate_v2_full_data([path], [pairs])

    def test_checkpoint_reload_v1_reference_and_failure_logging(self):
        tables, scenes = annotation_fixture()
        pairs, _, _ = extract_history_pairs(tables, scenes, 'train', 1.)
        model = HistoryConditionedCTRVDynamics(); solver = RKF45(1e-5, 1e-7)
        scales = torch.tensor([1., 1., 1., .1, .1], dtype=torch.float64)
        optimizer = torch.optim.Adam(model.parameters(), lr=.003)
        run_epoch(model, solver, pairs, 2, scales, optimizer, torch.Generator().manual_seed(42))
        expected, predicted = run_epoch(model, solver, pairs, 2, scales, collect_predictions=True)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'v2.pt'; torch.save(model.state_dict(), path)
            restored = HistoryConditionedCTRVDynamics(); restored.load_state_dict(torch.load(path, weights_only=True))
            metrics, actual = run_epoch(restored, solver, pairs, 2, scales, collect_predictions=True)
            self.assertEqual(metrics['loss'], expected['loss'])
            np.testing.assert_array_equal(actual, predicted)
            original = NeuralCTRVDynamics()
            first, a = run_epoch(original, solver, pairs, 2, scales, collect_predictions=True)
            pairs.history_context[:, :2] += 3.
            second, b = run_epoch(original, solver, pairs, 2, scales, collect_predictions=True)
            np.testing.assert_array_equal(a, b)  # Frozen V1 ignores history on the same rows.
            failure = Path(root)/'failure.json'
            with patch('ctmot.training.train.predict_batch', side_effect=RuntimeError('solver maxsteps')):
                with self.assertRaisesRegex(RuntimeError, 'maxsteps'):
                    run_epoch(model, solver, pairs, 2, scales, failure_path=failure)
            self.assertEqual(json.loads(failure.read_text())['kind'], 'solver_failure')


if __name__ == '__main__':
    unittest.main()

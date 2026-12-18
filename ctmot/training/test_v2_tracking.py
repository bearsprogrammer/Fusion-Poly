"""Causal history, V2 inference parity and forward flow derivatives."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
import yaml

from ctmot.main.ct_motion import CTMotionPrediction
from ctmot.models.history_dynamics import HistoryConditionedCTRVDynamics
from ctmot.solvers import RKF45
from ctmot.training.v2_tracking import CountingTracker, HistoryTracker, PosteriorHistory


def state(x=0., y=0., yaw=0., speed=4., omega=.15):
    return np.array([x, y, .5, 2., 4.5, 1.5, speed, yaw, omega], dtype=float)[:, None]


class V2HistoryTests(unittest.TestCase):
    def test_old_interval_wrap_and_future_independence(self):
        history = PosteriorHistory()
        history.append(state(0., 0., np.pi-.1), 1_000_000)
        history.append(state(3., 4., -np.pi+.1), 1_500_000)
        self.assertIsNone(history.context())
        history.append(state(8., 10., 1.2), 2_100_000)
        np.testing.assert_allclose(history.context(), (10., .4, .5), atol=1e-12)
        initial = history.context()
        history.append(state(20., 30., -1.4), 2_600_000)
        self.assertEqual(initial, (10., initial[1], .5))
        np.testing.assert_allclose(history.context()[0], np.hypot(5., 6.) / .6)
        with self.assertRaisesRegex(ValueError, 'increase'):
            history.append(state(), 2_500_000)

    def test_tracker_fallback_mid_miss_recreation_scene_and_separate_ids(self):
        root = Path(__file__).resolve().parents[2]
        config = yaml.safe_load((root / 'config/nusc_config_high.yaml').read_text())
        v1, v2 = Mock(), Mock()
        tracker = HistoryTracker(config, v1, v2)

        def original_advance(instance, data, stamp):
            instance.query_us = stamp
            instance.is_key_frame = data['key']
            instance.frame_id += 1
            instance.corrected.update(data['matches'])
            instance.valid_tras = {tid: SimpleNamespace(class_label=2, motion_management=SimpleNamespace(
                state=posterior, frame_objects={instance.frame_id: SimpleNamespace(update_state=posterior)}))
                for tid, posterior in data['states'].items()}

        tracker.frame_id = 0
        def event(stamp, key, posteriors, matches=(), first=False):
            tracker.advance(dict(is_first_frame=first, key=key, states=posteriors, matches=matches), stamp)

        with patch.object(CountingTracker, 'advance', autospec=True, side_effect=original_advance):
            event(1_000_000, True, {0: state(), 1: state(50.)}, first=True)
            tracker.predict_car(0, state(), 900_000)
            v1.predict.assert_called_once()
            event(1_400_000, True, {0: state(2.), 1: state(51.)}, (0, 1))
            event(2_000_000, True, {0: state(8.), 1: state(54.)}, (0, 1))
            before = tracker.histories[0].context()
            np.testing.assert_allclose(before, (5., 0., .4))
            np.testing.assert_allclose(tracker.histories[1].context(), (2.5, 0., .4))
            event(2_250_000, False, {0: state(500.), 1: state(800.)}, (0, 1))
            tracker.predict_car(0, state(500.), 2_000_000)
            self.assertEqual(v2.predict.call_args.kwargs['history_context'], before)
            event(2_500_000, True, {0: state(700.), 1: state(58.)}, (1,))
            self.assertIsNone(tracker.histories[0].context())
            tracker.predict_car(0, state(), 2_250_000)
            self.assertEqual(tracker.counters['fallback_after_miss_key'], 1)
            self.assertIsNotNone(tracker.histories[1].context())
            event(3_000_000, True, {0: state(10.), 2: state()}, (0,))
            self.assertNotIn(1, tracker.histories)
            self.assertFalse(tracker.histories[2].after_miss)
            self.assertEqual(len(tracker.histories[0].states), 1)
            event(3_500_000, True, {0: state(15.), 2: state()}, (0, 2))
            event(4_000_000, True, {0: state(20.), 2: state()}, (0, 2))
            self.assertEqual(tracker.histories[0].context(), (10., 0., .5))
            v2.predict.side_effect = RuntimeError('solver failure')
            calls = v1.predict.call_count
            with self.assertRaisesRegex(RuntimeError, 'solver failure'):
                tracker.predict_car(0, state(), 3_500_000)
            self.assertEqual(v1.predict.call_count, calls)
            event(5_000_000, True, {0: state()}, first=True)
            self.assertIsNone(tracker.histories[0].context())
            self.assertFalse(tracker.histories[0].after_miss)

    def test_direct_t3_flow_jacobian_and_covariance(self):
        model = HistoryConditionedCTRVDynamics(hidden_dim=6)
        generator = torch.Generator().manual_seed(12)
        with torch.no_grad():
            for param in model.parameters():
                param.copy_(torch.randn(param.shape, dtype=param.dtype, generator=generator) * .2)
        solver = RKF45(1e-4, 1e-6, .05)
        adapter = CTMotionPrediction(model, solver, 'variational')
        x = state(400., 1100., .7)
        history = (3.3, -.12, .49)
        context = torch.tensor(history, dtype=torch.float64)
        t0, tq = 1_530_000_000_100_000, 1_530_000_000_349_123
        dt = (tq - t0) * 1e-6

        def direct(initial):
            with torch.no_grad():
                local = torch.tensor(initial[:, 0], dtype=torch.float64)
                origin = local[:3].clone()
                local[:3] = 0.
                value, _ = solver.integrate(lambda t, y: model(t, y, context), local, dt)
                value[:3] += origin
                value[7] = torch.remainder(value[7] + np.pi, 2*np.pi) - np.pi
                return value.numpy()

        mean = direct(x)
        actual = adapter.predict(x, t0, tq, True, history_context=history)
        np.testing.assert_allclose(np.asarray(actual['state'])[:, 0], mean, atol=1e-9, rtol=0)
        f = np.asarray(actual['transition_jacobian'])
        eps = 1e-5
        basis = np.eye(9)[:, :, None]
        finite_difference = np.column_stack([(direct(x + eps * v) - direct(x - eps * v)) / (2*eps)
                                             for v in basis])
        np.testing.assert_allclose(f, finite_difference, rtol=1e-5, atol=2e-8)
        p = f @ np.diag(np.arange(1.,10.)) @ f.T + .1*np.eye(9)
        np.testing.assert_allclose(p, p.T, atol=1e-12, rtol=0)
        self.assertTrue(np.isfinite(p).all())
        self.assertGreater(np.linalg.eigvalsh(p).min(), 0.)
        self.assertEqual(actual['rhs_evaluations_total'], actual['solver']['nfev'])
        other = adapter.predict(x, t0, tq, True, history_context=(12., .8, .6))
        self.assertGreater(abs(np.asarray(other['state'])-np.asarray(actual['state'])).max(), 1e-5)
        repeated = adapter.predict(x, t0, tq, True, history_context=history)
        np.testing.assert_array_equal(actual['state'], repeated['state'])
        with self.assertRaisesRegex(ValueError, 'precedes'):
            adapter.predict(x, tq, t0, True, history_context=history)
        with self.assertRaisesRegex(ValueError, 'history_context'):
            adapter.predict(x, t0, tq, True, history_context=(np.nan, 0., .5))


if __name__ == '__main__':
    unittest.main()

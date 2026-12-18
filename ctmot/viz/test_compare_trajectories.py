"""Small temporary saved exports: correspondence, geometry and invalid overlays."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion

from ctmot.viz.prediction_data import EvaluationRun, Comparison, LAYOUT, model_styles, digest
from ctmot.viz.compare_trajectories import MotionViewer, state_object, view_transform, transform_points, box_edge_ribbons


def fixture(directory, order=(0, 1, 2), modify=None):
    directory.mkdir()
    source = np.zeros((3, 9), dtype=np.float64)
    source[:, :3] = [[1000, 2000, 1.], [1002, 2001, 1.], [1004, 2002, 1.]]
    source[:, 3:6] = [2., 4., 1.6]; source[:, 6] = 3.; source[:, 7] = .1
    history = source.copy(); history[:, 0] -= 1.5
    target = source.copy(); target[:, :2] += [1.2, 1.6]; target[:, 7] = -.1
    predicted = target.copy(); predicted[:, 0] += [1., .5, .1]; predicted[:, 7] = 2*np.pi-.08
    source_time = np.array([1000000, 1500000, 2000000], dtype=np.int64)
    values = dict(sample_id=np.array(['a', 'b', 'c']), scene_name=np.full(3, 'fixture-scene'),
        instance_token=np.full(3, 'instance'), source_sample_token=np.array(['s0', 's1', 's2']),
        target_sample_token=np.array(['s1', 's2', 's3']), source_timestamp_us=source_time,
        target_timestamp_us=source_time+500000, actual_prediction_delta_t_s=np.full(3, .5),
        source_state=source, gt_target_state=target, history_state=history,
        history_context=np.tile([3., 0., .5], (3, 1)),
        history_state_timestamps_us=np.column_stack([source_time-1000000, source_time-500000]),
        future_nn__predicted_target_state=predicted, future_nn__used_prediction_delta_t_s=np.full(3, .5),
        future_nn__xy_error_m=np.linalg.norm(predicted[:, :2]-target[:, :2], axis=1))
    if modify:
        modify(values)
    values = {key: value[list(order)] for key, value in values.items()}
    np.savez_compressed(directory/'prediction_samples.npz', model_names=np.array(['future_nn']),
                        state_layout=np.array(LAYOUT), **values)
    return directory


class PredictionViewerDataTests(unittest.TestCase):
    def test_stationary_gt_skips_displacement_and_keeps_pose(self):
        import open3d as o3d

        viewer = MotionViewer.__new__(MotionViewer)
        viewer.o3d = o3d
        viewer.widget = SimpleNamespace(scene=Mock())
        viewer.line_material = Mock()
        viewer.dot = Mock()
        viewer.add_boxes = Mock()
        viewer.flags = {'boxes': True}
        viewer.world_to_view = np.eye(4)
        state = np.array([17., -10., -.6, 2., 4., 1.6, 0., 0., 0.])
        viewer.draw_state_series('target_gt', np.array([1], dtype=np.int64),
                                 state[None], [0., 1., 0.], state[:3])
        self.assertEqual([call.args[0] for call in viewer.widget.scene.add_geometry.call_args_list],
                         ['target_gt_heading_0'])
        viewer.dot.assert_called_once()
        viewer.add_boxes.assert_called_once()

        # The same renderer path handles accumulated prediction edges. A valid
        # edge must survive even when the first two nodes are coincident.
        viewer.widget.scene.reset_mock()
        viewer.add_segments('trail', [[17., -10., -.6], [17., -10., -.6], [18., -10., -.6]],
                            [(0, 1), (1, 2)], [1., 0., 0.])
        viewer.widget.scene.add_geometry.assert_called_once()
        np.testing.assert_array_equal(np.asarray(viewer.widget.scene.add_geometry.call_args.args[1].lines),
                                      [[1, 2]])

    def test_unregistered_model_color_and_global_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = fixture(Path(temporary)/'run')
            comparison = Comparison(directory)
            before = digest(directory/'prediction_samples.npz')
            styles = model_styles(comparison.layers, {'models': {}})
            self.assertTrue(styles['future_nn']['visible'])
            self.assertEqual(styles, model_styles(comparison.layers, {}))
            result = comparison.predictions(0)[0]
            self.assertEqual(result['status'], 'available'); self.assertAlmostEqual(result['xy_error_m'], 1.)
            self.assertAlmostEqual(result['wrapped_yaw_error_rad'], .02)
            self.assertEqual(digest(directory/'prediction_samples.npz'), before)
            self.assertFalse(comparison.report(0)['time_range_enabled'])

    def test_alias_same_model_and_reordered_rows_use_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); comparison = Comparison(fixture(root/'base'))
            secondary = fixture(root/'other_checkpoint', order=(2, 0, 1))
            comparison.add_run('checkpoint_B', secondary, 'future_nn')
            for row in range(3):
                original, added = comparison.predictions(row)
                self.assertEqual(added['status'], 'available')
                np.testing.assert_array_equal(original['state'], added['state'])
            self.assertEqual(comparison.neighbors(0).tolist(), [0, 1, 2])
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                comparison.add_run('checkpoint_B', secondary, 'future_nn')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                comparison.add_run('future_nn', secondary, 'future_nn')

    def test_missing_or_conflicting_ids_do_not_overlay(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); comparison = Comparison(fixture(root/'base'))
            comparison.add_run('missing', fixture(root/'missing', order=(2, 0)), 'future_nn')
            self.assertEqual(comparison.predictions(1)[1]['status'], 'N/A')
            self.assertIn('missing', comparison.predictions(1)[1]['reason'])
            def conflict(values):
                values['source_state'][0, 0] += .001
            comparison.add_run('conflicting', fixture(root/'conflicting', modify=conflict), 'future_nn')
            self.assertIn('source_state differs', comparison.predictions(0)[2]['reason'])
            self.assertEqual(comparison.predictions(1)[2]['status'], 'available')
            def duplicate(values):
                values['sample_id'][1] = values['sample_id'][0]
            bad = fixture(root/'duplicate', modify=duplicate)
            with self.assertRaisesRegex(ValueError, 'duplicate sample_id'):
                EvaluationRun(bad)
            comparison.add_run('duplicate_ids', bad, 'future_nn')
            self.assertEqual(comparison.predictions(0)[3]['status'], 'N/A')

    def test_invalid_selected_model_fields_and_error_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, mutate, message in [
                ('missing', lambda d: d.pop('future_nn__xy_error_m'), 'Missing model fields'),
                ('error', lambda d: d['future_nn__xy_error_m'].__setitem__(0, 4.), 'Stored XY error differs'),
                ('nan', lambda d: d['future_nn__predicted_target_state'].__setitem__((0, 0), np.nan), 'Nonfinite/invalid')]:
                comparison = Comparison(fixture(root/name, modify=mutate))
                result = comparison.predictions(0)[0]
                self.assertEqual(result['status'], 'N/A'); self.assertIn(message, result['reason'])

    def test_case_lookup_uses_sample_id_not_stale_sample_index(self):
        with tempfile.TemporaryDirectory() as temporary:
            comparison = Comparison(fixture(Path(temporary)/'base', order=(2, 0, 1)))
            comparison.cases = {'empty_improvement': [], 'new_category': [dict(sample_id='b', sample_index=0)]}
            self.assertEqual(comparison.available_categories(), ['new_category'])
            self.assertEqual(comparison.case_row('new_category', 0), 2)
            self.assertEqual(comparison.neighbors(0).tolist(), [1, 2, 0])
            with self.assertRaisesRegex(ValueError, 'Unknown case category'):
                comparison.case_row('other', 0)

    def test_box_dimensions_yaw_and_one_common_transform(self):
        with tempfile.TemporaryDirectory() as temporary:
            comparison = Comparison(fixture(Path(temporary)/'base'))
            source = comparison.base.common['source_state'][0].copy(); source[7] = 0.
            obj = state_object(source); box = Box(obj['translation'], obj['size'], Quaternion(obj['rotation']))
            np.testing.assert_allclose(np.ptp(box.corners(), axis=1), [4., 2., 1.6], rtol=0, atol=1e-12)
            source[7] = np.pi/2; obj = state_object(source)
            box = Box(obj['translation'], obj['size'], Quaternion(obj['rotation']))
            np.testing.assert_allclose(np.ptp(box.corners(), axis=1), [2., 4., 1.6], rtol=0, atol=1e-12)
            transform = view_transform(source)
            np.testing.assert_allclose(transform_points(source[None, :3], transform), [[0, 0, 0]], rtol=0, atol=0)
            target = comparison.base.common['gt_target_state'][0]
            prediction = comparison.predictions(0)[0]['state']
            moved = transform_points(np.array([target[:3], prediction[:3]]), transform)
            self.assertAlmostEqual(np.linalg.norm(moved[1, :2]-moved[0, :2]), 1.)
            np.testing.assert_allclose(transform_points(moved, np.linalg.inv(transform)), [target[:3], prediction[:3]], rtol=0, atol=1e-12)

    def test_prediction_nodes_preserve_positions_without_box_or_lines(self):
        with tempfile.TemporaryDirectory() as temporary:
            comparison = Comparison(fixture(Path(temporary)/'base'))
            viewer = MotionViewer.__new__(MotionViewer)
            viewer.world_to_view = view_transform(comparison.base.common['source_state'][0])
            viewer.flags = {'boxes': True}
            dots, other_geometry = [], []
            viewer.dot = lambda name, position, color: dots.append((name, position, color))
            viewer.add_segments = lambda *args: other_geometry.append(args)
            viewer.add_boxes = lambda *args: other_geometry.append(args)
            states = np.array([comparison.predictions(i)[0]['state'] for i in (0, 1)])
            times = comparison.base.common['target_timestamp_us'][:2]
            viewer.draw_state_series('prediction', times, states, [1., 0., 0.], np.zeros(3), nodes_only=True)
            self.assertEqual(len(dots), 2)
            self.assertEqual(other_geometry, [])
            np.testing.assert_allclose([point for _, point, _ in dots], transform_points(states[:, :3], viewer.world_to_view), rtol=0, atol=0)

    def test_trails_use_time_prefix_and_fixed_first_frame(self):
        with tempfile.TemporaryDirectory() as temporary:
            comparison = Comparison(fixture(Path(temporary)/'base', order=(2, 0, 1)))
            first, middle, last = (comparison.base.index[token] for token in ('a', 'b', 'c'))
            histories = [comparison.prediction_trails(row) for row in (first, middle, last, first)]
            self.assertEqual([len(h['models'][0]['states']) for h in histories], [1, 2, 3, 1])
            self.assertEqual([h['origin_row'] for h in histories], [first]*4)
            trail = histories[2]['models'][0]
            self.assertEqual(trail['rows'], [first, middle, last])
            self.assertEqual(trail['target_timestamps_us'].tolist(), [1500000, 2000000, 2500000])
            self.assertEqual(trail['edges'].tolist(), [[0, 1], [1, 2]])
            frame = view_transform(comparison.base.common['source_state'][first])
            old_point = transform_points(histories[0]['models'][0]['states'][:, :3], frame)
            np.testing.assert_array_equal(old_point[0], transform_points(trail['states'][:, :3], frame)[0])
            np.testing.assert_allclose(transform_points(transform_points(trail['states'][:, :3], frame), np.linalg.inv(frame)),
                                       trail['states'][:, :3], rtol=0, atol=1e-12)

    def test_trails_do_not_cross_missing_invalid_or_nonconsecutive_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); comparison = Comparison(fixture(root/'base'))
            comparison.add_run('missing_middle', fixture(root/'missing', order=(2, 0)), 'future_nn')
            def invalidate_middle(values):
                values['source_state'][1, 0] += 1.
            comparison.add_run('invalid_middle', fixture(root/'invalid', modify=invalidate_middle), 'future_nn')
            trails = comparison.prediction_trails(2)['models']
            self.assertEqual(trails[0]['edges'].tolist(), [[0, 1], [1, 2]])
            for trail in trails[1:]:
                self.assertEqual(trail['rows'], [0, 2])
                self.assertEqual(trail['edges'].tolist(), [])
            def gap(values):
                values['source_sample_token'][1] = 'gap'
            gap_comparison = Comparison(fixture(root/'gap', modify=gap))
            self.assertEqual(gap_comparison.prediction_trails(2)['models'][0]['edges'].tolist(), [[1, 2]])
            def other_instance(values):
                values['instance_token'][1] = 'other'
            isolated = Comparison(fixture(root/'other', modify=other_instance))
            self.assertEqual(isolated.prediction_trails(2)['models'][0]['rows'], [0, 2])
            self.assertEqual(isolated.prediction_trails(2)['models'][0]['edges'].tolist(), [])

    def test_trail_renderer_uses_same_model_color_for_nodes_and_edges(self):
        with tempfile.TemporaryDirectory() as temporary:
            comparison = Comparison(fixture(Path(temporary)/'base'))
            history = comparison.prediction_trails(2)
            viewer = MotionViewer.__new__(MotionViewer)
            viewer.world_to_view = view_transform(comparison.base.common['source_state'][history['origin_row']])
            viewer.flags = {'boxes': True}; viewer.bound_points = []
            dots, segments, boxes = [], [], []
            viewer.dot = lambda name, position, color: dots.append((name, position, color))
            viewer.add_segments = lambda *args: segments.append(args)
            viewer.add_boxes = lambda *args: boxes.append(args)
            color = [.2, .5, .9]; trail = history['models'][0]
            viewer.draw_prediction_trail('prediction', trail, color, np.zeros(3))
            self.assertEqual(len(dots), 3); self.assertEqual(len(segments), 1); self.assertEqual(boxes, [])
            self.assertEqual([dot[2] for dot in dots], [color]*3)
            self.assertEqual(segments[0][3], color)
            np.testing.assert_array_equal(segments[0][2], [[0, 1], [1, 2]])
            np.testing.assert_array_equal(segments[0][1], [dot[1] for dot in dots])

    def test_box_edges_have_four_pixel_width_without_moving_centers(self):
        points = np.array([[1., 2., -10.], [4., 5., -11.]])
        projections = [np.diag([.1, .1, -.02, 1.]),
                       np.array([[1.8, 0., 0., 0.], [0., 1.8, 0., 0.],
                                 [0., 0., -1.002, -.2002], [0., 0., -1., 0.]])]
        viewport = np.array([800., 600.]); color = [.2, .5, .9]
        for projection in projections:
            vertices, triangles, colors = box_edge_ribbons(points, [[0, 1]], [color], np.eye(4), projection, viewport)
            def project(values):
                clip = np.c_[values, np.ones(len(values))] @ projection.T
                return clip[:, :3]/clip[:, 3:4]
            screen = project(vertices)
            np.testing.assert_allclose([screen[:2].mean(0), screen[2:].mean(0)], project(points), rtol=0, atol=1e-12)
            for a, b in [(0, 1), (2, 3)]:
                self.assertAlmostEqual(np.linalg.norm((screen[a, :2]-screen[b, :2])*viewport/2.), 4., places=10)
            np.testing.assert_array_equal(triangles, [[0, 1, 2], [0, 2, 3]])
            np.testing.assert_array_equal(colors, [color]*4)


if __name__ == '__main__':
    unittest.main()

"""Open3D comparison of saved, independent one-step predictions. No inference."""
import argparse
from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import yaml
from nuscenes import NuScenes
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ctmot.viz.prediction_data import Comparison, model_styles, digest
from utils.viz import draw_segment, project_box_edges
from utils.viz_3D import (SceneData, Viewer as ExistingViewer, gpu_diagnostics,
                          rigid_transform, transform_points)

ROOT = Path(__file__).resolve().parents[2]
BOX_EDGE_WIDTH_PX = 4.
TARGET_GT_COLOR = (0., 1., 0.)


def resolve(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else ROOT/path).resolve()


def view_transform(source):
    """Global -> fixed first-source origin, retaining global axes for every layer."""
    matrix = np.eye(4); matrix[:3, 3] = -np.asarray(source[:3], dtype=np.float64)
    return matrix


def state_object(state):
    return dict(translation=np.asarray(state[:3]).tolist(), size=np.asarray(state[3:6]).tolist(),
                rotation=Quaternion(axis=[0, 0, 1], radians=float(state[7])).elements.tolist())


def overlay_target_gt(pixels, state, camera, ego, calibration):
    """Draw the saved target pose from global coordinates onto the RGB preview."""
    height, width = pixels.shape[:2]
    scale = np.diag([width / camera['width'], height / camera['height'], 1.])
    preview_calibration = dict(calibration, camera_intrinsic=scale @ calibration['camera_intrinsic'])
    obj = state_object(state)
    box = Box(obj['translation'], obj['size'], Quaternion(obj['rotation']))
    segments = project_box_edges(box, ego, preview_calibration, width, height)
    # Keep the cached raw RGB clean so GT can be toggled on the same camera frame.
    image = pixels.copy()
    color = tuple(round(channel * 255) for channel in TARGET_GT_COLOR)
    for start, end in segments:
        draw_segment(image, start, end, color, dashed=False)
    return image


def box_edge_ribbons(points, lines, colors, view, projection, viewport, width_px=BOX_EDGE_WIDTH_PX):
    """Expand box edge centers in screen space; retain each endpoint's depth."""
    transform = np.asarray(projection, dtype=float) @ np.asarray(view, dtype=float)
    points = np.asarray(points, dtype=float)
    clip = np.c_[points, np.ones(len(points))] @ transform.T
    pairs = clip[np.asarray(lines, dtype=np.int32)]
    visible = np.all(pairs[:, :, 3] > 1e-8, axis=1)
    pairs, colors = pairs[visible], np.asarray(colors)[visible]
    ndc = pairs[:, :, :2]/pairs[:, :, 3:4]
    direction = (ndc[:, 1]-ndc[:, 0])*np.asarray(viewport)/2.
    length = np.linalg.norm(direction, axis=1)
    nonzero = length > 1e-8
    pairs, direction, length, colors = pairs[nonzero], direction[nonzero], length[nonzero], colors[nonzero]
    normal = np.column_stack([-direction[:, 1], direction[:, 0]])/length[:, None]
    offset = normal*width_px/np.asarray(viewport)
    corners = pairs[:, [0, 0, 1, 1]].copy()
    corners[:, :, :2] += offset[:, None, :]*np.array([1., -1., -1., 1.])[None, :, None]*corners[:, :, 3:4]
    world = corners.reshape(-1, 4) @ np.linalg.inv(transform).T
    vertices = world[:, :3]/world[:, 3:4]
    triangles = (np.array([[0, 1, 2], [0, 2, 3]])[None]+4*np.arange(len(pairs))[:, None, None]).reshape(-1, 3)
    return vertices, triangles, np.repeat(colors, 4, axis=0)


class SourceContext(SceneData):
    """Reuse nuScenes sensor loading without loading tracker results or detections."""
    def __init__(self, root):
        self.root = root
        print('Loading nuScenes sensor context metadata...', flush=True)
        self.nusc = NuScenes(version='v1.0-trainval', dataroot=str(root), verbose=False)

    @lru_cache(maxsize=8)
    def source(self, token):
        sample = self.nusc.get('sample', token)
        return sample, self.points_global(sample)

    @lru_cache(maxsize=8)
    def target_front(self, token):
        sample = self.nusc.get('sample', token)
        camera, ego, calibration = self.sensor_records(sample, 'CAM_FRONT')
        if camera['sample_token'] != token or not camera['is_key_frame']:
            raise ValueError('CAM_FRONT does not belong to the target keyframe')
        return sample, camera, ego, calibration

    @lru_cache(maxsize=8)
    def front_rgb(self, filename):
        bgr = cv2.imread(str(self.root / filename), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError('Cannot read target CAM_FRONT image: '+filename)
        height, width = bgr.shape[:2]
        if width > 800:
            bgr = cv2.resize(bgr, (800, round(height * 800 / width)), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def neighbors(self, sample, instance, center, radius):
        result = []
        for token in sample['anns']:
            ann = self.nusc.get('sample_annotation', token)
            if ann['instance_token'] != instance and np.linalg.norm(np.asarray(ann['translation'][:2])-center[:2]) <= radius:
                result.append(ann)
        return result

    def validate_transform(self, sample):
        sd, pose, calibration = self.sensor_records(sample, 'LIDAR_TOP')
        sensor_from_global = np.linalg.inv(rigid_transform(pose) @ rigid_transform(calibration))
        _, reference, _ = self.nusc.get_sample_data(sd['token'])
        errors = []
        for box in reference:
            global_box = self.nusc.get_box(box.token)
            errors.append(float(np.abs(transform_points(global_box.corners().T, sensor_from_global).T-box.corners()).max()))
        maximum = max(errors, default=0.)
        if maximum > 1e-6:
            raise ValueError('LiDAR/global devkit box transform mismatch: '+str(maximum))
        return dict(box_checks=len(errors), max_coordinate_error_m=maximum, lidar_timestamp_us=int(sd['timestamp']))


def camera_parameters(camera, viewport):
    """Save actual projection/view, including mouse zoom. Frustum is reconstructible."""
    p = np.asarray(camera.get_projection_matrix(), dtype=float)
    near, far = float(camera.get_near()), float(camera.get_far())
    ortho = abs(p[3, 3]-1) < 1e-6
    if ortho:
        left, right = (-1-p[0, 3])/p[0, 0], (1-p[0, 3])/p[0, 0]
        bottom, top = (-1-p[1, 3])/p[1, 1], (1-p[1, 3])/p[1, 1]
    else:
        left, right = near*(p[0, 2]-1)/p[0, 0], near*(p[0, 2]+1)/p[0, 0]
        bottom, top = near*(p[1, 2]-1)/p[1, 1], near*(p[1, 2]+1)/p[1, 1]
    return dict(projection='orthographic' if ortho else 'perspective',
                frustum=[float(x) for x in (left, right, bottom, top, near, far)],
                projection_matrix=p.tolist(), view_matrix=np.asarray(camera.get_view_matrix()).tolist(),
                model_matrix=np.asarray(camera.get_model_matrix()).tolist(),
                viewport=[viewport.width, viewport.height])


def restore_camera(camera, parameters, rendering):
    model = np.asarray(parameters['model_matrix'], dtype=np.float64)
    eye, up, center = model[:3, 3], model[:3, 1], model[:3, 3]-model[:3, 2]
    camera.look_at(center, eye, up)
    projection = rendering.Camera.Projection.Ortho if parameters['projection'] == 'orthographic' else rendering.Camera.Projection.Perspective
    camera.set_projection(projection, *parameters['frustum'])
    return dict(view_max_abs=float(np.abs(np.asarray(camera.get_view_matrix())-parameters['view_matrix']).max()),
                projection_max_abs=float(np.abs(np.asarray(camera.get_projection_matrix())-parameters['projection_matrix']).max()))


class MotionViewer:
    # Same nuScenes Box(w,l,h)/yaw convention, Open3D material and capture API as existing GUI.
    def add_boxes(self, layer, boxes, transform, color_fn, heading, labels):
        # Reuse the existing Box/corners/heading implementation. Only replace
        # LineSet rasterization, whose width is ignored by the BEV material.
        collector = SimpleNamespace(widget=SimpleNamespace(
            scene=SimpleNamespace(add_geometry=lambda name, geometry, _: self.box_lines.__setitem__(name, geometry)),
            add_3d_label=self.widget.add_3d_label), line_material=self.line_material, labels=self.labels, gui=self.gui, o3d=self.o3d)
        ExistingViewer.add_boxes(collector, layer, boxes, transform, color_fn, heading, labels)

    def refresh_box_edges(self):
        if self.widget.scene is None or self.widget.frame.width <= 0 or self.widget.frame.height <= 0:
            return
        camera = self.widget.scene.camera
        view, projection = np.asarray(camera.get_view_matrix()), np.asarray(camera.get_projection_matrix())
        viewport = (self.widget.frame.width, self.widget.frame.height)
        signature = (view.tobytes(), projection.tobytes(), viewport)
        if signature == self.box_camera_signature:
            return
        self.box_camera_signature = signature
        for name, lines in self.box_lines.items():
            if self.widget.scene.has_geometry(name):
                self.widget.scene.remove_geometry(name)
            vertices, triangles, colors = box_edge_ribbons(lines.points, lines.lines, lines.colors, view, projection, viewport)
            if not len(triangles):
                continue
            mesh = self.o3d.geometry.TriangleMesh(self.o3d.utility.Vector3dVector(vertices), self.o3d.utility.Vector3iVector(triangles))
            mesh.vertex_colors = self.o3d.utility.Vector3dVector(colors)
            mesh.compute_vertex_normals()
            material = self.rendering.MaterialRecord(); material.shader = 'defaultUnlit'
            self.widget.scene.add_geometry(name, mesh, material)
        self.widget.force_redraw(); self.window.post_redraw()
    def line_material(self, width=None):
        material = ExistingViewer.line_material(self, width)
        # Open3D 0.19 unlitLine screen expansion is broken under Ortho on this
        # backend. Native LineSet rendering keeps the actual endpoints intact.
        if self.mode == 'bev':
            material.shader = 'defaultUnlit'
        return material

    def __init__(self, comparison, styles, row, args, restored, diagnostics):
        import open3d as o3d
        from open3d.visualization import gui, rendering
        self.o3d, self.gui, self.rendering = o3d, gui, rendering
        self.comparison, self.styles, self.row, self.args = comparison, styles, row, args
        self.diagnostics, self.restored = diagnostics, restored
        self.cfg = {'gui': {'line_width': 2.5}}
        self.flags = dict(gt=True, source=True, boxes=True, errors=False, points=not args.no_context,
                          neighbors=not args.no_context, history=True,
                          ego=not args.no_context, front_rgb=not args.no_context)
        self.visible = {name: value['visible'] for name, value in styles.items()}
        self.mode, self.focused = 'bev', False
        if restored:
            self.flags.update(restored['layers']); self.visible.update(restored['visible_models'])
            self.mode, self.focused = restored['view_mode'], restored['target_focus']
        if args.no_context:
            self.flags.update(ego=False, front_rgb=False)
        if args.models is not None:
            if not set(args.models).issubset(self.visible):
                raise ValueError('Unknown --models alias. Available: '+', '.join(self.visible))
            self.visible = {name: name in args.models for name in self.visible}
        self.context = None
        self.context_error = ''
        self.front_error = ''
        self.front_image_key = None
        self.front_aspect = 16 / 9
        self.labels, self.captures, self.tested_controls = [], [], []
        self.box_lines, self.box_camera_signature = {}, None
        self.capturing = False; self.camera_pending = True; self.last_action = time.monotonic()
        self.smoke_index, self.smoke_waiting = 0, False
        categories = list(comparison.cases)
        available = comparison.available_categories()
        self.smoke_categories = args.smoke_cases or ([] if args.sample_id else list(dict.fromkeys(available[:2]+available[-1:])))
        if args.smoke_test and any(name not in categories for name in self.smoke_categories):
            raise ValueError('Unknown --smoke-cases category')
        self.smoke_rows = [comparison.case_row(name, 0) for name in self.smoke_categories] or [row]
        self.camera_restore_check = None
        self.app = gui.Application.instance
        self.window = self.app.create_window('CTMOT | Saved motion prediction comparison', args.width, args.height)
        self.widget = gui.SceneWidget(); self.widget.scene = rendering.Open3DScene(self.window.renderer)
        self.widget.scene.set_background([.025, .035, .045, 1.])
        self.widget.set_view_controls(gui.SceneWidget.Controls.ROTATE_CAMERA)
        self.window.add_child(self.widget)
        self.front_caption = gui.Label('')
        self.front_image = gui.ImageWidget()
        self.window.add_child(self.front_caption)
        self.window.add_child(self.front_image)
        self.panel = gui.ScrollableVert(5, gui.Margins(10, 8, 10, 8)); self.window.add_child(self.panel)
        self.info = gui.Label(''); self.panel.add_child(self.info)
        self.panel.add_child(gui.Label('Fixed first-source origin | global axes (m)\nGT-follow camera | one-step prediction trails\nEdges: visual links, not open-loop rollout'))
        self.case_menu = gui.Combobox()
        for category in categories:
            self.case_menu.add_item(category)
        if categories:
            token = str(comparison.base.common['sample_id'][row])
            initial_category = next((name for name, cases in comparison.cases.items()
                                     if any(item['sample_id'] == token for item in cases)), categories[0])
            self.case_menu.selected_text = initial_category
        self.case_menu.set_on_selection_changed(lambda name, _: self.choose_case(name, 0))
        if categories:
            self.panel.add_child(self.case_menu)
        buttons = gui.Horiz(4)
        for label, callback in [('Previous', lambda: self.step(-1)), ('Next', lambda: self.step(1)),
                                ('Fit', self.reset_view), ('Target zoom', self.focus_target)]:
            button = gui.Button(label); button.set_on_clicked(callback); buttons.add_child(button)
        self.panel.add_child(buttons)
        self.checks = {}; self.model_info = {}
        for i, (alias, style) in enumerate(styles.items()):
            color = style['color']; shortcut = str(i+1) if i < 9 else '-'
            checkbox = gui.Checkbox(shortcut+' | '+style['label'])
            checkbox.checked = self.visible[alias]
            checkbox.set_on_checked(lambda value, name=alias: self.set_model(name, value))
            self.checks[alias] = checkbox; self.panel.add_child(checkbox)
            label = gui.Label(''); label.text_color = gui.Color(*color)
            self.model_info[alias] = label; self.panel.add_child(label)
        self.flag_checks = {}
        for label, name in [('Target ego axes [X]', 'ego'), ('Target CAM_FRONT RGB [M]', 'front_rgb'),
                            ('Target GT [G]', 'gt'), ('Source car GT (cyan) [C]', 'source'),
                            ('Boxes: GT + current predictions [B]', 'boxes'), ('GT error segments (optional) [E]', 'errors'),
                            ('Source LiDAR [P]', 'points'), ('Source GT neighbors [N]', 'neighbors'), ('Past GT [H]', 'history')]:
            checkbox = gui.Checkbox(label); checkbox.checked = self.flags[name]
            if name in ('ego', 'front_rgb'):
                checkbox.enabled = not args.no_context
            checkbox.set_on_checked(lambda value, key=name: self.set_flag(key, value))
            self.flag_checks[name] = checkbox; self.panel.add_child(checkbox)
        self.panel.add_child(gui.Label('Left/Right: same instance | Up/Down: cases\n1-9: model trails | Tab: isolate next | A: all\nV: BEV/3D | F: target zoom | R: fit | S: save\nWheel: zoom about target GT | drag: orbit\nCyan = source car, not ego | no future nodes'))
        button = gui.Button('Capture PNG + state/camera JSON [S]'); button.set_on_clicked(self.snapshot)
        self.panel.add_child(button)
        self.status = gui.Label(diagnostics['renderer']); self.panel.add_child(self.status)
        self.window.set_on_layout(self.layout); self.widget.set_on_key(self.on_key)
        self.widget.set_on_mouse(self.on_mouse)
        self.window.set_on_close(self.close)
        self.window.set_on_tick_event(self.on_tick)
        self.draw()

    def close(self):
        if self.capturing:
            return False
        # SceneWidget's Python scene wrapper must release GPU geometry while
        # the window renderer is still alive (before Application removes it).
        if self.widget.scene is not None:
            self.widget.scene.clear_geometry()
            self.widget.scene = None
        return True

    def layout(self, context):
        rect = self.window.content_rect; sidebar = min(420, rect.width//2)
        self.widget.frame = self.gui.Rect(rect.x, rect.y, rect.width-sidebar, rect.height)
        right_x = rect.get_right()-sidebar
        y = rect.y
        inset = 10
        preview_width = max(1, sidebar-2*inset)
        if self.front_caption.visible:
            caption_height = self.front_caption.calc_preferred_size(context, self.gui.Widget.Constraints()).height
            self.front_caption.frame = self.gui.Rect(right_x+inset, y, preview_width, caption_height)
            y += caption_height
        if self.front_image.visible:
            preview_height = min(round(preview_width/self.front_aspect), rect.height//2)
            self.front_image.frame = self.gui.Rect(right_x+inset, y, preview_width, preview_height)
            y += preview_height
        self.panel.frame = self.gui.Rect(right_x, y, sidebar, max(0, rect.get_bottom()-y))

    def sensor_context(self):
        if self.context is None:
            self.context = SourceContext(resolve(self.args.dataroot))
        return self.context

    def load_context(self):
        if self.args.no_context or self.context_error:
            return None
        try:
            c = self.comparison.base.common
            sample, points = self.sensor_context().source(str(c['source_sample_token'][self.row]))
            scene = self.context.nusc.get('scene', sample['scene_token'])['name']
            if scene != c['scene_name'][self.row] or int(sample['timestamp']) != c['source_timestamp_us'][self.row]:
                raise ValueError('Source sensor context scene/timestamp differs from saved prediction')
            return sample, points
        except (OSError, ValueError, KeyError) as error:
            self.context_error = str(error)
            print('Source context unavailable: '+self.context_error, flush=True)
            return None

    def draw_target_front(self, common, row):
        self.front_error = ''
        self.front_image.visible = False
        self.front_caption.visible = self.flags['front_rgb'] and not self.args.no_context
        if self.args.no_context or not (self.flags['ego'] or self.flags['front_rgb']):
            return
        try:
            context = self.sensor_context()
            sample, camera, ego, calibration = context.target_front(str(common['target_sample_token'][row]))
            scene = context.nusc.get('scene', sample['scene_token'])['name']
            target_us = int(common['target_timestamp_us'][row])
            if scene != common['scene_name'][row] or int(sample['timestamp']) != target_us:
                raise ValueError('Target sensor context scene/timestamp differs from saved prediction')
        except (OSError, ValueError, KeyError) as error:
            self.front_error = str(error)
            self.front_caption.text = 'Target CAM_FRONT unavailable'
            return

        if self.flags['ego']:
            # The ego pose belongs to the RGB capture, so both use the same time.
            view_from_ego = self.world_to_view @ rigid_transform(ego)
            axes = self.o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.)
            material = self.rendering.MaterialRecord()
            material.shader = 'defaultUnlit'
            self.widget.scene.add_geometry('ego_axes', axes, material)
            self.widget.scene.set_geometry_transform('ego_axes', view_from_ego)
            self.bound_points.append(view_from_ego[:3, 3])

        if self.flags['front_rgb']:
            try:
                show_box = self.flags['gt'] and self.flags['boxes']
                image_key = (camera['token'], str(common['sample_id'][row]) if show_box else None)
                if self.front_image_key != image_key:
                    pixels = context.front_rgb(camera['filename'])
                    if show_box:
                        pixels = overlay_target_gt(pixels, common['gt_target_state'][row], camera, ego, calibration)
                    self.front_image.update_image(self.o3d.geometry.Image(pixels))
                    self.front_image.ui_image.scaling = self.gui.UIImage.Scaling.ASPECT
                    self.front_aspect = pixels.shape[1] / pixels.shape[0]
                    self.front_image_key = image_key
            except (OSError, ValueError) as error:
                self.front_error = str(error)
                self.front_caption.text = 'Target CAM_FRONT image unavailable'
                return
            delta_ms = (int(camera['timestamp']) - target_us) / 1000
            self.front_caption.text = f'Target CAM_FRONT | {delta_ms:+.1f} ms vs GT'
            self.front_image.visible = True

    def add_segments(self, name, points, lines, color, width=2.):
        if not len(lines):
            return
        points = np.asarray(points, dtype=np.float64)
        lines = np.asarray(lines, dtype=np.int32)
        # Coincident endpoints produce an empty bounding box in Filament.
        # Compare at the renderer's float32 precision to catch rounding collapses.
        render_points = points.astype(np.float32)
        lines = lines[np.any(render_points[lines[:, 0]] != render_points[lines[:, 1]], axis=1)]
        if not len(lines):
            return
        geometry = self.o3d.geometry.LineSet(self.o3d.utility.Vector3dVector(points),
                                           self.o3d.utility.Vector2iVector(lines))
        geometry.paint_uniform_color(color)
        self.widget.scene.add_geometry(name, geometry, self.line_material(width))

    def dot(self, name, position, color, radius=.13):
        mesh = self.o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=10)
        mesh.compute_vertex_normals()
        mesh.translate(position); mesh.paint_uniform_color(color)
        material = self.rendering.MaterialRecord(); material.shader = 'defaultUnlit'
        self.widget.scene.add_geometry(name, mesh, material)

    def draw_state_series(self, name, timestamps_us, states, color, source, nodes_only=False):
        """Draw given states only; no interpolation or artificial solver samples."""
        times, states = np.asarray(timestamps_us), np.asarray(states)
        if (times.dtype != np.int64 or times.shape != (len(states),) or states.shape != (len(times), 9)
                or not np.isfinite(states).all() or np.any(np.diff(times) <= 0)):
            raise ValueError('Expected strictly ordered int64 query times and matching finite (K,9) states')
        centers = transform_points(states[:, :3], self.world_to_view)
        for i, (state, center) in enumerate(zip(states, centers)):
            self.dot(name+'_endpoint_'+str(i), center, color)
            if nodes_only:
                continue
            front = center + state[4]/2 * np.array([np.cos(state[7]), np.sin(state[7]), 0.])
            self.add_segments(name+'_heading_'+str(i), [center, front], [(0, 1)], color, 3.)
            self.add_segments(name+'_displacement_'+str(i), [source, center], [(0, 1)], color)
        if self.flags['boxes'] and not nodes_only:
            self.add_boxes(name+'_boxes', [state_object(s) for s in states], self.world_to_view,
                           lambda _: color, True, lambda _: '')

    def draw_prediction_trail(self, name, trail, color, source):
        self.draw_state_series(name, trail['target_timestamps_us'], trail['states'], color, source, nodes_only=True)
        centers = transform_points(trail['states'][:, :3], self.world_to_view)
        self.add_segments(name+'_trail_edges', centers, trail['edges'], color)
        self.bound_points.extend(centers)

    def draw(self):
        c = self.comparison.base.common; row = self.row
        self.trails = self.comparison.prediction_trails(row)
        self.origin_row = self.trails['origin_row']
        self.world_to_view = view_transform(c['source_state'][self.origin_row])
        self.widget.scene.clear_geometry(); self.predictions = self.comparison.predictions(row)
        self.box_lines, self.box_camera_signature = {}, None
        source = transform_points(c['source_state'][row:row+1, :3], self.world_to_view)[0]
        target = transform_points(c['gt_target_state'][row:row+1, :3], self.world_to_view)[0]
        previous_target = getattr(self, 'target_position', None)
        self.target_position = target
        if previous_target is not None and not self.camera_pending and not np.array_equal(previous_target, target):
            # Only the camera follows the current GT; past geometry stays in the
            # fixed first-source frame. Preserve the orbit and zoom while moving.
            model = np.asarray(self.widget.scene.camera.get_model_matrix(), dtype=float)
            self.look_at_target(model[:3, 3]+target-previous_target, model[:3, 1])
        self.widget.center_of_rotation = target.astype(np.float32)
        self.bound_points = [source, target]
        self.draw_target_front(c, row)
        context = self.load_context() if self.flags['points'] or self.flags['neighbors'] else None
        if context is not None:
            sample, points = context
            if self.flags['points']:
                local = transform_points(points[::2], self.world_to_view)
                local = local[np.linalg.norm(local[:, :2]-source[:2], axis=1) <= self.args.context_radius_m]
                cloud = self.o3d.geometry.PointCloud(self.o3d.utility.Vector3dVector(local)); cloud.paint_uniform_color([.28, .34, .4])
                material = self.rendering.MaterialRecord(); material.shader = 'defaultUnlit'; material.point_size = 2.
                self.widget.scene.add_geometry('source_lidar', cloud, material)
            if self.flags['neighbors'] and self.flags['boxes']:
                objects = self.context.neighbors(sample, str(c['instance_token'][row]), c['source_state'][row, :3], self.args.context_radius_m)
                self.add_boxes('source_neighbors', objects, self.world_to_view, lambda _: [.3, .36, .42], False, lambda _: '')
        if self.flags['source']:
            self.dot('common_source', source, [.35, .9, 1.], .18)
            if self.flags['boxes']:
                self.add_boxes('source_box', [state_object(c['source_state'][row])], self.world_to_view,
                               lambda _: [.35, .9, 1.], True, lambda _: '')
        if self.flags['gt']:
            self.draw_state_series('target_gt', np.array([c['target_timestamp_us'][row]], dtype=np.int64),
                                   c['gt_target_state'][row:row+1], TARGET_GT_COLOR, source)
            if self.flags['history']:
                history = transform_points(c['history_state'][row:row+1, :3], self.world_to_view)[0]
                self.dot('past_gt', history, [0., 1., 0.], .1)
                self.add_segments('past_gt_segment', [history, source], [(0, 1)], [.7, .7, .7])
                self.bound_points.append(history)
        for index, item in enumerate(self.predictions):
            alias = item['alias']; active = self.visible[alias]
            trail = self.trails['models'][index]
            self.checks[alias].checked = active
            if item['status'] != 'available':
                self.model_info[alias].text = 'N/A: '+item['reason'][:90]+'\n{} prior nodes'.format(len(trail['states']))
            else:
                self.model_info[alias].text = 'dt {:.6f}s | XY {:.5f}m\nyaw error {:+.5f} rad | {} nodes'.format(
                    item['used_delta_t_s'], item['xy_error_m'], item['wrapped_yaw_error_rad'], len(trail['states']))
            if active:
                color = self.styles[alias]['color']
                self.draw_prediction_trail('prediction_'+str(index), trail, color, source)
                if self.flags['boxes'] and item['status'] == 'available':
                    self.add_boxes('prediction_'+str(index)+'_boxes', [state_object(item['state'])],
                                   self.world_to_view, lambda _: color, True, lambda _: '')
                if self.flags['errors'] and item['status'] == 'available':
                    center = transform_points(item['state'][None, :3], self.world_to_view)[0]
                    self.add_segments('error_'+str(index), [target, center], [(0, 1)], color, 1.5)
        positions = self.comparison.neighbors(row); ordinal = int(np.flatnonzero(positions == row)[0])+1
        token = str(c['sample_id'][row])
        self.info.text = ('{} | {}/{} same instance\ninstance {}\nsample {}\n{}\nsource {} us\ntarget {} us\nactual dt {:.6f}s | v {:.3f}m/s\nyaw rate {:+.5f} rad/s').format(
            c['scene_name'][row], ordinal, len(positions), c['instance_token'][row], token[:33], token[33:],
            c['source_timestamp_us'][row], c['target_timestamp_us'][row], c['actual_prediction_delta_t_s'][row],
            c['source_state'][row, 6], c['source_state'][row, 8])
        self.status.text = (self.front_error or self.context_error or self.diagnostics['renderer'])[:150]
        if not self.camera_pending:
            self.refresh_box_edges()
        self.window.set_needs_layout(); self.widget.force_redraw(); self.window.post_redraw()
        report = self.comparison.report(row)
        print('{} | instance {} | sample {}\nsource {} -> target {} us | actual dt {:.6f}s | v {:.3f}m/s omega {:+.5f}rad/s'.format(
            report['scene_name'], report['instance_token'], report['sample_id'], report['source_timestamp_us'],
            report['target_timestamp_us'], report['actual_delta_t_s'], report['source_speed_m_s'], report['source_yaw_rate_rad_s']), flush=True)
        for item in report['models']:
            print('  {}: {}'.format(item['alias'], 'N/A '+item['reason'] if item['status'] != 'available' else
                'dt {:.6f}s | XY {:.6f}m | yaw error {:+.6f}rad'.format(item['used_delta_t_s'], item['xy_error_m'], item['wrapped_yaw_error_rad'])), flush=True)

    def set_model(self, alias, value):
        if not self.capturing:
            self.visible[alias] = value; self.draw()

    def set_flag(self, name, value):
        if not self.capturing and self.flag_checks[name].enabled:
            self.flags[name] = value; self.flag_checks[name].checked = value; self.draw()

    def step(self, delta):
        if self.capturing:
            return
        positions = self.comparison.neighbors(self.row); index = int(np.flatnonzero(positions == self.row)[0])
        self.row = int(positions[np.clip(index+delta, 0, len(positions)-1)]); self.draw()

    def choose_case(self, category, index):
        if not self.capturing:
            try:
                self.row = self.comparison.case_row(category, index); self.case_menu.selected_text = category
                self.draw(); self.reset_view()
            except ValueError as error:
                self.window.show_message_box('Case unavailable', str(error))

    def step_case(self, delta):
        category = self.case_menu.selected_text
        cases = self.comparison.cases.get(category, [])
        token = str(self.comparison.base.common['sample_id'][self.row])
        current = next((i for i, item in enumerate(cases) if item['sample_id'] == token), 0)
        if cases:
            self.choose_case(category, int(np.clip(current+delta, 0, len(cases)-1)))

    def reset_view(self):
        if self.capturing:
            return
        positions = np.array(self.bound_points)
        center = self.target_position
        radius = self.args.focus_radius_m if self.focused else max(8., float(np.abs(positions[:, :2]-center[:2]).max())+3.)
        camera = self.widget.scene.camera; rect = self.widget.frame
        aspect = max(1, rect.width)/max(1, rect.height)
        if self.mode == 'bev':
            self.widget.look_at(center, center+[0, 0, 80.], [0, 1, 0])
            camera.set_projection(self.rendering.Camera.Projection.Ortho, -radius*aspect, radius*aspect, -radius, radius, .1, 1000.)
        else:
            self.widget.look_at(center, center+np.array([-1., -1.4, 1.5])*radius, [0, 0, 1])
            camera.set_projection(50., aspect, .1, 1000., self.rendering.Camera.FovType.Vertical)
        self.widget.center_of_rotation = center.astype(np.float32)
        self.refresh_box_edges()
        self.widget.force_redraw()

    def on_mouse(self, event):
        if event.type != self.gui.MouseEvent.WHEEL or not event.wheel_dy:
            return self.gui.Widget.EventCallbackResult.IGNORED
        if not self.capturing and not self.camera_pending:
            self.zoom_wheel(event.wheel_dy, event.wheel_is_trackpad)
        # Suppress native wheel handling: it does not change the Ortho frustum
        # and otherwise would apply a second zoom in perspective mode.
        return self.gui.Widget.EventCallbackResult.CONSUMED

    def look_at_target(self, eye, up):
        # SceneWidget.look_at also resets the projection in Open3D 0.19.
        # Reapply the exact frustum so tracking GT cannot reset BEV or zoom.
        camera = self.widget.scene.camera
        saved = camera_parameters(camera, self.widget.frame)
        self.widget.look_at(self.target_position, eye, up)
        projection = self.rendering.Camera.Projection.Ortho if saved['projection'] == 'orthographic' else self.rendering.Camera.Projection.Perspective
        camera.set_projection(projection, *saved['frustum'])

    def zoom_wheel(self, delta, trackpad=False):
        camera = self.widget.scene.camera
        parameters = camera_parameters(camera, self.widget.frame)
        factor = float(np.exp(-np.clip(float(delta)*(.015 if trackpad else .15), -2., 2.)))
        if parameters['projection'] == 'orthographic':
            left, right, bottom, top, near, far = parameters['frustum']
            half_height = .5*(top-bottom)
            factor = float(np.clip(half_height*factor, .25, 250.))/half_height
            camera.set_projection(self.rendering.Camera.Projection.Ortho,
                                  left*factor, right*factor, bottom*factor, top*factor, near, far)
        else:
            model = np.asarray(camera.get_model_matrix(), dtype=float)
            offset = model[:3, 3]-self.target_position
            distance = np.linalg.norm(offset)
            if distance > 0:
                offset *= float(np.clip(distance*factor, .2, 400.))/distance
                self.look_at_target(self.target_position+offset, model[:3, 1])
        self.widget.center_of_rotation = self.target_position.astype(np.float32)
        self.refresh_box_edges()
        self.widget.force_redraw(); self.window.post_redraw()

    def focus_target(self):
        self.focused = not self.focused; self.reset_view()

    def on_key(self, event):
        gui = self.gui
        if event.type != gui.KeyEvent.DOWN:
            return gui.Widget.EventCallbackResult.IGNORED
        if self.capturing:
            return gui.Widget.EventCallbackResult.HANDLED
        number_keys = [getattr(gui.KeyName, key) for key in ('ONE', 'TWO', 'THREE', 'FOUR', 'FIVE', 'SIX', 'SEVEN', 'EIGHT', 'NINE')]
        aliases = list(self.visible)
        if event.key in number_keys and number_keys.index(event.key) < len(aliases):
            name = aliases[number_keys.index(event.key)]; self.set_model(name, not self.visible[name])
        elif event.key == gui.KeyName.LEFT: self.step(-1)
        elif event.key == gui.KeyName.RIGHT: self.step(1)
        elif event.key == gui.KeyName.UP: self.step_case(-1)
        elif event.key == gui.KeyName.DOWN: self.step_case(1)
        elif event.key == gui.KeyName.S: self.snapshot()
        elif event.key == gui.KeyName.R: self.focused = False; self.reset_view()
        elif event.key == gui.KeyName.F: self.focus_target()
        elif event.key == gui.KeyName.V:
            self.mode = '3d' if self.mode == 'bev' else 'bev'; self.draw(); self.reset_view()
        elif event.key == gui.KeyName.A:
            self.visible = {name: True for name in aliases}; self.draw()
        elif event.key == gui.KeyName.TAB:
            current = [i for i, name in enumerate(aliases) if self.visible[name]]
            index = (current[0]+1) % len(aliases) if len(current) == 1 else 0
            self.visible = {name: i == index for i, name in enumerate(aliases)}; self.draw()
        else:
            toggles = {'G': 'gt', 'C': 'source', 'B': 'boxes', 'E': 'errors', 'P': 'points', 'N': 'neighbors',
                       'H': 'history', 'X': 'ego', 'M': 'front_rgb'}
            key = next((value for name, value in toggles.items() if event.key == getattr(gui.KeyName, name)), None)
            if key is None:
                return gui.Widget.EventCallbackResult.IGNORED
            self.set_flag(key, not self.flags[key])
        self.tested_controls.append(str(event.key))
        return gui.Widget.EventCallbackResult.HANDLED

    def snapshot(self):
        if self.capturing:
            return
        self.refresh_box_edges()
        self.capturing = True; self.widget.enabled = False
        output = resolve(self.args.output_dir); output.mkdir(parents=True, exist_ok=True)
        report = self.comparison.report(self.row)
        stem = '{}_{}_{}'.format(report['scene_name'], report['source_timestamp_us'], datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        target = output/(stem+'.png')
        metadata = dict(selection=report, base_eval_dir=str(self.comparison.base.directory),
            models=[dict(alias=layer.alias, **layer.origin) for layer in self.comparison.layers],
            input_hashes={str(run.path): digest(run.path) for run in self.comparison.runs.values()},
            world_to_view=self.world_to_view.tolist(), coordinate_frame='fixed first-source origin of selected scene/instance; global axes; one transform for all steps/layers',
            camera=camera_parameters(self.widget.scene.camera, self.widget.frame),
            layers=self.flags.copy(), visible_models=self.visible.copy(), styles=self.styles,
            source_context=dict(dataroot=str(resolve(self.args.dataroot)), radius_m=self.args.context_radius_m),
            focus_radius_m=self.args.focus_radius_m,
            prediction_display='accumulated_nodes_and_edges_with_current_bbox', box_edge_width_px=BOX_EDGE_WIDTH_PX, camera_anchor='target_gt',
            prediction_history=dict(kind='independent_one_step_predictions; edges are visual, not open-loop rollout',
                origin_sample_id=str(self.comparison.base.common['sample_id'][self.origin_row]),
                origin_timestamp_us=int(self.comparison.base.common['source_timestamp_us'][self.origin_row]),
                included_sample_ids=self.comparison.base.common['sample_id'][self.trails['rows']].tolist(),
                models={trail['alias']:dict(sample_ids=self.comparison.base.common['sample_id'][trail['rows']].tolist(),
                    edges=trail['edges'].tolist(), target_timestamps_us=trail['target_timestamps_us'].tolist(),
                    used_delta_t_s=trail['used_delta_t_s']) for trail in self.trails['models']}),
            view_mode=self.mode, target_focus=self.focused, window_size=[self.window.size.width, self.window.size.height],
            graphics=self.diagnostics, open3d_version=self.o3d.__version__)
        def done(image):
            ok = self.o3d.io.write_image(str(target), image)
            def finish():
                self.capturing = False; self.widget.enabled = True
                if not ok:
                    raise RuntimeError('Capture failed: '+str(target))
                target.with_suffix('.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False)+'\n')
                self.captures.append(str(target)); self.smoke_waiting = False
                print('CAPTURE '+str(target), flush=True)
            self.app.post_to_main_thread(self.window, finish)
        self.widget.scene.scene.render_to_image(done)

    def on_tick(self):
        if self.camera_pending and self.widget.frame.width > 0:
            self.reset_view()
            if self.restored:
                saved = dict(self.restored['camera'])
                # Older captures used a moving source origin. Convert the saved
                # camera into the new fixed frame without moving the real view.
                new_from_old = self.world_to_view @ np.linalg.inv(np.asarray(self.restored['world_to_view']))
                saved['model_matrix'] = (new_from_old @ np.asarray(saved['model_matrix'])).tolist()
                saved['view_matrix'] = (np.asarray(saved['view_matrix']) @ np.linalg.inv(new_from_old)).tolist()
                differences = restore_camera(self.widget.scene.camera, saved, self.rendering)
                if max(differences.values()) > 2e-4:
                    raise RuntimeError('Capture camera restoration mismatch: '+str(differences))
                self.camera_restore_check = differences
                print('CAMERA RESTORE '+json.dumps(differences), flush=True)
            self.camera_pending = False; self.last_action = time.monotonic()
            return True
        self.refresh_box_edges()
        if not self.args.smoke_test or self.capturing or time.monotonic()-self.last_action < .5:
            return False
        self.last_action = time.monotonic()
        if self.restored:
            if not self.captures:
                self.snapshot(); return True
            self.finish_smoke(); return False
        if self.smoke_index == 0:
            original = self.row
            from types import SimpleNamespace
            for name in ('G', 'C', 'B', 'E', 'P', 'N', 'H', 'V', 'F'):
                event = SimpleNamespace(type=self.gui.KeyEvent.DOWN, key=getattr(self.gui.KeyName, name))
                self.on_key(event); self.on_key(event)
            for key in ('ONE', 'TWO', 'THREE', 'FOUR', 'FIVE', 'SIX', 'SEVEN', 'EIGHT', 'NINE')[:len(self.visible)]:
                event = SimpleNamespace(type=self.gui.KeyEvent.DOWN, key=getattr(self.gui.KeyName, key))
                self.on_key(event); self.on_key(event)
            self.step(1); self.step(-1); self.row = original; self.draw()
            saved = camera_parameters(self.widget.scene.camera, self.widget.frame)
            self.mode = '3d'; self.reset_view()
            difference = restore_camera(self.widget.scene.camera, saved, self.rendering)
            if max(difference.values()) > 2e-4:
                raise RuntimeError('Camera roundtrip mismatch: '+str(difference))
            self.mode = 'bev'; self.focus_target(); self.focus_target(); self.reset_view()
            self.verify_display_controls()
            self.tested_controls += ['model toggles', 'same-instance previous/next', 'BEV/3D', 'target zoom', 'camera restore']
        if self.smoke_waiting:
            self.snapshot(); return True
        if self.smoke_index < len(self.smoke_rows):
            if self.smoke_categories:
                self.choose_case(self.smoke_categories[self.smoke_index], 0)
            else:
                self.row = self.smoke_rows[self.smoke_index]; self.draw(); self.reset_view()
            self.smoke_index += 1; self.smoke_waiting = True
            # Wait one tick after geometry/camera change before capture.
            return True
        if len(self.captures) < len(self.smoke_rows):
            self.snapshot(); return True
        self.finish_smoke()
        return False

    def verify_display_controls(self):
        """Exercise the actual renderer/callbacks; no tracking or model inference."""
        from types import SimpleNamespace
        camera = self.widget.scene.camera
        original_row, original_source = self.row, self.flags['source']
        original_mode = self.mode
        self.set_flag('source', False)
        if self.widget.scene.has_geometry('source_box') or self.widget.scene.has_geometry('common_source'):
            raise RuntimeError('Source GT toggle left cyan geometry visible')
        self.set_flag('source', original_source)
        for index, trail in enumerate(self.trails['models']):
            alias = trail['alias']
            if len(trail['states']) and self.visible[alias]:
                if not self.widget.scene.has_geometry('prediction_'+str(index)+'_endpoint_'+str(len(trail['states'])-1)):
                    raise RuntimeError('Missing accumulated prediction node')
                if self.widget.scene.has_geometry('prediction_'+str(index)+'_endpoint_'+str(len(trail['states']))):
                    raise RuntimeError('Unexpected future or duplicate node')
                for suffix in ('_heading_0', '_displacement_0'):
                    if self.widget.scene.has_geometry('prediction_'+str(index)+suffix):
                        raise RuntimeError('Prediction history must not contain extra heading/displacement lines')
                box_name = 'prediction_'+str(index)+'_boxes'
                expected_box = self.flags['boxes'] and self.predictions[index]['status'] == 'available'
                if self.widget.scene.has_geometry(box_name) != expected_box:
                    raise RuntimeError('Current prediction bbox visibility mismatch')
                if expected_box and len(self.box_lines[box_name].lines) != 13:
                    raise RuntimeError('Only the current prediction may have a bbox')
                if bool(len(trail['edges'])) != self.widget.scene.has_geometry('prediction_'+str(index)+'_trail_edges'):
                    raise RuntimeError('Accumulated prediction edges mismatch')
                self.set_model(alias, False)
                if any(self.widget.scene.has_geometry('prediction_'+str(index)+suffix) for suffix in ('_endpoint_0', '_trail_edges', '_boxes')):
                    raise RuntimeError('Model toggle left prediction history visible')
                self.set_model(alias, True)
        original_boxes = self.flags['boxes']
        self.set_flag('boxes', False)
        if self.box_lines or any(self.widget.scene.has_geometry('prediction_'+str(i)+'_boxes') for i in range(len(self.predictions))):
            raise RuntimeError('Boxes toggle left bbox geometry visible')
        self.set_flag('boxes', original_boxes)
        for mode in ('bev', '3d'):
            self.mode = mode; self.draw(); self.reset_view()
            start = camera_parameters(camera, self.widget.frame)
            event = SimpleNamespace(type=self.gui.MouseEvent.WHEEL, wheel_dy=1., wheel_is_trackpad=False)
            if self.on_mouse(event) != self.gui.Widget.EventCallbackResult.CONSUMED:
                raise RuntimeError('Wheel default handler was not suppressed')
            zoomed = camera_parameters(camera, self.widget.frame)
            if mode == 'bev':
                if zoomed['frustum'][3] >= start['frustum'][3]:
                    raise RuntimeError('BEV wheel did not zoom in')
            else:
                distances = [np.linalg.norm(np.asarray(p['model_matrix'])[:3, 3]-self.target_position) for p in (start, zoomed)]
                if distances[1] >= distances[0]:
                    raise RuntimeError('3D wheel did not zoom in')
            before = np.asarray(camera.get_model_matrix(), dtype=float)
            offset = before[:3, 3]-self.target_position
            projection = np.asarray(camera.get_projection_matrix()).copy()
            fixed_frame = self.world_to_view.copy()
            trail_counts = [len(trail['states']) for trail in self.trails['models']]
            self.step(1)
            np.testing.assert_array_equal(self.world_to_view, fixed_frame)
            after = np.asarray(camera.get_model_matrix(), dtype=float)
            np.testing.assert_allclose(after[:3, 3]-self.target_position, offset, rtol=0, atol=2e-4)
            np.testing.assert_allclose(after[:3, :3], before[:3, :3], rtol=0, atol=2e-5)
            np.testing.assert_allclose(camera.get_projection_matrix(), projection, rtol=0, atol=2e-5)
            np.testing.assert_allclose(self.widget.center_of_rotation, self.target_position, rtol=0, atol=2e-5)
            clip = np.asarray(camera.get_projection_matrix()) @ np.asarray(camera.get_view_matrix()) @ np.r_[self.target_position, 1.]
            np.testing.assert_allclose(clip[:2]/clip[3], [0., 0.], rtol=0, atol=2e-5)
            self.row = original_row; self.draw()
            if [len(trail['states']) for trail in self.trails['models']] != trail_counts:
                raise RuntimeError('Backward navigation changed or duplicated history')
            event.wheel_dy = -1.; self.on_mouse(event)
            restored = camera_parameters(camera, self.widget.frame)
            np.testing.assert_allclose(restored['projection_matrix'], start['projection_matrix'], rtol=0, atol=2e-5)
            np.testing.assert_allclose(restored['view_matrix'], start['view_matrix'], rtol=0, atol=2e-4)
        self.mode = original_mode; self.draw(); self.reset_view()
        self.tested_controls += ['cyan source checkbox hides box and node', 'accumulated prediction nodes and same-model edges',
                                 'current prediction bboxes restored, B/model toggles control visibility', 'box edges use 4px screen-space ribbons',
                                 'model toggle hides/restores entire trail', 'fixed first-source frame on forward/backward navigation',
                                 'wheel zoom in/out BEV and perspective', 'GT-centered step preserves orientation and zoom']

    def finish_smoke(self):
        output = resolve(self.args.output_dir); output.mkdir(parents=True, exist_ok=True)
        (output/'gui_validation.json').write_text(json.dumps(dict(graphics=self.diagnostics,
            tested_controls=self.tested_controls, captures=self.captures, context_error=self.context_error,
            camera_restore_check=self.camera_restore_check,
            prediction_display='accumulated_nodes_and_edges_with_current_bbox', box_edge_width_px=BOX_EDGE_WIDTH_PX,
            independent_one_step=True, passed=True), indent=2)+'\n')
        # Window iteration is active inside the tick callback. Defer removal
        # until the application processes its main-thread callback queue.
        self.args.smoke_test = False
        self.app.post_to_main_thread(self.window, self.window.close)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-dir', type=Path)
    parser.add_argument('--config', type=Path, default=Path('config/compare_trajectories.yaml'))
    parser.add_argument('--add-run', nargs=3, action='append', default=[], metavar=('ALIAS', 'EVAL_DIR', 'MODEL_KEY'))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--sample-id')
    selection.add_argument('--case', help='Category from selected_cases.json')
    parser.add_argument('--index', type=int, default=0, help='Zero-based case index')
    parser.add_argument('--models', nargs='+', help='Initially visible model aliases')
    parser.add_argument('--dataroot', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('Fusion_Poly_EXP/visualization/motion_prediction_compare'))
    parser.add_argument('--no-context', action='store_true', help='NPZ only, with no nuScenes sensor context')
    parser.add_argument('--context-radius-m', type=float)
    parser.add_argument('--focus-radius-m', type=float)
    parser.add_argument('--width', type=int)
    parser.add_argument('--height', type=int)
    parser.add_argument('--restore-view', type=Path, help='Capture JSON; restores sample/layers/camera/add-run sources')
    parser.add_argument('--validate-only', action='store_true', help='Saved-data checks only, no GUI')
    parser.add_argument('--smoke-test', action='store_true', help='Real GUI controls/capture and exit')
    parser.add_argument('--smoke-cases', nargs='+', help='Capture these categories, default first two and last')
    return parser


def main():
    parser = build_parser(); args = parser.parse_args()
    restored = json.loads(resolve(args.restore_view).read_text()) if args.restore_view else None
    context = restored.get('source_context', {}) if restored else {}
    args.dataroot = args.dataroot or context.get('dataroot', Path.home()/'dataset/nuScenes/full_trainval')
    if args.context_radius_m is None:
        args.context_radius_m = context.get('radius_m', 25.)
    if args.focus_radius_m is None:
        args.focus_radius_m = restored.get('focus_radius_m', 4.) if restored else 4.
    args.width = args.width if args.width is not None else (restored['window_size'][0] if restored else 1600)
    args.height = args.height if args.height is not None else (restored['window_size'][1] if restored else 1000)
    if args.width < 900 or args.height < 850 or not np.isfinite([args.context_radius_m, args.focus_radius_m]).all() or min(args.context_radius_m, args.focus_radius_m) <= 0:
        parser.error('Use width>=900, height>=850, positive finite radii')
    if restored and args.eval_dir and resolve(args.eval_dir) != resolve(restored['base_eval_dir']):
        parser.error('--restore-view requires the captured base eval directory')
    directory = args.eval_dir or (restored['base_eval_dir'] if restored else 'Fusion_Poly_EXP/evaldata/unified_motion_20261215')
    comparison = Comparison(resolve(directory))
    if restored:
        for path, expected in restored['input_hashes'].items():
            if digest(path) != expected:
                raise ValueError('Capture input changed: '+path)
        for source in restored['models']:
            if source['alias'] not in comparison.base.models:
                comparison.add_run(source['alias'], source['eval_dir'], source['model_key'])
    for alias, path, key in args.add_run:
        comparison.add_run(alias, resolve(path), key)
    styles = model_styles(comparison.layers, yaml.safe_load(resolve(args.config).read_text()))
    if restored:
        styles.update({name: value for name, value in restored['styles'].items() if name in styles})
    if args.sample_id:
        if args.sample_id not in comparison.base.index:
            parser.error('sample_id not found')
        row = comparison.base.index[args.sample_id]
    elif args.case:
        row = comparison.case_row(args.case, args.index)
    elif restored:
        row = comparison.base.index[restored['selection']['sample_id']]
    elif comparison.available_categories():
        row = comparison.case_row(comparison.available_categories()[0], args.index)
    else:
        row = 0
    if args.validate_only:
        available = comparison.available_categories()
        categories = args.smoke_cases or list(dict.fromkeys(available[:2]+available[-1:]))
        indices = list(dict.fromkeys([row]+[comparison.case_row(name, 0) for name in categories]))
        records = [comparison.report(i) for i in indices]
        output = resolve(args.output_dir); output.mkdir(parents=True, exist_ok=True)
        path = output/'data_validation.json'; path.write_text(json.dumps(dict(cases=records,
            common_atol=1e-8, exact_timestamps=True, inference_executed=False), indent=2, ensure_ascii=False)+'\n')
        print(path); print(json.dumps(records, indent=2, ensure_ascii=False)); return
    diagnostics = gpu_diagnostics(True)
    from open3d.visualization import gui
    gui.Application.instance.initialize()
    viewer = MotionViewer(comparison, styles, row, args, restored, diagnostics)
    gui.Application.instance.run()
    return viewer


if __name__ == '__main__':
    main()

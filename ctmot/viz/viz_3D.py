"""In-memory observation viewer adapted from utils/viz_3D.py.

All 3D geometry uses the current observation ego coordinate system (FLU).
LiDAR: sensor -> capture ego -> global -> current ego. Detection boxes are
already global. RGB is displayed at each camera's actual timestamp.
"""
import numpy as np
import cv2
from pyquaternion import Quaternion
from nuscenes.utils.data_classes import Box
from utils.viz import project_box_edges

CAMERAS = ('CAM_FRONT_LEFT', 'CAM_BACK_LEFT', 'CAM_FRONT',
           'CAM_BACK', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT')
EDGES = ((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
         (0,4),(1,5),(2,6),(3,7))


def rigid_transform(record):
    """T_parent_child, following the original visualizer's convention."""
    matrix = np.eye(4)
    matrix[:3,:3] = Quaternion(record['rotation']).rotation_matrix
    matrix[:3,3] = record['translation']
    return matrix


def transform_points(points, matrix):
    return np.asarray(points, dtype=np.float64) @ matrix[:3,:3].T + matrix[:3,3]


def observation_world_to_view(step):
    """Global -> current ego, not LiDAR/camera sensor coordinates.

    Keyframes use the LiDAR capture pose. Mid steps use the latest camera's
    capture ego pose, matching the loader's query timestamp convention.
    Camera extrinsics must not be included in this reference transform.
    """
    if step['is_key_frame']:
        sensor = step['lidar']
        if sensor is None:
            raise ValueError('Keyframe is missing its LiDAR ego pose')
    else:
        sensor = max(step['cameras'].values(), key=lambda item: item['timestamp_us'])
        if sensor['timestamp_us'] != step['query_timestamp_us']:
            raise ValueError('Mid query timestamp does not match latest camera pose')
    return np.linalg.inv(rigid_transform(sensor['ego_pose']))


def scene_ego_poses(steps):
    """One recorded global ego pose per input step, never interpolated.

    Mid poses are camera capture ego poses at the exact query timestamp;
    camera sensor extrinsics are not part of an ego pose. Missing poses are
    skipped rather than replaced by another step's pose.
    """
    poses = []
    for step in steps:
        if step['is_key_frame']:
            sensor = step.get('lidar')
        else:
            sensor = next((camera for camera in step.get('cameras', {}).values()
                           if camera.get('timestamp_us') == step['query_timestamp_us']
                           and camera.get('ego_pose') is not None), None)
        if sensor is not None and sensor.get('ego_pose') is not None:
            poses.append(rigid_transform(sensor['ego_pose']))
    return poses


def observation_geometry(step, world_to_view, score_threshold=0.0):
    """Pure geometry conversion; never modifies cached inputs."""
    points = np.empty((0,3))
    if step['lidar'] is not None:
        lidar = step['lidar']
        transform = world_to_view @ rigid_transform(lidar['ego_pose']) @ rigid_transform(lidar['calibrated_sensor'])
        points = transform_points(lidar['data'][:,:3], transform)
        points = points[np.isfinite(points).all(axis=1)]
    corners, lines = [], []
    for det in step['detections_3d']:
        if det['detection_score'] < score_threshold:
            continue
        box = Box(det['translation'], det['size'], Quaternion(det['rotation']))
        corners.append(transform_points(box.corners().T, world_to_view))
        offset = (len(corners)-1)*8
        lines.extend([(a+offset,b+offset) for a,b in EDGES])
    return points, np.concatenate(corners) if corners else np.empty((0,3)), np.asarray(lines,dtype=np.int32).reshape(-1,2)


def track_trajectories(steps):
    """Global bbox centers from snapshots through the displayed step only.

    A dead track's trail ends at its last live snapshot; ID changes start a
    separate trail. Never add centers by extrapolating or visiting GUI frames.
    """
    trails = {}
    for step in steps:
        for track in step.get('tracks', []):
            trail = trails.setdefault(track['id'], {
                'id': track['id'], 'color_scalar': track.get('color_scalar', (.31, 1., .31)),
                'centers': [],
            })
            trail['centers'].append(np.asarray(track['box'].center, dtype=float).copy())
    return list(trails.values())


def render_camera_observations(step, camera, score_threshold=0.0,
                               show_tracks=True, show_gt=True):
    """Return an RGB copy with D2 rectangles (mid) or D3 wireframes (key).

    Global D3 boxes -> camera capture ego -> camera optical frame -> pixels.
    This projection is independent of the interactive 3D view's ego reference.
    Boxes retain their detection timestamp; no object motion extrapolation.
    """
    sensor = step['cameras'][camera]
    image = sensor['data'].copy()
    height, width = image.shape[:2]
    count = 0
    if step['is_key_frame']:
        for det in step['detections_3d']:
            if det['detection_score'] < score_threshold:
                continue
            box = Box(det['translation'], det['size'], Quaternion(det['rotation']))
            segments = project_box_edges(box, sensor['ego_pose'],
                                         sensor['calibrated_sensor'], width, height,
                                         heading=False)
            for a, b in segments:
                cv2.line(image, a, b, (255, 38, 204), 3, cv2.LINE_AA)
            count += bool(segments)
    else:
        for row in step['detections_2d'][camera]:
            # Detector format: original-image pixel xyxy, confidence, class ID.
            if len(row) != 6 or not np.isfinite(row).all():
                raise ValueError('Invalid 2D detection row: ' + str(row))
            x1, y1, x2, y2, score, _ = row
            if score < score_threshold:
                continue
            if x2 <= x1 or y2 <= y1:
                raise ValueError('Inverted/empty 2D detection box')
            if x2 < 0 or y2 < 0 or x1 >= width or y1 >= height:
                continue
            x1, x2 = np.clip([x1, x2], 0, width - 1).astype(int)
            y1, y2 = np.clip([y1, y2], 0, height - 1).astype(int)
            # Image is RGB, so cyan is (0,255,255), not OpenCV's BGR value.
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 3, cv2.LINE_AA)
            count += 1
    for box in step.get('ground_truth', []) if show_gt else []:
        for a, b in project_box_edges(box, sensor['ego_pose'], sensor['calibrated_sensor'],
                                      width, height, heading=False):
            cv2.line(image, a, b, (255, 255, 255), 2, cv2.LINE_AA)
    for track in step.get('tracks', []) if show_tracks else []:
        color = tuple(int(round(c*255)) for c in track.get('color_scalar', (.31, 1., .31)))
        segments = project_box_edges(track['box'], sensor['ego_pose'],
                                     sensor['calibrated_sensor'], width, height,
                                     heading=False)
        for a, b in segments:
            cv2.line(image, a, b, color, 3, cv2.LINE_AA)
        if segments:
            anchor = min((p for segment in segments for p in segment), key=lambda p: p[1])
            cv2.putText(image, str(track['id']), (anchor[0], max(18, anchor[1]-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2, cv2.LINE_AA)
    return image, count


class ObservationViewer:
    def __init__(self, scene, on_step=None, score_threshold=0.0):
        import open3d as o3d
        from open3d.visualization import gui, rendering
        self.o3d, self.gui, self.rendering = o3d, gui, rendering
        self.scene_data, self.on_step, self.threshold = scene, on_step, score_threshold
        # Full-scene poses are visualization-only; never sent to the tracker.
        self.ego_poses_global = scene_ego_poses(scene.steps)
        self.index = 0
        self.track_labels = []
        self.track_anchors = []
        self.show_points = self.show_detections = True
        self.show_tracks = self.show_gt = self.show_ego = True
        self.app = gui.Application.instance
        self.window = self.app.create_window('CTMOT | '+scene.name+' | observations',1600,1000)
        self.widget = gui.SceneWidget()
        self.widget.scene = rendering.Open3DScene(self.window.renderer)
        self.widget.scene.set_background([.035,.045,.06,1.])
        self.widget.set_view_controls(gui.SceneWidget.Controls.ROTATE_CAMERA)
        self.window.add_child(self.widget)
        self.controls = gui.Horiz(8,gui.Margins(8,4,8,4))
        for name,callback in [('Previous',lambda:self.set_position(self.index-1)),
                              ('Next',lambda:self.set_position(self.index+1)),('Reset view',self.reset_view)]:
            button=gui.Button(name);button.set_on_clicked(callback);self.controls.add_child(button)
        for name,attr in [('LiDAR points','show_points'),('3D detections','show_detections'),
                          ('Tracklets','show_tracks'),('Ground truth','show_gt'),('Ego poses','show_ego')]:
            box=gui.Checkbox(name);box.checked=True
            box.set_on_checked(lambda value,attribute=attr:self.set_layer(attribute,value))
            self.controls.add_child(box)
        self.window.add_child(self.controls)
        self.info=gui.Label('');self.window.add_child(self.info)
        self.images={};self.labels={}
        for camera in CAMERAS:
            self.labels[camera]=gui.Label(camera)
            self.images[camera]=gui.ImageWidget()
            self.window.add_child(self.labels[camera]);self.window.add_child(self.images[camera])
        self.window.set_on_layout(self.layout)
        self.widget.set_on_key(self.on_key)
        self.set_position(0)
        self.reset_view()
        self.window.set_on_tick_event(self.update_track_labels)

    def update_track_labels(self):
        """Compensate Open3D 0.19 Label3D's viewport Y-origin bug.

        SceneWidget.cpp draws labels at height - ndc_y - frame.y instead of
        height - ndc_y + frame.y. Offset in clip space, then unproject to the
        virtual label position. Actual box anchors stay in ego coordinates.
        Recompute after camera movement/resize; text remains 4px beside corner.
        """
        rect = self.widget.frame
        if rect.width <= 0 or rect.height <= 0:
            return False
        camera = self.widget.scene.camera
        matrix = np.asarray(camera.get_projection_matrix()) @ np.asarray(camera.get_view_matrix())
        inverse = np.linalg.inv(matrix)
        changed = False
        for label, (anchor, text) in zip(self.track_labels, self.track_anchors):
            clip = matrix @ np.append(anchor, 1.)
            visible = np.isfinite(clip).all() and clip[3] > 0
            if visible:
                ndc = clip[:3]/clip[3]
                visible = np.all(np.abs(ndc) <= 1)
            new_text = text if visible else ''
            if label.text != new_text:
                label.text = new_text
                changed = True
            if visible:
                ndc[0] += 8./rect.width
                ndc[1] -= 4.*rect.y/rect.height
                position = inverse @ np.append(ndc, 1.)
                position = position[:3]/position[3]
                if not np.allclose(label.position, position, rtol=0, atol=1e-6):
                    label.position = position
                    changed = True
        if changed:
            self.widget.force_redraw()
        return changed

    def layout(self, context):
        rect=self.window.content_rect
        top=90
        self.controls.frame=self.gui.Rect(rect.x,rect.y,rect.width,36)
        self.info.frame=self.gui.Rect(rect.x+8,rect.y+38,rect.width-16,48)
        left=int(rect.width*.5);right=rect.width-left
        self.widget.frame=self.gui.Rect(rect.x,rect.y+top,left,rect.height-top)
        # Six simultaneous images: front/rear columns, left/center/right rows.
        cell_w=right//2;cell_h=max(1,(rect.height-top)//3)
        for i,camera in enumerate(CAMERAS):
            row,col=divmod(i,2);x=rect.x+left+col*cell_w;y=rect.y+top+row*cell_h
            self.labels[camera].frame=self.gui.Rect(x+3,y,cell_w-6,40)
            image_h=min(cell_h-44,int((cell_w-6)*900/1600))
            self.images[camera].frame=self.gui.Rect(x+3,y+42,cell_w-6,max(1,image_h))

    def on_key(self,event):
        gui=self.gui
        if event.type==gui.KeyEvent.DOWN:
            if event.key==gui.KeyName.RIGHT:self.set_position(self.index+1)
            elif event.key==gui.KeyName.LEFT:self.set_position(self.index-1)
            elif event.key==gui.KeyName.R:self.reset_view()
            else:return gui.Widget.EventCallbackResult.IGNORED
            return gui.Widget.EventCallbackResult.HANDLED
        return gui.Widget.EventCallbackResult.IGNORED

    def set_layer(self,attribute,value):
        setattr(self,attribute,value);self.draw_geometry()
        if attribute in ('show_tracks', 'show_gt'):
            self.draw_images()

    def set_position(self,index):
        if index<0 or index>=len(self.scene_data.steps):return
        self.index=index;step=self.scene_data.steps[index]
        if self.on_step is not None:self.on_step(step)
        self.draw_geometry()
        self.draw_images()

    def draw_images(self):
        step=self.scene_data.steps[self.index]
        ref=step['query_timestamp_us']
        for camera in CAMERAS:
            sensor=step['cameras'][camera]
            image,count=render_camera_observations(step,camera,self.threshold,
                                                   self.show_tracks,self.show_gt)
            image=cv2.resize(image,(640,360),interpolation=cv2.INTER_AREA)
            self.images[camera].update_image(self.o3d.geometry.Image(np.ascontiguousarray(image)))
            overlay='D3 projected' if step['is_key_frame'] else 'D2'
            self.labels[camera].text='{} | {}: {}\n{:+.3f} ms vs reference'.format(
                camera,overlay,count,(sensor['timestamp_us']-ref)/1000)
        self.window.set_needs_layout();self.widget.force_redraw()
        self.window.post_redraw()

    def draw_geometry(self):
        step=self.scene_data.steps[self.index]
        self.world_to_view=observation_world_to_view(step)
        points,corners,lines=observation_geometry(step,self.world_to_view,self.threshold)
        self.widget.scene.clear_geometry()
        for label in self.track_labels:
            self.widget.remove_3d_label(label)
        self.track_labels = []
        self.track_anchors = []
        for index, box in enumerate(step.get('ground_truth', []) if self.show_gt else []):
            gt_corners = transform_points(box.corners().T, self.world_to_view)
            geometry = self.o3d.geometry.LineSet(self.o3d.utility.Vector3dVector(gt_corners),
                                                self.o3d.utility.Vector2iVector(EDGES))
            geometry.paint_uniform_color([1., 1., 1.])
            material = self.rendering.MaterialRecord();material.shader='unlitLine';material.line_width=2.
            self.widget.scene.add_geometry('gt_{}'.format(index), geometry, material)
        for track in step.get('tracks', []) if self.show_tracks else []:
            corners_view = transform_points(track['box'].corners().T, self.world_to_view)
            lineset = self.o3d.geometry.LineSet(self.o3d.utility.Vector3dVector(corners_view),
                                               self.o3d.utility.Vector2iVector(EDGES))
            color = track.get('color_scalar', (.31, 1., .31))
            lineset.paint_uniform_color(color)
            material = self.rendering.MaterialRecord();material.shader='unlitLine';material.line_width=3.
            self.widget.scene.add_geometry('track_{}'.format(track['id']), lineset, material)
            # Attach to the very same box vertex, without a world-Z offset.
            # Box corner 0 is the local front/top corner; using a fixed corner
            # also avoids anchor jumping when ego roll/pitch changes.
            anchor = corners_view[0].copy()
            self.track_anchors.append((anchor, str(track['id'])))
            label = self.widget.add_3d_label(anchor, '')
            label.color = self.gui.Color(*color)
            self.track_labels.append(label)
        if self.show_tracks:
            # Spheres share the same current-ego transform as boxes and LiDAR.
            for trail in track_trajectories(self.scene_data.steps[:self.index+1]):
                centers = transform_points(trail['centers'], self.world_to_view)
                spheres = self.o3d.geometry.TriangleMesh()
                for center in centers:
                    sphere = self.o3d.geometry.TriangleMesh.create_sphere(radius=.15, resolution=4)
                    sphere.translate(center)
                    spheres += sphere
                spheres.paint_uniform_color(trail['color_scalar'])
                material = self.rendering.MaterialRecord();material.shader='defaultUnlit'
                self.widget.scene.add_geometry('trajectory_{}'.format(trail['id']), spheres, material)
        if self.show_points and len(points):
            cloud=self.o3d.geometry.PointCloud(self.o3d.utility.Vector3dVector(points))
            cloud.paint_uniform_color([.65,.72,.78])
            mat=self.rendering.MaterialRecord();mat.shader='defaultUnlit';mat.point_size=2.
            self.widget.scene.add_geometry('lidar',cloud,mat)
        if self.show_detections and len(lines):
            boxes=self.o3d.geometry.LineSet(self.o3d.utility.Vector3dVector(corners),self.o3d.utility.Vector2iVector(lines))
            boxes.paint_uniform_color([1.,.15,.8])
            mat=self.rendering.MaterialRecord();mat.shader='unlitLine';mat.line_width=2.
            self.widget.scene.add_geometry('detections',boxes,mat)
        if self.show_ego:
            axes=self.o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.)
            mat=self.rendering.MaterialRecord();mat.shader='defaultUnlit'
            self.widget.scene.add_geometry('ego_axes',axes,mat)
            # Each small RGB triad represents one recorded step. Re-express all
            # poses in current ego coordinates so clouds/boxes remain aligned.
            trail = self.o3d.geometry.TriangleMesh()
            for pose in self.ego_poses_global:
                triad = self.o3d.geometry.TriangleMesh.create_coordinate_frame(size=.6)
                triad.transform(self.world_to_view @ pose)
                trail += triad
            if self.ego_poses_global:
                self.widget.scene.add_geometry('scene_ego_poses',trail,mat)
        kind='KEY' if step['is_key_frame'] else 'MID (no 3D/LiDAR observation)'
        self.info.text=('{} | step {}/{} | {} | keyframe index {} | reference {} us\n'
                        'Current ego: X forward / Y left / Z up (m) | detections {}/{} | score >= {:.2f} | LiDAR {} points | scene ego poses {}/{}').format(
            self.scene_data.name,self.index+1,len(self.scene_data.steps),kind,step['keyframe_index'],
            step['query_timestamp_us'],len(corners)//8,len(step['detections_3d']),self.threshold,len(points),
            len(self.ego_poses_global),len(self.scene_data.steps))
        self.widget.force_redraw()
        self.window.post_redraw()

    def reset_view(self):
        bounds=self.o3d.geometry.AxisAlignedBoundingBox([-50,-50,-5],[50,50,15])
        self.widget.setup_camera(60.,bounds,[0,0,0])
        self.widget.scene.camera.look_at([0,0,0],[-25,-35,28],[0,0,1])
        self.widget.force_redraw()


def run_viewer(scene,on_step=None,score_threshold=0.0):
    from open3d.visualization import gui
    gui.Application.instance.initialize()
    viewer=ObservationViewer(scene,on_step,score_threshold)
    gui.Application.instance.run()
    return viewer

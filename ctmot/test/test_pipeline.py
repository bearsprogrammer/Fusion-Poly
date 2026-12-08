"""Single-scene Car-only CT prediction debugger with an optional Open3D GUI.

Preloads every input step used by High: keyframe/mid camera images, detections,
keyframe LiDAR and sensor metadata. Unused raw camera frames/LiDAR sweeps are
not loaded. NuScenes metadata and split detection JSONs are read at startup;
only selected-scene detections and sensor arrays are retained for stepping.
SDK metadata is retained for the original loader's camera transforms.

Images: RGB uint8. LiDAR: float32 (N, 5), native LiDAR coordinates, no transform.
Each sensor retains its own timestamp, calibration and ego pose. Mid reference
uses max(camera timestamps); per-camera queries remain a CT-Association TODO.
"""
import argparse
import json
import time
import sys
import copy
import yaml
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from nuscenes.eval.tracking.utils import category_to_tracking_name

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
CAMERAS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
           'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')


@dataclass
class SceneData:
    name: str
    split: str
    steps: list
    sensor_bytes: int
    load_seconds: float
    nusc: object = None


def read_sensor(nusc, token, image=False):
    record = nusc.get('sample_data', token)
    path = Path(nusc.dataroot) / record['filename']
    if image:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError('Cannot read camera image: {}'.format(path))
        array = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        array = np.fromfile(str(path), dtype=np.float32).reshape(-1, 5)
    array.flags.writeable = False
    return {
        'sample_data_token': token,
        'timestamp_us': int(record['timestamp']),
        'filename': str(path),
        'data': array,
        'calibrated_sensor': nusc.get('calibrated_sensor', record['calibrated_sensor_token']),
        'ego_pose': nusc.get('ego_pose', record['ego_pose_token']),
    }


def load_scene(scene_name, split, dataroot, detection_3d_path, detection_2d_path):
    started = time.perf_counter()
    if scene_name not in create_splits_scenes()[split]:
        raise ValueError('{} is not in the official {} split'.format(scene_name, split))
    version = 'v1.0-test' if split == 'test' else 'v1.0-trainval'
    nusc = NuScenes(version=version, dataroot=str(dataroot), verbose=True)
    scene = next((s for s in nusc.scene if s['name'] == scene_name), None)
    if scene is None:
        raise ValueError('Scene metadata not found: ' + scene_name)
    samples = {}
    token = scene['first_sample_token']
    while token:
        sample = nusc.get('sample', token)
        samples[token] = sample
        token = sample['next']
    frame_indices = {token: i+1 for i, token in enumerate(samples)}

    print('Reading detection files; keeping only {} ...'.format(scene_name), flush=True)
    with open(detection_3d_path) as f:
        all_3d = json.load(f)['results']
    detections_3d = {token: all_3d[token] for token in samples if token in all_3d}
    del all_3d
    if set(detections_3d) != set(samples):
        raise ValueError('3D input is missing {} scene keyframes'.format(len(set(samples)-set(detections_3d))))
    with open(detection_2d_path) as f:
        all_2d = json.load(f)
    detections_2d = {token: value for token, value in all_2d.items()
                     if token.split('_')[0] in samples}
    del all_2d
    if not set(samples).issubset(detections_2d):
        raise ValueError('2D input is missing scene keyframes')

    steps, sensor_cache = [], {}
    for token, cameras in detections_2d.items():
        sample_token = token.split('_')[0]
        sample = samples[sample_token]
        is_key = token in samples
        images, boxes_2d = {}, {}
        for camera in CAMERAS:
            entry = cameras[camera]
            if is_key:
                sd_token = sample['data'][camera]
                if isinstance(entry, dict) and entry['sample_data_token'] != sd_token:
                    raise ValueError('Keyframe camera token mismatch')
            else:
                sd_token = entry['sample_data_token']
            record = nusc.get('sample_data', sd_token)
            owner = nusc.get('sample', record['sample_token'])
            calibration = nusc.get('calibrated_sensor', record['calibrated_sensor_token'])
            if owner['scene_token'] != scene['token'] or nusc.get('sensor', calibration['sensor_token'])['channel'] != camera:
                raise ValueError('Camera record belongs to a different scene/channel')
            if sd_token not in sensor_cache:
                sensor_cache[sd_token] = read_sensor(nusc, sd_token, image=True)
            images[camera] = sensor_cache[sd_token]
            boxes_2d[camera] = entry['np_boxes'] if isinstance(entry, dict) else entry
        camera_times = {c: images[c]['timestamp_us'] for c in CAMERAS}
        reference_us = int(sample['timestamp']) if is_key else max(camera_times.values())
        lidar = None
        if is_key:
            sd_token = sample['data']['LIDAR_TOP']
            if sd_token not in sensor_cache:
                sensor_cache[sd_token] = read_sensor(nusc, sd_token)
            lidar = sensor_cache[sd_token]
        steps.append({
            'sample_token': token, 'parent_sample_token': sample_token,
            'scene_name': scene_name, 'scene_token': scene['token'],
            'keyframe_index': frame_indices[sample_token],
            'is_key_frame': is_key, 'timestamp_us': int(sample['timestamp']) if is_key else None,
            'query_timestamp_us': reference_us,
            'det_3d_timestamp_us': int(sample['timestamp']) if is_key else None,
            'lidar_timestamp_us': lidar['timestamp_us'] if lidar else None,
            'camera_timestamp_us': camera_times,
            'detections_3d': detections_3d[sample_token] if is_key else [],
            'detections_2d': boxes_2d, 'cameras': images, 'lidar': lidar,
            # Visualization only: never forwarded to the tracker/detection loader.
            'ground_truth': [nusc.get_box(ann_token) for ann_token in sample['anns']
                             if category_to_tracking_name(nusc.get('sample_annotation', ann_token)['category_name']) is not None]
                            if is_key else [],
        })
        if len(steps) % 10 == 0:
            print('Preloaded {}/{} steps'.format(len(steps), len(detections_2d)), flush=True)

    # Keep the original High input ordering; reject malformed ordering instead
    # of silently moving observations across keyframes.
    if not steps or not steps[0]['is_key_frame'] or steps[0]['sample_token'] != scene['first_sample_token']:
        raise ValueError('Scene must start at its first keyframe')
    for i, step in enumerate(steps):
        step['frame_id'] = i+1
        step['is_first_frame'] = i == 0
        step['delta_t_s'] = None if i == 0 else (step['query_timestamp_us']-steps[i-1]['query_timestamp_us'])*1e-6
        if i and step['delta_t_s'] <= 0:
            raise ValueError('Nonmonotonic scene input timestamps')
    key_count = sum(s['is_key_frame'] for s in steps)
    if key_count != scene['nbr_samples']:
        raise ValueError('Keyframe count differs from scene metadata')
    memory = sum(sensor['data'].nbytes for sensor in sensor_cache.values())
    return SceneData(scene_name, split, steps, memory, time.perf_counter()-started, nusc)


class TrackingSession:
    """Car-only CT tracker with original High preprocessing and snapshots."""
    def __init__(self, scene, config_path):
        from dataloader.nusc_loader import NuScenesloader
        from ctmot.main.ct_nusc_tracker import Tracker
        from data.script.NUSC_CONSTANT import CLASS_STR_TO_SEG_CLASS
        car_label = next(key for key, name in CLASS_STR_TO_SEG_CLASS.items() if name == 'car')
        with open(config_path) as stream:
            config = yaml.safe_load(stream)
        if config['basic']['freq'] != 'high':
            raise ValueError('This key/mid debugger requires a High config')
        config['basic']['split'] = scene.split
        det3, det2 = {}, {}
        for step in scene.steps:
            token = step['sample_token']
            if step['is_key_frame']:
                det3[token] = [det for det in step['detections_3d'] if det['detection_name'] == 'car']
                det2[token] = {cam: [row for row in boxes if row[-1] == car_label]
                              for cam, boxes in step['detections_2d'].items()}
            else:
                det2[token] = {cam: {'np_boxes': [row for row in boxes if row[-1] == car_label],
                              'sample_data_token': step['cameras'][cam]['sample_data_token']}
                              for cam, boxes in step['detections_2d'].items()}
        self.loader = NuScenesloader(None, None, None, None, config, preloaded={
            'nusc': scene.nusc, 'detector_3d': det3, 'detector_2d': det2,
            'first_tokens': [scene.steps[0]['sample_token']]})
        self.tracker = Tracker(config, scene.nusc)
        self.scene, self.completed = scene, 0

    def __call__(self, step):
        # Going back only reads snapshots; skipping ahead processes in order.
        while self.completed < step['frame_id']:
            current = self.scene.steps[self.completed]
            frame_data = self.loader[self.completed]
            frame_data.update({key: current[key] for key in (
                'det_3d_timestamp_us', 'lidar_timestamp_us', 'camera_timestamp_us',
                'query_timestamp_us')})
            self.tracker.tracking(frame_data)
            tracks = []
            for track_id, trajectory in self.tracker.valid_tras.items():
                state = trajectory[frame_data['frame_id']]
                box = state.update_box if state.update_box is not None else state.predict_box
                if box is not None:
                    tracks.append({'id': track_id, 'box': copy.deepcopy(box),
                                   'color_scalar': trajectory.color_scalar,
                                   'state': copy.deepcopy(state.update_state if state.update_state is not None else state.predict_state),
                                   'state_timestamp_us': trajectory.state_timestamp_us,
                                   'lifecycle': trajectory.life_management.state})
            current['tracks'] = tracks
            self.completed += 1
        process_step(step)


def process_step(step):
    """Breakpoint here: all current observations are already in memory.

    TrackingSession passes only the current step to the CT tracker.
    delta_t_s is the INPUT reference interval, not a track's prediction dt.
    """
    kind = 'KEY' if step['is_key_frame'] else 'MID'
    dt = '-' if step['delta_t_s'] is None else '{:.3f}ms'.format(step['delta_t_s']*1000)
    count_2d = sum(len(v) for v in step['detections_2d'].values())
    points = 0 if step['lidar'] is None else len(step['lidar']['data'])
    print('[{:03d}] {} sample={} ref_us={} input_dt={} 3D={} 2D={} LiDAR={} tracks={}'.format(
        step['frame_id'], kind, step['parent_sample_token'], step['query_timestamp_us'],
        dt, len(step['detections_3d']), count_2d, points, len(step.get('tracks', []))), flush=True)


def run_steps(scene, automatic=False, on_step=process_step):
    processed = 0
    for step in scene.steps:
        if not automatic:
            while True:
                try:
                    command = input('Enter/n: next step | q: quit > ').strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print('\nStopped: {}/{} steps'.format(processed, len(scene.steps)))
                    return processed
                if command == 'q':
                    return processed
                if command in ('', 'n'):
                    break
        on_step(step)
        processed += 1
    print('Scene complete: {} steps'.format(processed))
    return processed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', default='scene-1072')
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    parser.add_argument('--dataroot', type=Path, default=Path.home()/'dataset/nuScenes/full_trainval')
    parser.add_argument('--detection-3d', type=Path, default=REPO/'data/detector/val/nuscenes_val_centerpoint_3d.json')
    parser.add_argument('--detection-2d', type=Path, default=REPO/'data/utils/cascade_rcnn_4hz/nuscenes_val_cascade_2d_4hz.json')
    parser.add_argument('--auto', action='store_true', help='Validate all steps without waiting for input')
    parser.add_argument('--viz', action='store_true', help='Open interactive Open3D + six RGB views')
    parser.add_argument('--config', type=Path, default=REPO/'config/nusc_config_high.yaml')
    parser.add_argument('--score-threshold', type=float, default=0.0, help='Visualization-only 2D/3D detection score filter')
    args = parser.parse_args()
    if args.viz and args.auto:
        parser.error('--viz and --auto are mutually exclusive')
    if not 0 <= args.score_threshold <= 1:
        parser.error('--score-threshold must be between 0 and 1')
    if args.split != 'val' and ('/val/' in str(args.detection_3d) or 'nuscenes_val_' in args.detection_2d.name):
        parser.error('Provide matching --detection-3d and --detection-2d files for a non-val split')

    # load the scene data
    scene = load_scene(args.scene, args.split, args.dataroot, args.detection_3d, args.detection_2d)
    keys = sum(s['is_key_frame'] for s in scene.steps)
    print('READY {}: {} key + {} mid; sensor arrays {:.2f} GiB; loaded {:.1f}s'.format(
        scene.name, keys, len(scene.steps)-keys, scene.sensor_bytes/1024**3, scene.load_seconds), flush=True)
    session = TrackingSession(scene, args.config)
    if args.viz:
        from ctmot.viz.viz_3D import run_viewer
        run_viewer(scene, on_step=session, score_threshold=args.score_threshold)
    else:
        run_steps(scene, automatic=args.auto, on_step=session)


if __name__ == '__main__':
    main()

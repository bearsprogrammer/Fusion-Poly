"""
object's trajectory. A trajectory is a collection of information for each frame(nusc_object.py)
Two core functions: state predict and state update.
The 'state' here is generalized, including attribute info, motion info, geometric info, score info, etc.

In general, Poly-MOT combines count-based and confidence-based strategy to manage trajectory lifecycle. 
Specifically, we use the count-based strategy to initialize and unregister trajectories, while using the 
score-based strategy to penalize mismatched trajectories
"""
import random
from numbers import Integral
from tracking.nusc_life_manage import LifeManagement
from tracking.nusc_score_manage import ScoreManagement
from tracking.nusc_geometry_manage import GeometryManagement
from motion_module.nusc_object import FrameObject
from motion_module.kalman_filter import LinearKalmanFilter, ExtendKalmanFilter, IEKF
from ctmot.main.ct_motion import CTMotionPrediction


class Trajectory:
    def __init__(self, timestamp: int, config: dict, track_id: int, det_infos: dict,
                 ct_state_prediction: CTMotionPrediction):
        # init basic infos
        self.timestamp = timestamp

        # The initial filter state represents the birth detection's time.
        # `timestamp` above remains the frame index used by legacy managers.

        state_time = det_infos['det_3d_timestamp_us']
        if isinstance(state_time, bool) or not isinstance(state_time, Integral):
            raise TypeError('Track birth requires an integer det_3d_timestamp_us')
        self.state_timestamp_us = int(state_time)

        self.cfg, self.tracking_id, self.class_label = config, track_id, det_infos['np_array'][-1]
        if int(self.class_label) != 2 or self.cfg['motion_model']['model'][self.class_label] != 'CTRV' or self.cfg['geometry_model']['use'][self.class_label]:
            raise ValueError('CT trajectory currently supports Car / CTRV9 without geometry filter only')
        # Visualization-only RGB scalar, stable for this ID's lifetime.
        # Local RNG avoids changing the tracker/model's global random state.
        color_rng = random.Random('{}:{}'.format(det_infos['seq_id'], track_id))
        self.color_scalar = tuple(color_rng.uniform(.25, 1.) for _ in range(3))
        # manage tracklet's attribute
        self.life_management = LifeManagement(timestamp, config, self.class_label)
        # manage tracklet's score, predict/update/punish trackelet
        self.score_management = ScoreManagement(timestamp, config, self.class_label, det_infos)
        # manage for tracklet's motion/geometric infos
        KF_type = self.cfg['motion_model']['filter'][self.class_label]
        assert KF_type in ['LinearKalmanFilter', 'ExtendKalmanFilter', 'IEKF'], "must use specific kalman filter"
        self.motion_management = globals()[KF_type](timestamp, config, track_id, det_infos)

        # Shared weights/solver; all motion state and timestamps remain local.
        if not isinstance(ct_state_prediction, CTMotionPrediction):
            raise TypeError('ct_state_prediction must be a CTMotionPrediction')
        self.ct_state_prediction = ct_state_prediction

        # decouple size and z-position (constant) from motion management, reduce computational overhead
        if self.cfg['geometry_model']['use'][self.class_label]:
            self.geometry_management = GeometryManagement(timestamp, det_infos, self.motion_management[timestamp], self.cfg['geometry_model'])
            
    def ct_state_predict(self, 
                         timestamp: int, 
                         is_key_frame: bool,
                         query_timestamp_us: int,
                         ) -> None:
        """
        predict trajectory's state
        :param timestamp: current frame id
        """
        if timestamp in self.motion_management.frame_objects:
            raise ValueError('Frame already predicted: {}'.format(timestamp))
        motion = self.motion_management
        prediction = self.ct_state_prediction.predict(
            state=motion.state, state_timestamp_us=self.state_timestamp_us,
            query_timestamp_us=query_timestamp_us, with_jacobian=True)
        self.timestamp = motion.timestamp = timestamp
        self.life_management.predict(timestamp, is_key_frame)
        motion.F = prediction['transition_jacobian']
        if is_key_frame:
            motion.P = motion.F * motion.P * motion.F.T + motion.Q
        # Match the original mid-frame covariance policy (no P/Q propagation).
        # TODO(CT-Covariance, after trained Neural ODE integration):
        # Accumulate mid-interval flow Jacobians and propagate covariance
        # over actual timestamps; compose in time order (F_total = F_n ... F_1).
        # Account for process noise consistently without double-counting
        # intervals/noise at the next keyframe; validate before replacing
        # the current keyframe-only policy. Requested 2026-12-09.
        motion.state = prediction['state'].copy()
        motion.addFrameObject(timestamp, {
            'inner_state': motion.state.copy(),
            'exter_state': motion.getOutputInfo(motion.state),
            'cov_mat': motion.P[:2, :2].copy(),
        }, 'predict')
        self.state_timestamp_us = prediction['state_timestamp_us']
        self.last_ct_prediction = prediction

        if self.cfg['geometry_model']['use'][self.class_label]:
            self.geometry_management.predict(timestamp, self.motion_management[timestamp])
        self.score_management.predict(timestamp, is_key_frame, self.motion_management[timestamp])
    
    def state_predict(self, timestamp: int, is_key_frame: bool) -> None:
        """
        predict trajectory's state
        :param timestamp: current frame id
        """
        self.timestamp = timestamp
        self.life_management.predict(timestamp, is_key_frame) # whether or not diverse high and low frequency, need to be considered
        self.motion_management.predict(timestamp, is_key_frame)
        if self.cfg['geometry_model']['use'][self.class_label]:
            self.geometry_management.predict(timestamp, self.motion_management[timestamp])
        self.score_management.predict(timestamp, is_key_frame, self.motion_management[timestamp])
    
    def state_update(self, timestamp: int, det: dict = None) -> None:
        """
        update trajectory's state
        :param timestamp: current frame id
        :param det: dict, detection infos under different data format
            {
                'nusc_box': NuscBox,
                'np_array': np.array,
                'has_velo': bool, whether the detetor has velocity info
            }
        """
        # Prediction already advanced to this observation's reference time.
        if timestamp != self.timestamp:
            raise ValueError('Correction requires prediction at the same frame')
        if det is not None and det.get('nusc_box') is not None:
            observation_time = det['det_3d_timestamp_us']
            if isinstance(observation_time, bool) or not isinstance(observation_time, Integral) or int(observation_time) != self.state_timestamp_us:
                raise ValueError('3D correction timestamp differs from predicted state timestamp')
        self.timestamp = timestamp
        self.motion_management.update(timestamp, det)
        # Keep state time at query for unmatched and async 2D updates too.
        if det is not None and det.get('nusc_box') is not None:
            self.state_timestamp_us = int(det['det_3d_timestamp_us'])
        if self.cfg['geometry_model']['use'][self.class_label]:
            self.geometry_management.update(timestamp, self.motion_management[timestamp], det)
        self.score_management.update(timestamp, self.motion_management[timestamp], det)
        self.life_management.update(timestamp, self.score_management, det)
        
    def __getitem__(self, item) -> FrameObject:
        return self.motion_management[item]
    
    def __len__(self) -> int:
        return len(self.motion_management)
    
    def __repr__(self) -> str:
        repr_str = 'tracklet status: {}, id: {}, score: {}, state: {}'
        return repr_str.format(self.life_management, self.tracking_id, 
                               self.score_management[self.timestamp],
                               self.motion_management[self.timestamp])

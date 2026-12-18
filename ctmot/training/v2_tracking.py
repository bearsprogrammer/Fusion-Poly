"""Car history for the existing Stage 1 variational tracking path."""
import math
from collections import deque
from numbers import Integral

import numpy as np

from ctmot.training.stage1_tracking import LearnedTracker


class PosteriorHistory:
    def __init__(self):
        self.states = deque(maxlen=3)
        self.after_miss = False

    def miss(self):
        self.states.clear()
        self.after_miss = True

    def append(self, state, timestamp_us):
        if isinstance(timestamp_us, bool) or not isinstance(timestamp_us, Integral):
            raise TypeError('Posterior timestamp must be integer microseconds')
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (9, 1) or not np.isfinite(state).all():
            raise ValueError('Expected finite corrected CTRV9 posterior')
        if self.states and timestamp_us <= self.states[-1][0]:
            raise ValueError('3D posterior timestamps must increase')
        self.states.append((int(timestamp_us), state[[0, 1, 7], 0].copy()))

    def context(self):
        if len(self.states) < 3:
            return None
        (ta, a), (tb, b), _ = self.states
        dt = (tb - ta) * 1e-6
        dyaw = b[2] - a[2]
        return (math.hypot(*(b[:2] - a[:2])) / dt,
                math.atan2(math.sin(dyaw), math.cos(dyaw)) / dt, dt)


class CountingTracker(LearnedTracker):
    """Count Car predictions for Vanilla using the original implementation."""
    def tras_predict(self):
        if self.original:
            count = sum(track.class_label == 2 for track in self.valid_tras.values())
            self.counters['car_predictions'] += int(count)
            self.counters['key_predictions' if self.is_key_frame else 'mid_predictions'] += int(count)
        return super().tras_predict()


class HistoryTracker(CountingTracker):
    def __init__(self, config, v1, v2):
        super().__init__(config, v1)
        self.v2 = v2
        self.histories = {}
        self.corrected = set()
        self.counters.update({f'{kind}_{event}': 0
                              for kind in ('v2_calls', 'fallback_initial', 'fallback_after_miss')
                              for event in ('key', 'mid')})

    def predict_car(self, tid, state, stamp):
        history = self.histories[tid]
        context = history.context()
        event = 'key' if self.is_key_frame else 'mid'
        if context is None:
            result = super().predict_car(tid, state, stamp)
            reason = 'after_miss' if history.after_miss else 'initial'
            self.counters[f'fallback_{reason}_{event}'] += 1
        else:
            result = self.v2.predict(state, stamp, self.query_us, with_jacobian=True, history_context=context)
            self.counters[f'v2_calls_{event}'] += 1
        return result

    def tras_update(self, associate_result, data_info):
        if self.is_key_frame:
            ids = list(self.valid_tras)
            self.corrected.update(ids[index] for key in ('m_asso_1', 'm_asso_2')
                                  for index in associate_result[key].values())
        return super().tras_update(associate_result, data_info)

    def advance(self, data, timestamp_us):
        if isinstance(timestamp_us, bool) or not isinstance(timestamp_us, Integral):
            raise TypeError('Query timestamp must be integer microseconds')
        if data['is_first_frame']:
            self.histories.clear()
        previous = set(self.histories)
        self.corrected.clear()
        super().advance(data, timestamp_us)
        # Only keyframe 3D births/corrections commit context. An unmatched key
        # breaks the chain after this event's association result is known.
        current = {}
        for tid, track in self.valid_tras.items():
            if track.class_label != 2:
                continue
            history = self.histories.get(tid)
            if history is None:
                if not self.is_key_frame:
                    raise RuntimeError('Car history must start at a 3D keyframe birth')
                history = PosteriorHistory()
            if self.is_key_frame:
                if tid not in previous or tid in self.corrected:
                    motion = track.motion_management
                    if motion.frame_objects[self.frame_id].update_state is None:
                        raise RuntimeError('Missing posterior for a 3D birth/correction')
                    history.append(motion.state, self.query_us)
                else:
                    history.miss()
            current[tid] = history
        self.histories = current

"""Car history for the existing Stage 1 variational tracking path."""
import math
from collections import deque
from numbers import Integral
from typing import NamedTuple

import numpy as np

from ctmot.training.stage1_tracking import LearnedTracker


DEFAULT_HISTORY_SIZE = 3


class HistoryState(NamedTuple):
    timestamp_us: int
    pose: np.ndarray
    updated: bool


class PosteriorHistory:
    def __init__(self, size: int = DEFAULT_HISTORY_SIZE):
        if isinstance(size, bool) or not isinstance(size, Integral) or size < 3:
            raise ValueError('History size must be an integer >= 3')
        self.size = int(size)
        self.states: deque[HistoryState] = deque(maxlen=self.size)
        self.after_miss = False

    def append(self, state, timestamp_us: int, *, updated: bool = True) -> bool:
        """Store one keyframe and report whether predictions filled the buffer."""
        if isinstance(timestamp_us, bool) or not isinstance(timestamp_us, Integral):
            raise TypeError('History timestamp must be integer microseconds')
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (9, 1) or not np.isfinite(state).all():
            raise ValueError('Expected finite CTRV9 history state')
        if self.states and timestamp_us <= self.states[-1].timestamp_us:
            raise ValueError('History timestamps must increase')
        if not updated:
            self.after_miss = True
            if not self.states:
                return False
        self.states.append(HistoryState(int(timestamp_us), state[[0, 1, 7], 0].copy(), updated))
        if len(self.states) == self.size and not any(node.updated for node in self.states):
            self.states.clear()
            return True
        return False

    def context(self):
        if len(self.states) < self.size:
            return None
        # Keep the checkpoint's three-state input semantics for every buffer size.
        a, b = self.states[-3], self.states[-2]
        dt = (b.timestamp_us - a.timestamp_us) * 1e-6
        dyaw = b.pose[2] - a.pose[2]
        return (math.hypot(*(b.pose[:2] - a.pose[:2])) / dt,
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
    def __init__(self, config, v1, v2, *, history_size: int = DEFAULT_HISTORY_SIZE):
        super().__init__(config, v1)
        self.v2 = v2
        self.history_size = history_size
        self.histories: dict[int, PosteriorHistory] = {}
        self.counters['history_buffer_resets'] = 0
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
            pattern = ''.join('U' if history.states[i].updated else 'P' for i in (-3, -2, -1))
            counter = f'v2_calls_{pattern}_{event}'
            self.counters[counter] = self.counters.get(counter, 0) + 1
        return result

    def advance(self, data, timestamp_us):
        if isinstance(timestamp_us, bool) or not isinstance(timestamp_us, Integral):
            raise TypeError('Query timestamp must be integer microseconds')
        if data['is_first_frame']:
            self.histories.clear()
        super().advance(data, timestamp_us)
        # Commit after association. Mid events use the keyframe history as-is.
        current = {}
        for tid, track in self.valid_tras.items():
            if track.class_label != 2:
                continue
            history = self.histories.get(tid)
            if history is None:
                if not self.is_key_frame:
                    raise RuntimeError('Car history must start at a 3D keyframe birth')
                history = PosteriorHistory(self.history_size)
                if track.motion_management.frame_objects[self.frame_id].update_state is None:
                    raise RuntimeError('Missing posterior for a 3D birth')
            if self.is_key_frame:
                frame = track.motion_management.frame_objects[self.frame_id]
                updated = frame.update_state is not None
                state = frame.update_state if updated else frame.predict_state
                if history.append(state, self.query_us, updated=updated):
                    self.counters['history_buffer_resets'] += 1
            current[tid] = history
        self.histories = current

import math

import numpy as np


class CTMotionPrediction:
    def __init__(self):
        self.dynamics = None
        self.solver = None

    def predict(self,
                state,
                state_timestamp_us: int,
                query_timestamp_us: int,
                )-> dict:

        for value in (state_timestamp_us, query_timestamp_us):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError("Timestamp must be integer microseconds")

        t0_us = int(state_timestamp_us)
        tq_us = int(query_timestamp_us)


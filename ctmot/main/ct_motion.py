import math

import numpy as np


class CTMotionPrediction:
    def __init__(self):
        pass
    def predict(self,
                query_timestamp: int,
                state_timestamp: int,
                is_key_frame: bool,
                state: np.matrix,
                )-> None:
        print("for CT Motion prediction")

        delta_t_sec = (query_timestamp - state_timestamp) * 1e-6

        pass
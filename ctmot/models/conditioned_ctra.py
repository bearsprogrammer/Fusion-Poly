"""History-conditioned constant turn rate and acceleration in CTRV9."""
import math

import torch
from torch import Tensor, nn


def analytic_ctra_transition(initial: Tensor, delta_t_s: Tensor,
                             acceleration: Tensor) -> Tensor:
    """Advance [..., x,y,z,w,l,h,speed,yaw,yaw_rate] in its input frame.

    The duration (s) and longitudinal acceleration (m/s²) each have one
    value per state. Acceleration and yaw rate are fixed over the interval.
    Yaw is unwrapped and longitudinal velocity follows the signed CTRA solution.
    """
    speed, yaw, yaw_rate = initial[..., 6], initial[..., 7], initial[..., 8]
    turn = yaw_rate * delta_t_s
    sinc_turn = torch.sinc(turn / math.pi)
    half_sinc_squared = torch.sinc(turn / (2 * math.pi)).square()

    # Integrals on u in [0, 1] of cos(turn*u) and sin(turn*u),
    # followed by the same integrals with an extra factor of u.
    cos_integral = sinc_turn
    sin_integral = 0.5 * turn * half_sinc_squared
    weighted_cos_integral = sinc_turn - 0.5 * half_sinc_squared

    # (sin(turn) - turn*cos(turn)) / turn² loses precision near zero.
    # Both branches must stay finite to preserve autograd at turn == 0.
    small_turn = turn.abs() < 0.1
    safe_turn = torch.where(small_turn, 1.0, turn)
    series_turn = torch.where(small_turn, turn, 0.0)
    turn_squared = series_turn.square()
    weighted_sin_series = series_turn * (
        1 / 3 + turn_squared * (-1 / 30 + turn_squared * (1 / 840 - turn_squared / 45360))
    )
    weighted_sin_integral = torch.where(
        small_turn, weighted_sin_series,
        (safe_turn.sin() - safe_turn * safe_turn.cos()) / safe_turn.square(),
    )

    distance_v = speed * delta_t_s
    distance_a = acceleration * delta_t_s.square()
    forward = distance_v * cos_integral + distance_a * weighted_cos_integral
    left = distance_v * sin_integral + distance_a * weighted_sin_integral
    cos_yaw, sin_yaw = yaw.cos(), yaw.sin()
    xy = initial[..., :2] + torch.stack(
        (cos_yaw * forward - sin_yaw * left, sin_yaw * forward + cos_yaw * left), dim=-1,
    )
    motion = torch.stack((speed + acceleration * delta_t_s, yaw + turn, yaw_rate), dim=-1)
    return torch.cat((xy, initial[..., 2:6], motion), dim=-1)


class HistoryConditionedCTRA(nn.Module):
    """Predict one interval acceleration from source speed/yaw rate and causal history."""

    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.hidden = nn.Linear(5, hidden_dim, dtype=torch.float64)
        self.output = nn.Linear(hidden_dim, 1, dtype=torch.float64)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, initial: Tensor, delta_t_s: Tensor, history_context: Tensor) -> Tensor:
        if (initial.shape[-1:] != (9,) or delta_t_s.shape != initial.shape[:-1]
                or history_context.shape != initial.shape[:-1] + (3,)):
            raise ValueError('Expected CTRV9 and one duration and history context per state')
        features = torch.cat((initial[..., [6, 8]], history_context), dim=-1)
        acceleration = self.output(torch.tanh(self.hidden(features))).squeeze(-1)
        return analytic_ctra_transition(initial, delta_t_s, acceleration)

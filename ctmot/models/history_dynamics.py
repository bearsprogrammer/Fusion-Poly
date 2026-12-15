"""V2 CTRV9 dynamics with one fixed, causal history state (training only)."""
import torch
from torch import nn


class HistoryConditionedCTRVDynamics(nn.Module):
    """Learn [longitudinal acceleration, angular acceleration] from 5 features.

    State: global [x,y,z,w,l,h,speed,yaw,yaw_rate]. Context:
    [history_speed (m/s), history_yaw_rate (rad/s), history_delta_t (s)].
    Context is an explicit interval input, never a dynamic state or mutable model
    attribute. No tracker/Jacobian interface is introduced by this module.
    """
    state_dim = 9

    def __init__(self, hidden_dim=32):
        super().__init__()
        self.hidden = nn.Linear(5, hidden_dim, dtype=torch.float64)
        self.output = nn.Linear(hidden_dim, 2, dtype=torch.float64)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, elapsed_s, state: torch.Tensor,
                history_context: torch.Tensor) -> torch.Tensor:
        if state.shape[-1] != 9 or history_context.shape != state.shape[:-1] + (3,):
            raise ValueError('Expected CTRV9 state and matching (...,3) history context')
        # Only these two features evolve along the ODE solution.
        features = torch.cat((state[..., [6, 8]], history_context), dim=-1)
        acceleration = self.output(torch.tanh(self.hidden(features)))
        speed, yaw, omega = state[..., 6], state[..., 7], state[..., 8]
        zero = torch.zeros_like(speed)
        return torch.stack((speed * torch.cos(yaw), speed * torch.sin(yaw),
                            zero, zero, zero, zero, acceleration[..., 0],
                            omega, acceleration[..., 1]), dim=-1)

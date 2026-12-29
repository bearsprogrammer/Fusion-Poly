"""V2 CTRV9 dynamics with one fixed, causal history state."""
import torch
from torch import nn


HISTORY_MODEL_VERSIONS = ('v2', 'v2.1')
FIRST_HEADING_VERSION = 'v2.1'
FIRST_HEADING_FRAME = 'first_observed_heading'


def history_checkpoint_version(checkpoint: dict) -> str:
    """Recognize legacy V2 and the first-heading runs made before explicit versioning."""
    config = checkpoint.get('config', {})
    frame = config.get('training_coordinate_frame', 'global')
    if frame not in ('global', FIRST_HEADING_FRAME):
        raise ValueError(f'Unknown history checkpoint training coordinate frame: {frame}')
    expected = FIRST_HEADING_VERSION if frame == FIRST_HEADING_FRAME else 'v2'
    if config.get('model_version', expected) != expected:
        raise ValueError('History checkpoint model version and training coordinate frame disagree')
    return expected


class HistoryConditionedCTRVDynamics(nn.Module):
    """Learn [longitudinal acceleration, angular acceleration] from 5 features.

    State: global [x,y,z,w,l,h,speed,yaw,yaw_rate]. Context:
    [history_speed (m/s), history_yaw_rate (rad/s), history_delta_t (s)].
    Context is an explicit interval input, never a dynamic state or mutable model
    attribute. The state Jacobian treats this interval input as constant.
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

    def state_jacobian(self, state, history_context):
        """Analytic df/dx, holding all three history features fixed."""
        if state.shape[-1] != 9 or history_context.shape != state.shape[:-1] + (3,):
            raise ValueError('Expected CTRV9 state and matching (...,3) history context')
        features = torch.cat((state[..., [6, 8]], history_context), dim=-1)
        hidden = torch.tanh(self.hidden(features))
        accel_jac = (self.output.weight * (1 - hidden.square()).unsqueeze(-2)) @ self.hidden.weight[:, :2]
        speed, yaw = state[..., 6], state[..., 7]
        jac = state.new_zeros(state.shape[:-1] + (9, 9))
        jac[..., 0, 6] = torch.cos(yaw)
        jac[..., 0, 7] = -speed * torch.sin(yaw)
        jac[..., 1, 6] = torch.sin(yaw)
        jac[..., 1, 7] = speed * torch.cos(yaw)
        jac[..., 7, 8] = 1
        jac[..., 6, 6], jac[..., 6, 8] = accel_jac[..., 0, 0], accel_jac[..., 0, 1]
        jac[..., 8, 6], jac[..., 8, 8] = accel_jac[..., 1, 0], accel_jac[..., 1, 1]
        return jac

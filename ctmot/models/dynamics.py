"""Shared trainable CTRV9 dynamics. Units: meters, seconds, radians.

Input state: [..., x,y,z,w,l,h,speed,yaw,yaw_rate].
MLP inputs: speed and yaw_rate; outputs: longitudinal/yaw acceleration.
The output layer starts at zero, reproducing CTRV before training. The
hidden layer uses normal PyTorch initialization to permit feature learning.
"""
import torch
from torch import nn


class NeuralCTRVDynamics(nn.Module):
    state_dim = 9

    def __init__(self, weights=None, hidden_dim=32):
        super().__init__()
        if weights is not None:
            if set(weights) != {'w1', 'b1', 'w2', 'b2'}:
                raise ValueError('weights must contain w1, b1, w2, b2')
            w1 = torch.as_tensor(weights['w1'])
            if w1.ndim != 2 or w1.shape[1] != 2:
                raise ValueError('w1 must have shape (hidden_dim, 2)')
            hidden_dim = w1.shape[0]
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError('hidden_dim must be a positive integer')
        self.hidden = nn.Linear(2, hidden_dim).double()
        self.output = nn.Linear(hidden_dim, 2).double()
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        if weights is not None:
            with torch.no_grad():
                for name, param in [('w1', self.hidden.weight), ('b1', self.hidden.bias),
                                    ('w2', self.output.weight), ('b2', self.output.bias)]:
                    value = torch.as_tensor(weights[name], dtype=param.dtype)
                    if value.shape != param.shape or not torch.isfinite(value).all():
                        raise ValueError('Invalid neural parameter: ' + name)
                    param.copy_(value)

    def forward(self, elapsed_s, state):
        if state.shape[-1] != self.state_dim:
            raise ValueError('Expected CTRV9 state in the last dimension')
        speed, yaw, yaw_rate = state[..., 6], state[..., 7], state[..., 8]
        features = torch.stack((speed, yaw_rate), dim=-1)
        acceleration = self.output(torch.tanh(self.hidden(features)))
        zero = torch.zeros_like(speed)
        return torch.stack((speed*torch.cos(yaw), speed*torch.sin(yaw),
                            zero, zero, zero, zero, acceleration[..., 0],
                            yaw_rate, acceleration[..., 1]), dim=-1)

    def rhs(self, elapsed_s, state):
        return self(elapsed_s, state)

    def state_jacobian(self, state):
        """Analytic df/dx for the existing MLP; no additional parameters.

        Used by inference-time variational integration. The formula supports
        leading batch dimensions and preserves the tensor's dtype/device.
        """
        if state.shape[-1] != self.state_dim:
            raise ValueError('Expected CTRV9 state in the last dimension')
        speed, yaw = state[..., 6], state[..., 7]
        hidden = torch.tanh(self.hidden(state[..., [6, 8]]))
        derivative = (self.output.weight * (1-hidden.square()).unsqueeze(-2)) @ self.hidden.weight
        jac = state.new_zeros(state.shape[:-1] + (9, 9))
        jac[..., 0, 6] = torch.cos(yaw)
        jac[..., 0, 7] = -speed * torch.sin(yaw)
        jac[..., 1, 6] = torch.sin(yaw)
        jac[..., 1, 7] = speed * torch.cos(yaw)
        jac[..., 7, 8] = 1
        jac[..., 6, 6] = derivative[..., 0, 0]
        jac[..., 6, 8] = derivative[..., 0, 1]
        jac[..., 8, 6] = derivative[..., 1, 0]
        jac[..., 8, 8] = derivative[..., 1, 1]
        return jac

import math
from numbers import Integral
import torch


class RKF45:
    """Differentiable Fehlberg 4(5), using the fifth-order solution.

    Accepted state operations retain autograd. Step acceptance and step sizes
    are detached control decisions; timestamps are not differentiable. Batched
    tensors share a step schedule controlled by the largest normalized error.
    """

    def __init__(self, rtol=1e-7, atol=1e-9, max_step_s=0.05, max_steps=10000):
        for name, value in [('rtol', rtol), ('atol', atol), ('max_step_s', max_step_s)]:
            if not math.isfinite(value) or value <= 0:
                raise ValueError(name + ' must be finite and positive')
        if isinstance(max_steps, bool) or not isinstance(max_steps, Integral) or max_steps < 1:
            raise ValueError('max_steps must be a positive integer')
        self.rtol, self.atol, self.max_step_s = rtol, atol, max_step_s
        self.max_steps = max_steps

    def integrate(self, rhs, initial_state, duration_s):
        if not isinstance(initial_state, torch.Tensor) or not initial_state.is_floating_point():
            raise TypeError('initial_state must be a floating-point Tensor')
        if initial_state.numel() == 0 or not torch.isfinite(initial_state).all():
            raise ValueError('initial_state must be nonempty and finite')
        if not math.isfinite(duration_s) or duration_s < 0:
            raise ValueError('duration_s must be finite and nonnegative')
        y = initial_state.clone()
        t, accepted, rejected, nfev = 0.0, 0, 0, 0
        h = min(self.max_step_s, duration_s)
        for _ in range(self.max_steps):
            if t >= duration_s:
                return y, dict(method='RKF45', accepted_steps=accepted,
                               rejected_steps=rejected, nfev=nfev)
            h = min(h, duration_s - t)
            if t + h == t or h <= 0:
                raise RuntimeError('RKF45 step size underflow')
            k1 = h * rhs(t, y)
            k2 = h * rhs(t+h/4, y+k1/4)
            k3 = h * rhs(t+3*h/8, y+3*k1/32+9*k2/32)
            k4 = h * rhs(t+12*h/13, y+1932*k1/2197-7200*k2/2197+7296*k3/2197)
            k5 = h * rhs(t+h, y+439*k1/216-8*k2+3680*k3/513-845*k4/4104)
            k6 = h * rhs(t+h/2, y-8*k1/27+2*k2-3544*k3/2565+1859*k4/4104-11*k5/40)
            nfev += 6
            y4 = y+25*k1/216+1408*k3/2565+2197*k4/4104-k5/5
            y5 = y+16*k1/135+6656*k3/12825+28561*k4/56430-9*k5/50+2*k6/55
            if not torch.isfinite(y4).all() or not torch.isfinite(y5).all():
                raise RuntimeError('Non-finite Neural ODE integration')
            scale = self.atol + self.rtol * torch.maximum(y.abs(), y5.abs())
            error = ((y5-y4).abs()/scale).max().detach().item()
            if error <= 1:
                y = y5
                t += h
                accepted += 1
            else:
                rejected += 1
            factor = 5.0 if error == 0 else min(5.0, max(0.1, 0.9*error**(-0.2)))
            h = min(self.max_step_s, h * factor)
        if t >= duration_s:
            return y, dict(method='RKF45', accepted_steps=accepted,
                           rejected_steps=rejected, nfev=nfev)
        raise RuntimeError('RKF45 exceeded max_steps')



"""Fusion-Poly inference adapter for the shared PyTorch Neural ODE.

For training, call dynamics + solver directly; predict() is inference-only.
Only CTRV9 is supported. Covariance and FrameObject updates belong to caller.
"""
from functools import partial

import numpy as np
import torch
from ctmot.models import NeuralCTRVDynamics
from ctmot.models.history_dynamics import HistoryConditionedCTRVDynamics
from ctmot.solvers import RKF45


class CTMotionPrediction:
    def __init__(self, dynamics=None, solver=None, jacobian_method='autograd'):
        self.dynamics = dynamics if dynamics is not None else NeuralCTRVDynamics()
        self.solver = solver if solver is not None else RKF45()
        if jacobian_method not in ('autograd', 'variational'):
            raise ValueError('Unknown flow Jacobian method: ' + str(jacobian_method))
        if jacobian_method == 'variational' and not callable(getattr(self.dynamics, 'state_jacobian', None)):
            raise TypeError('Variational integration requires dynamics.state_jacobian')
        self.jacobian_method = jacobian_method

    def predict(self, state, state_timestamp_us: int, query_timestamp_us: int,
                with_jacobian=False, *, history_context=None) -> dict:
        for value in (state_timestamp_us, query_timestamp_us):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError('Timestamp must be integer microseconds')
        t0_us, tq_us = int(state_timestamp_us), int(query_timestamp_us)
        if tq_us < t0_us:
            raise ValueError('Query timestamp precedes state timestamp')
        initial = np.array(state, dtype=np.float64, copy=True)
        if initial.shape != (9, 1) or not np.isfinite(initial).all():
            raise ValueError('Expected finite CTRV9 state (9, 1): x y z w l h speed yaw yaw_rate')
        if np.any(initial[3:6] <= 0):
            raise ValueError('Box dimensions must be positive')
        dt = (tq_us - t0_us) * 1e-6
        param = next(self.dynamics.parameters())
        rhs = self.dynamics
        state_jacobian = getattr(self.dynamics, 'state_jacobian', None)
        if isinstance(self.dynamics, HistoryConditionedCTRVDynamics):
            context = torch.as_tensor(history_context, dtype=param.dtype, device=param.device) if history_context is not None else None
            if (context is None or context.shape != (3,) or not torch.isfinite(context).all()
                    or context[0] < 0 or context[2] <= 0):
                raise ValueError('V2 requires finite history_context (speed, yaw_rate, positive dt)')
            context = context.detach().clone()
            rhs = partial(rhs, history_context=context)
            state_jacobian = partial(state_jacobian, history_context=context)
        elif history_context is not None:
            raise ValueError('history_context is only supported by V2 dynamics')
        with torch.no_grad():
            x = torch.as_tensor(initial[:, 0].copy(), dtype=param.dtype, device=param.device)
            origin = x[:3].clone()
            local = torch.cat((torch.zeros_like(origin), x[3:]))
            variational = with_jacobian and self.jacobian_method == 'variational'
            if variational:
                # dF/dt = (df/dx) F, F(0)=I. Include every F component in the
                # SAME RKF45 error controller as the state. This avoids accepting
                # inaccurate sensitivities near a dynamics equilibrium.
                augmented_initial = torch.cat((local, torch.eye(9, dtype=x.dtype, device=x.device).flatten()))
                def augmented_rhs(t, value):
                    state_value, transition = value[:9], value[9:].reshape(9, 9)
                    return torch.cat((rhs(t, state_value), (state_jacobian(state_value) @ transition).flatten()))
                augmented, stats = self.solver.integrate(augmented_rhs, augmented_initial, dt)
                predicted = augmented[:9]
                jacobian = augmented[9:].reshape(9, 9)
            else:
                predicted, stats = self.solver.integrate(rhs, local, dt)
            predicted = predicted.clone()
            predicted[:3] += origin
            if dt > 0:
                predicted[7] = torch.remainder(predicted[7]+np.pi, 2*np.pi)-np.pi
            if not torch.isfinite(predicted).all():
                raise RuntimeError('Prediction is non-finite')
            zero_residual = (torch.count_nonzero(self.dynamics.output.weight).item() == 0
                             and torch.count_nonzero(self.dynamics.output.bias).item() == 0)
            result = predicted.cpu().numpy().copy()
        result_info = {
            'state': np.matrix(result.reshape(9, 1), copy=True),
            'state_layout': 'CTRV9', 'source_timestamp_us': t0_us,
            'state_timestamp_us': tq_us, 'query_timestamp_us': tq_us,
            'delta_t_s': dt,
            'dynamics_mode': 'zero_residual' if zero_residual else 'neural_residual',
            'solver': stats,
        }
        if with_jacobian:
            # EKF covariance must follow the same flow as the state mean.
            # Keep the local origin differentiable; translations have identity
            # derivatives. Yaw wrapping is a representation change only.
            if not variational:
                with torch.enable_grad():
                    initial_tensor = torch.as_tensor(initial[:, 0].copy(), dtype=param.dtype,
                                                     device=param.device)
                    def flow(value):
                        local = torch.cat((torch.zeros_like(value[:3]), value[3:]))
                        integrated, _ = self.solver.integrate(rhs, local, dt)
                        return torch.cat((integrated[:3]+value[:3], integrated[3:]))
                    jacobian = torch.autograd.functional.jacobian(flow, initial_tensor,
                                                                  vectorize=True)
            if not torch.isfinite(jacobian).all():
                raise RuntimeError('Prediction Jacobian is non-finite')
            result_info['transition_jacobian'] = np.matrix(jacobian.detach().cpu().numpy(), copy=True)
            result_info['jacobian_method'] = self.jacobian_method
            result_info['rhs_evaluations_total'] = stats['nfev'] * (1 if variational else 2)
        return result_info

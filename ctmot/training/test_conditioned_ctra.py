import math
import unittest

import torch
from scipy.integrate import quad

from ctmot.models.conditioned_ctra import HistoryConditionedCTRA, analytic_ctra_transition
from ctmot.training.train import predict_batch, residual, transform_ctrv9


class ConditionedCTRATests(unittest.TestCase):
    def setUp(self):
        self.state = torch.tensor([730., 1410., 1., 2., 4., 1.5, 10., .71, 0.],
                                  dtype=torch.float64)

    def test_transition_matches_independent_quadrature(self):
        reference = []
        rates = self.state.new_tensor([0., -1e-10, 1e-10, .1999, -.2001, -.7, .8, 1.2])
        duration = self.state.new_tensor([.5, .37, .51, .5, .5, .249, .64, 0.])
        accelerations = self.state.new_tensor([2., -1.5, 4., 3., -2., 0., -.1, 5.])
        initial = self.state.repeat(len(rates), 1)
        initial[:, 8] = rates
        for row, t, a in zip(initial.tolist(), duration.tolist(), accelerations.tolist()):
            x, y, z, w, l, h, v, yaw, omega = row
            dx = quad(lambda s: (v + a*s) * math.cos(yaw + omega*s), 0, t)[0]
            dy = quad(lambda s: (v + a*s) * math.sin(yaw + omega*s), 0, t)[0]
            reference.append([x+dx, y+dy, z, w, l, h, v+a*t, yaw+omega*t, omega])
        result = analytic_ctra_transition(initial, duration, accelerations)
        torch.testing.assert_close(result, initial.new_tensor(reference), rtol=0., atol=3e-12)

    def test_zero_turn_jacobian_agrees_with_continuous_limit(self):
        source = self.state.clone()
        source[:2] = 0.
        source[7] = 0.
        source.requires_grad_()
        dt, a = source.new_tensor(.5), source.new_tensor(2.)
        transition = torch.autograd.functional.jacobian(
            lambda state: analytic_ctra_transition(state, dt, a), source,
        )
        expected = source[6] * dt.square() / 2 + a * dt.pow(3) / 3
        torch.testing.assert_close(transition[1, 8], expected)
        self.assertTrue(torch.isfinite(transition).all())

    def test_first_heading_transform_and_chain_rule(self):
        source = self.state.repeat(2, 1)
        source[:, 7] = source.new_tensor([3.12, -3.111])
        source[:, 8] = source.new_tensor([.5, -.4])
        dt = source.new_tensor([.497, .265])
        context = source.new_tensor([[8., -.15, .48], [12., .6, .53]])
        first_pose = source.new_tensor([[728., 1415., 1., -2.9], [726., 1407., 2., 2.8]])
        model = HistoryConditionedCTRA()
        with torch.no_grad():
            model.output.weight.fill_(0.07)
        local = transform_ctrv9(source, first_pose)
        global_prediction = model(source, dt, context)
        local_prediction = model(local, dt, context)
        recovered = transform_ctrv9(local_prediction, first_pose, to_global=True)
        torch.testing.assert_close(residual(recovered, global_prediction),
                                   source.new_zeros((2, 5)), rtol=0., atol=1e-12)
        # Differentiate the complete learned transition, including the dependence of a on x0.
        local = local.detach().requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda state: model(state, dt, context), (local,)))

    def test_batch_backpropagates_only_through_xy_and_speed(self):
        model = HistoryConditionedCTRA()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 225)
        source = self.state.repeat(2, 1)
        dt = source.new_tensor([.49, .27])
        context = source.new_tensor([[8., 0., .48], [12., 0., .53]])
        accelerations = []
        hook = model.output.register_forward_hook(
            lambda module, args, output: accelerations.append(output.detach().clone())
        )
        prediction, stats = predict_batch(model, None, source, dt, True, context)
        hook.remove()
        self.assertEqual(len(accelerations), 1)
        self.assertEqual(stats, dict(nfev=0, accepted_steps=0, rejected_steps=0))
        torch.testing.assert_close(accelerations[0], source.new_zeros((2, 1)))
        torch.testing.assert_close(prediction[:, 6:], source[:, 6:])

        target = analytic_ctra_transition(source, dt, source.new_full((2,), 1.5))
        target[:, 7:] += .1  # Nonzero yaw errors with zero effect on learned acceleration.
        errors = residual(prediction, target)
        angular_gradient, = torch.autograd.grad(errors[:, 3:].square().sum(),
                                                model.output.bias, retain_graph=True)
        torch.testing.assert_close(angular_gradient, source.new_zeros(1))
        optimizer = torch.optim.Adam(model.parameters(), lr=.003)
        scales = source.new_tensor([1., 1., 1., .1, .1])
        loss = (errors / scales).square().mean()
        loss.backward()
        self.assertGreater(float(model.output.bias.grad.abs()), 0.)
        optimizer.step()
        updated_loss = (residual(model(source, dt, context), target) / scales).square().mean()
        self.assertLess(updated_loss.item(), loss.item())


if __name__ == '__main__':
    unittest.main()

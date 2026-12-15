"""Small independent checks for tolerance diagnostics and the existing flow adapter."""
import unittest
import numpy as np
import torch
from ctmot.models import NeuralCTRVDynamics
from ctmot.solvers import RKF45
from ctmot.main.ct_motion import CTMotionPrediction
from ctmot.training.evaluate_tolerance import accuracy, numerical, evaluate, stratified_indices


class ToleranceTests(unittest.TestCase):
    def test_errors_and_angle_wrap(self):
        target=np.zeros((2,9));prediction=target.copy()
        prediction[0,:2]=[3,4];prediction[1,7]=2*np.pi-.01
        a=accuracy(prediction,target,np.array([0.,1.]),np.array([1,1,1,.1,.1]))
        self.assertAlmostEqual(a['xy_rmse_m'],np.sqrt(12.5))
        self.assertAlmostEqual(a['stationary_car_xy_rmse_m'],5.)
        self.assertAlmostEqual(a['moving_car_xy_rmse_m'],0.)
        self.assertAlmostEqual(a['loss'],(25+.01)/10)
        n=numerical(prediction,target)
        self.assertAlmostEqual(n['yaw_rad']['max'],.01)
        self.assertAlmostEqual(n['xy_m']['p95'],4.75)

    def test_coverage_and_independent_ctrv(self):
        model=NeuralCTRVDynamics().eval().requires_grad_(False)
        x=torch.tensor([[0,0,0,2,4,1.5,3,.2,.3]]*5,dtype=torch.float64)
        dt=torch.tensor([.2,.4,.5,.6,.7],dtype=torch.float64)
        batches=[np.array([0,1,2]),np.array([3,4])]
        y,rows=evaluate(model,RKF45(),x,dt,batches,'test')
        expected_x=3/.3*(np.sin(.2+.3*dt.numpy())-np.sin(.2))
        expected_y=3/.3*(np.cos(.2)-np.cos(.2+.3*dt.numpy()))
        np.testing.assert_allclose(y[:,:2],np.stack([expected_x,expected_y],axis=1),atol=1e-9)
        self.assertEqual(sum(r['count'] for r in rows),5)
        self.assertTrue(all(r['nfev']==6*(r['accepted_steps']+r['rejected_steps']) for r in rows))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_flow_jacobian_independent_straight_cv(self):
        model=NeuralCTRVDynamics().eval().requires_grad_(False)
        x=np.array([100.,200.,2.,2.,4.,1.5,3.,0.,0.])
        r=CTMotionPrediction(model).predict(x[:,None],1000000,1500000,with_jacobian=True)
        expected=np.eye(9);expected[0,6]=.5;expected[1,7]=1.5
        expected[1,8]=.375;expected[7,8]=.5
        np.testing.assert_allclose(r['transition_jacobian'],expected,atol=1e-10)
        np.testing.assert_allclose(r['state'][:3,0].A1,[101.5,200.,2.],atol=1e-10)

    def test_stratified_boundaries(self):
        speeds=np.array([0,.49,.5,1.99,2,4.99,5,14.99,15,30])
        idx=stratified_indices(speeds,2)
        self.assertEqual(sorted(idx.tolist()),list(range(10)))
        np.testing.assert_array_equal(idx,stratified_indices(speeds,2))

if __name__=='__main__':unittest.main()

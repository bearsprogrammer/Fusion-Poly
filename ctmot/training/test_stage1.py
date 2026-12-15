"""Independent derivative and scoped tracker adapter contracts."""
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
import yaml
from ctmot.training.validate_stage1 import gradient_once, gradient_comparison
from ctmot.training.stage1_tracking import LearnedTracker, timing_path
from ctmot.stage4.common import load_pickle, sorted_output, compare_outputs
from ctmot.models import NeuralCTRVDynamics
from ctmot.solvers import RKF45
from ctmot.main.ct_motion import CTMotionPrediction
from ctmot.training.train import toy_pairs


class Stage1Tests(unittest.TestCase):
    def test_variational_rhs_jacobian_matches_autograd(self):
        torch.manual_seed(7)
        model=NeuralCTRVDynamics()
        with torch.no_grad():model.output.weight.normal_();model.output.bias.normal_()
        states=torch.randn(4,9,dtype=torch.float64)
        actual=model.state_jacobian(states)
        for i,state in enumerate(states):
            expected=torch.autograd.functional.jacobian(lambda x:model(0.,x),state)
            torch.testing.assert_close(actual[i],expected,rtol=1e-13,atol=1e-13)

    def test_variational_flow_controls_equilibrium_sensitivity(self):
        # An exactly stationary mean must not hide a fast decaying sensitivity.
        class LinearDecay(NeuralCTRVDynamics):
            def forward(self,t,x):
                zero=torch.zeros_like(x[6])
                return torch.stack((x[6],zero,zero,zero,zero,zero,-100*x[6],zero,zero))
            def state_jacobian(self,x):
                J=x.new_zeros((9,9));J[0,6]=1;J[6,6]=-100
                return J
        model=LinearDecay().eval().requires_grad_(False)
        x=np.array([100.,200.,2.,2.,4.,1.5,0.,0.,0.])[:,None]
        for rtol,atol in [(1e-7,1e-9),(1e-5,1e-7),(1e-4,1e-6)]:
            info=CTMotionPrediction(model,RKF45(rtol,atol),jacobian_method='variational').predict(x,0,250000,True)
            expected=np.eye(9);expected[6,6]=np.exp(-25);expected[0,6]=(1-np.exp(-25))/100
            np.testing.assert_allclose(info['transition_jacobian'],expected,atol=atol,rtol=rtol)
            np.testing.assert_array_equal(info['state'],x)
            self.assertEqual(info['rhs_evaluations_total'],info['solver']['nfev'])
            self.assertGreater(info['solver']['nfev'],30)

    def test_variational_ctrv_and_local_origin(self):
        model=NeuralCTRVDynamics().eval().requires_grad_(False)
        x=np.array([1000.,-400.,2.,2.,4.,1.5,3.,0.,0.])[:,None]
        adapter=CTMotionPrediction(model,jacobian_method='variational')
        info=adapter.predict(x,1000000,1500000,True)
        expected=np.eye(9);expected[0,6]=.5;expected[1,7]=1.5;expected[1,8]=.375;expected[7,8]=.5
        np.testing.assert_allclose(info['transition_jacobian'],expected,atol=1e-11)
        np.testing.assert_allclose(np.asarray(info['state'])[:3,0],[1001.5,-400.,2.],atol=1e-11)
        same=adapter.predict(x,1000000,1000000,True)
        np.testing.assert_array_equal(same['state'],x)
        np.testing.assert_array_equal(same['transition_jacobian'],np.eye(9))
        self.assertEqual(same['solver']['nfev'],0)

    def test_evaluation_wait_stops_on_failed_rollout(self):
        import json
        from unittest.mock import patch
        from ctmot.training.stage1_evaluation import wait_for_rollout
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'rollout_status.json').write_text(json.dumps(dict(status='failed')))
            with patch('ctmot.training.stage1_evaluation.time.sleep',side_effect=AssertionError('Must not wait')):
                with self.assertRaisesRegex(RuntimeError,'No incomplete official evaluation'):
                    wait_for_rollout(root,'T2',['scene-0930'])
                # A complete variant remains usable even if another variant failed.
                (root/'scenes'/'T0').mkdir(parents=True)
                (root/'scenes'/'T0'/'scene-0930.json').write_text('{}')
                wait_for_rollout(root,'T0',['scene-0930'])

    def test_gradient_matches_finite_difference(self):
        torch.manual_seed(42);m=NeuralCTRVDynamics();pairs=toy_pairs(4,42,'train')
        x=torch.from_numpy(pairs.initial);y=torch.from_numpy(pairs.target)
        dt=torch.from_numpy((pairs.query_timestamps_us-pairs.timestamps_us)*1e-6)
        scales=torch.tensor([1,1,1,.1,.1],dtype=torch.float64)
        r=gradient_once(m,x,y,dt,scales,RKF45());r2=gradient_once(m,x,y,dt,scales,RKF45(1e-5,1e-7))
        self.assertLess(gradient_comparison(r,r2)['relative_l2'],1e-5)
        # Bias in acceleration has exact CV derivative; central finite difference loss.
        bias=m.output.bias;old=float(bias[0]);eps=1e-5;losses=[]
        for sign in [1,-1]:
            with torch.no_grad():bias[0]=old+sign*eps
            losses.append(gradient_once(m,x,y,dt,scales,RKF45())['loss'])
        with torch.no_grad():bias[0]=old
        analytic=r['gradient'][-2]
        self.assertAlmostEqual(analytic,(losses[0]-losses[1])/(2*eps),places=6)

    def test_tracker_adapter_and_original_noncar(self):
        cache=Path('ctmot/proto/outputs/stage4/inputs/scene-1072.pkl')
        if not cache.exists():self.skipTest('Local cached input not present')
        values=load_pickle(cache)['steps'];cfg=yaml.safe_load(Path('Fusion_Poly_EXP/eval_results/nusc_config_high/config.yaml').read_text())
        m=NeuralCTRVDynamics().eval().requires_grad_(False);adapter=CTMotionPrediction(m)
        with tempfile.TemporaryDirectory() as tmp:
            timing_path(tmp,'test');tracker=LearnedTracker(cfg,adapter)
            tracker.advance(copy.deepcopy(values[0]['data']),values[0]['timestamp_us'])
            previous={tid:(np.asarray(t.motion_management.state).copy(),np.asarray(t.motion_management.P).copy()) for tid,t in tracker.valid_tras.items() if t.class_label==2}
            target=values[1];expected={tid:adapter.predict(s,values[0]['timestamp_us'],target['timestamp_us'],True) for tid,(s,p) in previous.items()}
            tracker.advance(copy.deepcopy(target['data']),target['timestamp_us'])
            for tid,pred in expected.items():
                motion=(tracker.valid_tras|tracker.dead_tras)[tid].motion_management
                np.testing.assert_allclose(motion[target['data']['frame_id']].predict_state,pred['state'],rtol=0,atol=0)
                self.assertNotIn('predict',motion.__dict__)
                if not target['data']['is_key_frame']:
                    np.testing.assert_allclose(motion.P,previous[tid][1],atol=0,rtol=0)
            self.assertGreater(len(expected),0)

    def test_noncar_reuse_rejects_identity_and_geometry_changes(self):
        from ctmot.training.stage1_evaluation import verify_noncar
        def row(identity, x=1.):
            return dict(tracking_id=identity,tracking_name='pedestrian',translation=[x,0,0],
                        size=[1,1,2],rotation=[1,0,0,0],velocity=[0,0],tracking_score=.8)
        base={'a':[row('1')],'b':[row('1')]}
        samples=[dict(token=t,scene='s') for t in ['a','b']]
        okay={'a':[row('9')],'b':[row('9')]}
        self.assertTrue(verify_noncar(base,okay,samples)['passed'])
        for bad in [{'a':[row('9')],'b':[row('10')]},{'a':[row('9')],'b':[row('9',1.01)]}]:
            with self.assertRaises(ValueError):verify_noncar(base,bad,samples)

    def test_B0_original_scene_reproduced(self):
        scene='scene-1072';cache=Path('ctmot/proto/outputs/stage4/inputs')/(scene+'.pkl')
        if not cache.exists():self.skipTest('Local cached input not present')
        import json
        refs=json.loads((Path('ctmot/proto/outputs/stage4/tracking/B0')/(scene+'.json')).read_text())['results']
        cfg=yaml.safe_load(Path('Fusion_Poly_EXP/eval_results/nusc_config_high/config.yaml').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            timing_path(tmp,'b0');tracker=LearnedTracker(cfg,None,original=True)
            for step in load_pickle(cache)['steps']:
                data=copy.deepcopy(step['data']);tracker.advance(data,step['timestamp_us'])
                if data['is_key_frame']:compare_outputs(refs[data['sample_token']],sorted_output(data))

if __name__=='__main__':unittest.main()

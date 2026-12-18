"""Official nuScenes metrics with resumable class cache and proven unchanged-class reuse."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import nuscenes.eval.tracking.evaluate as official
from nuscenes.eval.tracking.algo import TrackingEvaluation
from nuscenes.eval.tracking.data_classes import TrackingMetricData
from nuscenes.eval.common.config import config_factory
from ctmot.training.evaluate_tolerance import digest
from ctmot.training.reporting import write_json


def verify_noncar(baseline, candidate, samples):
    """Require identical geometry/score and an injective persistent ID relabeling per scene/class."""
    counts={};mapping={};reverse={};max_error=0.
    for sample in samples:
        token,scene=sample['token'],sample['scene']
        def noncar(rows):
            return sorted([r for r in rows if r['tracking_name']!='car'],
                          key=lambda r:(r['tracking_name'],*r['translation'],*r['size'],r['tracking_score']))
        a,b=noncar(baseline[token]),noncar(candidate[token])
        if len(a)!=len(b):raise ValueError('Noncar count changed: '+token)
        for x,y in zip(a,b):
            cls=x['tracking_name']
            if cls!=y['tracking_name']:raise ValueError('Noncar class changed')
            for key in ['translation','size','rotation','velocity','tracking_score']:
                tolerance=0 if key in ['size','tracking_score'] else 1e-7
                max_error=max(max_error,float(np.max(np.abs(np.asarray(x[key])-np.asarray(y[key])))))
                if not np.allclose(x[key],y[key],rtol=0,atol=tolerance):raise ValueError('Noncar '+key+' changed')
            old,new=(scene,cls,x['tracking_id']),(scene,cls,y['tracking_id'])
            if old in mapping and mapping[old]!=new:raise ValueError('Noncar ID continuity changed')
            if new in reverse and reverse[new]!=old:raise ValueError('Noncar ID collision')
            mapping[old]=new;reverse[new]=old;counts[cls]=counts.get(cls,0)+1
    return dict(passed=True,row_counts=counts,id_bijection_count=len(mapping),numeric_tolerance=1e-7,max_numeric_error=max_error,
                note='Score/size exact, geometry <=1e-7, persistent per-scene class ID bijection. Cached class metrics valid under ID relabeling.')


class ReusingEvaluator(official.TrackingEval):
    def evaluate(self):
        original_data=(json.loads((self.reference_eval/'metrics_details.json').read_text())
                       if self.reuse_verified else {})
        data={};class_files=[]
        for name in self.cfg.class_names:
            destination=Path(self.output_dir)/('class_'+name+'.json')
            if destination.exists():
                data[name]=TrackingMetricData.deserialize(json.loads(destination.read_text()));continue
            if name!='car' and self.reuse_verified:
                md=TrackingMetricData.deserialize(original_data[name])
            else:
                worker=TrackingEvaluation(self.tracks_gt,self.tracks_pred,name,self.cfg.dist_fcn_callable,
                    self.cfg.dist_th_tp,self.cfg.min_recall,TrackingMetricData.nelem,self.cfg.metric_worst,
                    verbose=True,output_dir=self.output_dir,render_classes=[])
                md=worker.accumulate()
            # Official serialized data contain NaNs by design. Preserve devkit format.
            temporary=destination.with_suffix('.tmp')
            temporary.write_text(json.dumps(md.serialize(),indent=2)+'\n')
            temporary.replace(destination);data[name]=md
            print('OFFICIAL CLASS SAVED',name,flush=True)
        def cached(*args,**kwargs):
            name=args[2] if len(args)>2 else kwargs['class_name']
            return SimpleNamespace(accumulate=lambda:data[name])
        with patch.object(official,'TrackingEvaluation',cached):
            return super().evaluate()


def run(result,output,baseline_results,baseline_eval,cache,dataroot):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);sourcehash=digest(result)
    manifest=output/'input.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['result_sha256']!=sourcehash:raise ValueError('Stale eval results')
        if (output/'provenance.json').exists():
            print('REUSE COMPLETE EVALUATION',output,flush=True);return
    else:write_json(manifest,dict(result_sha256=sourcehash,result=str(result),runner_sha256=digest(__file__)))
    original=json.loads(Path(baseline_results).read_text())['results'];candidate=json.loads(Path(result).read_text())['results']
    from ctmot.stage4.common import load_pickle
    samples=[]
    for p in sorted(Path(cache).glob('scene-*.pkl')):
        scene=load_pickle(p)
        samples.extend(dict(token=s['token'],scene=scene['scene']) for s in scene['samples'])
    if len(samples)!=6019 or set(candidate)!=set(original):raise ValueError('Must cover same 6019 val samples')
    verified=verify_noncar(original,candidate,samples)
    write_json(output/'noncar_equivalence.json',verified);del original,candidate
    started=time.perf_counter()
    e=ReusingEvaluator(config=config_factory('tracking_nips_2019'),result_path=str(result),eval_set='val',
        output_dir=str(output),nusc_version='v1.0-trainval',nusc_dataroot=str(dataroot),verbose=False,render_classes=[])
    e.reference_eval=Path(baseline_eval);e.reuse_verified=True
    if len(e.tracks_gt)!=150 or len(e.sample_tokens)!=6019:raise ValueError('Wrong official split')
    e.main(render_curves=False)
    summary=json.loads((output/'metrics_summary.json').read_text());base=json.loads((Path(baseline_eval)/'metrics_summary.json').read_text())
    for key,values in summary['label_metrics'].items():
        for name,value in values.items():
            if name!='car':np.testing.assert_allclose(value,base['label_metrics'][key][name],rtol=0,atol=1e-10)
    write_json(output/'provenance.json',dict(result_sha256=sourcehash,official_samples=6019,official_scenes=150,
        noncar_reused=True,noncar_equivalence_verified=True,car_official_accumulate=True,
        devkit_sha256=digest(official.__file__),seconds=time.perf_counter()-started,runner_sha256=digest(__file__)))
    print('OFFICIAL COMPLETE',output,'AMOTA',summary['amota'],'IDS',summary['ids'],flush=True)


def wait_for_rollout(root,method,scenes):
    """Do not wait indefinitely for scenes from a rollout that already failed."""
    root=Path(root);announced=False
    while True:
        missing=[scene for scene in scenes if not (root/'scenes'/method/(scene+'.json')).exists()]
        if not missing:return
        status_path=root/'rollout_status.json'
        if status_path.exists():
            status=json.loads(status_path.read_text())
            if status.get('status') in ['failed','complete']:
                raise RuntimeError('Rollout {}: {} missing scenes for {}. See {}. No incomplete official evaluation was started.'.format(
                    status['status'],len(missing),method,status_path))
        if not announced:print('Waiting for {} completed scenes:'.format(len(scenes)),method,flush=True);announced=True
        time.sleep(30)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--baseline-results',type=Path,default=Path('ctmot/proto/outputs/stage4/runs/full/B0/results.json'))
    p.add_argument('--baseline-eval',type=Path,default=Path('ctmot/proto/outputs/stage4/evaluation/B0'))
    p.add_argument('--cache-dir',type=Path,default=Path('ctmot/proto/outputs/stage4/inputs'))
    p.add_argument('--dataroot',type=Path,default=Path('/home/allen-5070ti/dataset/nuScenes/full_trainval'))
    p.add_argument('--wait-rollout-root',type=Path)
    p.add_argument('--method',choices=['T0','T2','T3'])
    a=p.parse_args()
    if a.wait_rollout_root is not None:
        if a.method is None:p.error('--method required with --wait-rollout-root')
        from nuscenes.utils.splits import create_splits_scenes
        from ctmot.training.stage1_tracking import aggregate
        scenes=sorted(create_splits_scenes()['val'])
        wait_for_rollout(a.wait_rollout_root,a.method,scenes)
        aggregate(a.wait_rollout_root,scenes,[a.method])
    run(a.result,a.output_dir,a.baseline_results,a.baseline_eval,a.cache_dir,a.dataroot)

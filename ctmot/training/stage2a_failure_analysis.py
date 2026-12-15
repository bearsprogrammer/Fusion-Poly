"""Stage 2-A: fixed-threshold saved-output comparison and selected-scene trace only.

No training, full tracking, threshold sweep, or changes to prediction/association.
GT is loaded only by compare(), never by collect().
"""
import argparse
import copy
import gzip
import json
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from ctmot.proto.association_replay import ReplayTracker, clean
from ctmot.stage4.common import load_pickle, save_pickle, sorted_output, compare_outputs
from ctmot.training.evaluate_tolerance import digest
from ctmot.training.reporting import write_json, write_csv
from ctmot.training.stage1_tracking import LearnedTracker, predictor, timing_path

STAGE4 = Path('ctmot/proto/outputs/stage4')
V1 = Path('Fusion_Poly_EXP/training/stage1_variational_20261212/full')
DEFAULT_OUT = Path('Fusion_Poly_EXP/training/stage2a_failure_analysis')
CHECKPOINT = Path('Fusion_Poly_EXP/training/stage1_t2_20261211/full/checkpoint_snapshot.pt')
CONFIG = Path('Fusion_Poly_EXP/eval_results/nusc_config_high/config.yaml')
SOURCES = {'B0': STAGE4/'runs/full/B0/results.json', 'V1': V1/'runs/full/T3/results.json'}
METRICS = {'ids': 'num_switches', 'fp': 'num_false_positives',
           'fn': 'num_misses', 'frag': 'num_fragmentations_custom'}


def read(path):
    return json.loads(Path(path).read_text())


def threshold_events(gt, pred, threshold, cfg):
    """Unchanged official matcher/metrics; one scene, preserve original GT IDs."""
    from nuscenes.eval.tracking.algo import TrackingEvaluation
    from nuscenes.eval.tracking.data_classes import TrackingMetricData
    from nuscenes.eval.tracking.mot import MOTAccumulatorCustom
    from nuscenes.eval.tracking.utils import create_motmetrics
    worker = TrackingEvaluation(gt, pred, 'car', cfg.dist_fcn_callable, cfg.dist_th_tp,
        cfg.min_recall, TrackingMetricData.nelem, cfg.metric_worst, verbose=False, render_classes=[])
    with patch.object(MOTAccumulatorCustom, 'merge_event_dataframes', staticmethod(lambda xs: xs[0].events)):
        accumulated, _ = worker.accumulate_threshold(threshold)
    counts = create_motmetrics().compute(accumulated, metrics=list(METRICS.values()), name='scene').loc['scene']
    scene = next(iter(gt))
    times = [t for t, boxes in gt[scene].items() if any(b.tracking_name == 'car' for b in boxes)
             or any(b.tracking_name == 'car' and b.tracking_score >= threshold for b in pred[scene][t])]
    events = []
    for (frame, _), row in accumulated.iterrows():
        if row['Type'] not in ('MATCH', 'SWITCH', 'MISS', 'FP'):
            continue
        events.append(dict(timestamp_us=int(times[int(frame)]), event=str(row['Type']),
            gt_id=None if row['Type'] == 'FP' else str(row['OId']),
            track_id=None if row['Type'] == 'MISS' else str(row['HId']),
            distance_m=None if not np.isfinite(row['D']) else float(row['D'])))
    return {k: int(counts[v]) for k, v in METRICS.items()}, events


def select_scenes(rows):
    """IDS-first ranking; FN then FP tie-break, plus FP/Frag diagnostic extremes."""
    improve = sorted([r for r in rows if r['delta_ids'] < 0],
                     key=lambda r: (r['delta_ids'], r['delta_fn'], r['delta_fp'], r['scene']))[:2]
    worsen = sorted([r for r in rows if r['delta_ids'] > 0],
                    key=lambda r: (-r['delta_ids'], -r['delta_fn'], -r['delta_fp'], r['scene']))[:2]
    if len(improve) != 2 or len(worsen) != 2:
        raise ValueError('Fewer than two IDS-improved/worsened scenes; review selection explicitly')
    selected = [dict(r, reason='IDS improvement') for r in improve] + [dict(r, reason='IDS deterioration') for r in worsen]
    for metric in ('fp', 'frag'):
        remaining = [r for r in rows if r['scene'] not in {x['scene'] for x in selected} and r['delta_'+metric] > 0]
        if remaining:
            row = sorted(remaining, key=lambda r: (-r['delta_'+metric], r['scene']))[0]
            selected.append(dict(row, reason=metric.upper()+' increase'))
    return selected


def candidate_events(case, events, frames):
    """Match across methods by (GT instance, timestamp), never by track ID."""
    maps = {m: {(r['gt_id'], r['timestamp_us']): r for r in events[m] if r['gt_id']} for m in events}
    groups = defaultdict(list)
    for key in sorted(set(maps['B0']) | set(maps['V1'])):
        b, v = maps['B0'].get(key), maps['V1'].get(key)
        if b is None or v is None:
            raise AssertionError('Same GT must have a matching/miss event in both methods')
        if b['event'] == v['event']:
            continue
        groups[key[0]].append(dict(gt_instance=key[0], frame_idx=frames[key[1]], timestamp_us=key[1],
            B0_event=b['event'], V1_event=v['event'], B0_track_id=b['track_id'], V1_track_id=v['track_id']))
    wanted = 'B0_event' if case['reason']=='IDS improvement' else 'V1_event'
    scored = []
    for identity, values in groups.items():
        switches = sum(x[wanted] == 'SWITCH' for x in values)
        misses = sum(x['V1_event'] == 'MISS' for x in values) - sum(x['B0_event'] == 'MISS' for x in values)
        scored.append((switches, abs(misses), len(values), identity, values))
    best = sorted(scored, key=lambda x: (-x[0], -x[1], -x[2], x[3]))[:3]
    return [dict(gt_instance=x[3], differing_events=x[4]) for x in best]


def compare(out, dataroot):
    """Only saved tracking outputs are evaluated, once at the common threshold."""
    from nuscenes import NuScenes
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.common.loaders import load_prediction, load_gt, add_center_dist, filter_eval_boxes
    from nuscenes.eval.tracking.data_classes import TrackingBox
    from nuscenes.eval.tracking.loaders import create_tracks
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(source_sha256={m:digest(p) for m,p in SOURCES.items()},
                    baseline_details_sha256=digest(STAGE4/'evaluation/B0/metrics_details.json'))
    for method, directory in [('B0', STAGE4/'evaluation/B0'), ('V1', V1/'evaluation/T3')]:
        if manifest['source_sha256'][method] != read(directory/'provenance.json')['result_sha256']:
            raise ValueError('Results differ from completed official evaluation: '+method)
    if (out/'comparison_complete.json').exists():
        if read(out/'comparison_complete.json')['inputs'] != manifest:
            raise ValueError('Saved analysis inputs changed; use a new directory')
        print('REUSE COMPLETE COMPARISON', out); return
    details = read(STAGE4/'evaluation/B0/metrics_details.json')['car']
    threshold = float(details['confidence'][int(np.nanargmax(details['mota']))])
    cfg = config_factory('tracking_nips_2019')
    nusc = NuScenes(version='v1.0-trainval', dataroot=str(dataroot), verbose=False)
    meta = {s['token']: s for s in nusc.scene}
    gt = load_gt(nusc, 'val', TrackingBox, verbose=False)
    gt = filter_eval_boxes(nusc, add_center_dist(nusc, gt), cfg.class_range, verbose=False)
    samples = set(gt.sample_tokens)
    gt_tracks = create_tracks(gt, nusc, 'val', gt=True)
    frames = {}
    for scene, times in gt_tracks.items():
        frames[scene] = {int(t): i for i,t in enumerate(sorted(times))}
    counts = {}; events = {}; predictions = {}
    for method, source in SOURCES.items():
        boxes, _ = load_prediction(str(source), cfg.max_boxes_per_sample, TrackingBox, verbose=False)
        assert set(boxes.sample_tokens) == samples and len(samples) == 6019
        boxes = filter_eval_boxes(nusc, add_center_dist(nusc, boxes), cfg.class_range, verbose=False)
        tracks = create_tracks(boxes, nusc, 'val', gt=False)
        predictions[method] = tracks; counts[method] = {}; events[method] = {}
        for scene in sorted(gt_tracks):
            c, e = threshold_events({scene:gt_tracks[scene]}, {scene:tracks[scene]}, threshold, cfg)
            counts[method][scene], events[method][scene] = c, e
        print('COMMON THRESHOLD COMPLETE', method, threshold,
              {k:sum(r[k] for r in counts[method].values()) for k in METRICS}, flush=True)
    saved = {r['scene_token']:r for r in read(STAGE4/'evaluation/B0/scene_metrics.json')
             if r['class_name']=='car' and r['policy']=='common_b0'}
    rows = []
    for scene in sorted(gt_tracks, key=lambda t:meta[t]['name']):
        row = dict(scene=meta[scene]['name'], scene_token=scene, threshold=threshold)
        for k,official_key in METRICS.items():
            key = 'num_fragmentations' if k=='frag' else official_key
            assert counts['B0'][scene][k] == saved[scene][key], (scene,k)
            row.update({f'B0_{k}':counts['B0'][scene][k], f'V1_{k}':counts['V1'][scene][k],
                        f'delta_{k}':counts['V1'][scene][k]-counts['B0'][scene][k]})
        rows.append(row)
    assert len(rows)==150
    selected = select_scenes(rows)
    case_rows=[]
    for case in selected:
        token=case['scene_token']; ev={m:events[m][token] for m in events}
        case['candidates']=candidate_events(case,ev,frames[token])
        case['trace_status']='requires B0/V1 pre-update state/cost/covariance trace'
        # FP has no official GT identity. Preserve it separately; do not invent a GT match.
        case['fp_tracks']={m:dict(Counter(r['track_id'] for r in ev[m] if r['event']=='FP')) for m in ev}
        for group in case['candidates']:
            for event in group['differing_events']:
                case_rows.append(dict(scene=case['scene'],reason=case['reason'],threshold=threshold,**event,
                    cause='undetermined',status='Phase A: output event only; pre-update trace pending'))
        if case['reason'] == 'FP increase':
            # An unmatched prediction has no official GT identity. Keep per-method
            # FP rows without pretending that equal track ID numbers identify objects.
            for method, method_events in ev.items():
                for event in method_events:
                    if event['event'] == 'FP':
                        case_rows.append(dict(scene=case['scene'],reason=case['reason'],threshold=threshold,
                            gt_instance=None,frame_idx=frames[token][event['timestamp_us']],
                            timestamp_us=event['timestamp_us'],method=method,track_id=event['track_id'],
                            output_event='FP',cause='undetermined',
                            status='Phase A: unmatched prediction; no GT identity assigned'))
        print('SELECTED',case['scene'],case['reason'],{k:case['delta_'+k] for k in METRICS},flush=True)
    write_csv(out/'scene_comparison.csv',rows)
    write_json(out/'selected_cases.json',dict(threshold=threshold,threshold_policy='Original High Car best MOTA; official track-average score',
        selection_rule='two largest IDS decreases/increases, FN then FP tie-break; distinct largest FP/Frag increase, max six scenes',
        frame_index='zero-based keyframe; trace also records original key+mid event ID',cases=selected))
    write_csv(out/'case_analysis.csv',case_rows)
    chosen={c['scene_token'] for c in selected}
    save_pickle(out/'selected_evaluation.pkl',dict(gt={s:gt_tracks[s] for s in chosen},
        predictions={m:{s:p[s] for s in chosen} for m,p in predictions.items()},
        events={m:{s:e[s] for s in chosen} for m,e in events.items()},frames={s:frames[s] for s in chosen}))
    save_pickle(out/'all_scene_events.pkl',events)
    # Existing physical B1 is actual-dt CTRV with its own covariance policy, not a fully matched ODE control.
    auxiliary={}
    path=STAGE4/'evaluation/B1/scene_metrics.json'
    if path.exists():
        b1={r['scene_token']:r for r in read(path) if r['policy']=='common_b0' and r['class_name']=='car'}
        auxiliary={c['scene']:b1[c['scene_token']] for c in selected}
    write_json(out/'physical_auxiliary.json',clean(auxiliary))
    draw_scene_changes(out,rows)
    write_json(out/'comparison_complete.json',dict(inputs=manifest,scenes=150,samples=6019,threshold=threshold,
        B0_scene_counts_verified=True,totals={m:{k:sum(r[k] for r in counts[m].values()) for k in METRICS} for m in counts},
        selected_scenes=[c['scene'] for c in selected],phase='A'))


def draw_scene_changes(out,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,1,figsize=(16,10),sharex=True)
    for ax,k in zip(axes,METRICS):
        y=[r['delta_'+k] for r in rows]
        ax.bar(range(len(rows)),y,color=['#c44e52' if x>0 else '#4c72b0' for x in y])
        ax.axhline(0,color='black',lw=.6);ax.set_ylabel('Delta '+k.upper());ax.grid(axis='y',alpha=.2)
    axes[-1].set_xticks(range(0,len(rows),5),[r['scene'] for r in rows[::5]],rotation=90)
    fig.suptitle('Car: V1 T3 - Original High | common High best-MOTA threshold\nNegative = fewer errors; scenes sorted by name')
    fig.tight_layout();(out/'figures').mkdir(exist_ok=True)
    fig.savefig(out/'figures/scene_changes.png',dpi=160);plt.close(fig)


class DiagnosticTracker(ReplayTracker, LearnedTracker):
    """Reuse original ReplayTracker hooks and the exact Stage1 learned adapter."""
    def __init__(self,config,adapter,original):
        LearnedTracker.__init__(self,config,adapter,collect=False,original=original)
        self.target_id=self.intervention_frame=-1;self.plan=None;self.variant='baseline'
        self.lineages={};self.records=[];self.injection_count=0

    def car_states(self):
        return {tid:dict(state=np.asarray(t.motion_management.state).ravel().copy(),
            P=np.asarray(t.motion_management.P).copy(),
            Q=np.asarray(t.motion_management.Q).copy(), R=np.asarray(t.motion_management.R).copy(),
            score=copy.deepcopy(vars(t.score_management[t.timestamp])), life=t.life_management.state,
            time_since_update=t.life_management.time_since_update)
            for tid,t in self.valid_tras.items() if t.class_label==2}

    def tras_predict(self):
        before=self.car_states()
        ReplayTracker.tras_predict(self)
        self.record['car_before']=before
        self.record['source_timestamps_us']=dict(self.stamps)
        self.record['car_prediction']=self.car_states()
        self.record['prediction_F']={tid:np.asarray(t.motion_management.F).copy()
            for tid,t in self.valid_tras.items() if t.class_label==2}

    def step(self,step):
        self.frame_idx=step['frame_idx'];self.actual_timestamp_us=step['timestamp_us'];self.camera_times=step['camera_times']
        data=copy.deepcopy(step['data'])
        LearnedTracker.advance(self,data,step['timestamp_us'])
        self.record['output']=sorted_output(data)
        self.record['car_posterior']=self.car_states()
        self.record['dead_car_ids']=[tid for tid,t in self.dead_tras.items() if t.class_label==2]
        self.record['detections']={k:copy.deepcopy(data.get(k)) for k in ['mix_np_dets_3d','single_np_dets_3d']}
        self.records.append(self.record)
        return self.record


def collect(out,max_steps=None):
    """User-invoked selected-scene replay only; no GT loaded or passed to tracker."""
    torch.set_num_threads(1)
    chosen=read(out/'selected_cases.json')['cases']
    if not 4<=len(chosen)<=6:raise ValueError('Only the selected 4-6 scenes may be collected')
    manifest=read(V1/'manifest.json')
    assert digest(CHECKPOINT)==manifest['checkpoint_sha256']
    assert digest(CONFIG)==manifest['tracker_config_sha256']
    if digest('ctmot/training/stage1_tracking.py') != manifest['source_sha256']:
        raise ValueError('Stage1 tracking adapter changed since completed experiment')
    for path,h in {**manifest['prediction_source_sha256'],**manifest['original_source_sha256']}.items():
        if digest(path)!=h:raise ValueError('Source changed since completed experiment: '+path)
    destination=out/('smoke' if max_steps else 'traces');destination.mkdir(exist_ok=True)
    checks=[]
    scenes=chosen[:1] if max_steps else chosen
    for case in scenes:
        scene=case['scene'];cache_path=STAGE4/'inputs'/(scene+'.pkl');cache=load_pickle(cache_path)
        for method in ['B0','V1']:
            archived_path=(STAGE4/'tracking/B0' if method=='B0' else V1/'scenes/T3')/(scene+'.json')
            archived=read(archived_path)['results']
            provenance=dict(scene=scene,method=method,source_sha256=digest(archived_path),cache_sha256=digest(cache_path),
                checkpoint_sha256=digest(CHECKPOINT),runner_sha256=digest(__file__),
                config_sha256=digest(CONFIG),jacobian_method='variational' if method=='V1' else 'original',max_steps=max_steps)
            path=destination/(scene+'_'+method+'.pkl.gz');check_path=destination/(scene+'_'+method+'.json')
            if path.exists() and check_path.exists():
                saved=read(check_path)
                if saved['inputs']!=provenance:raise ValueError('Trace provenance changed; use separate output')
                checks.append(saved);print('REUSE TRACE',scene,method,flush=True);continue
            config=yaml.safe_load(CONFIG.read_text());timing_path(destination,scene+'_'+method)
            tracker=DiagnosticTracker(config,None if method=='B0' else predictor(CHECKPOINT,'T3','variational'),method=='B0')
            started=time.perf_counter();maximum=0.;verified=0
            for step in cache['steps'][:max_steps]:
                record=tracker.step(step)
                if record['is_keyframe']:
                    check=compare_outputs(archived[record['token']],record['output'])
                    maximum=max(maximum,check['max_abs_error']);verified+=1
            with gzip.open(str(path)+'.tmp','wb',compresslevel=3) as f:pickle.dump(tracker.records,f,protocol=4)
            Path(str(path)+'.tmp').replace(path)
            info=dict(inputs=provenance,steps=len(tracker.records),verified_keyframes=verified,
                max_output_error=maximum,seconds=time.perf_counter()-started,trace_bytes=path.stat().st_size,
                health=tracker.health,counters=tracker.counters)
            write_json(check_path,clean(info));checks.append(info)
            print('TRACE VERIFIED',scene,method,verified,'keyframes',round(info['seconds'],2),'s',flush=True)
    write_json(destination/'collection_status.json',dict(status='smoke_complete' if max_steps else 'complete',checks=checks))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['compare','collect','smoke'],required=True)
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--dataroot',type=Path,default=Path('/home/allen-5070ti/dataset/nuScenes/full_trainval'))
    args=parser.parse_args()
    if args.mode=='compare':compare(args.output_dir,args.dataroot)
    else:collect(args.output_dir,max_steps=4 if args.mode=='smoke' else None)


if __name__=='__main__':main()

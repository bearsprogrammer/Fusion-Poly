"""Phase C read-only analysis of completed Stage2-A selected-scene traces.

Uses GT only for offline correspondence/diagnosis; never executes a tracker.
All figures label raw keyframe annotations separately from devkit interpolation.
"""
import argparse
import csv
import gzip
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion

from ctmot.proto.validate_history import association_cost
from ctmot.proto.validate_history import iter_json_array
from ctmot.stage4.common import load_pickle, compare_outputs
from ctmot.training.reporting import write_json, write_csv
from ctmot.training.evaluate_tolerance import digest
from ctmot.training.stage2a_failure_analysis import (DEFAULT_OUT, STAGE4, V1, CHECKPOINT,
    CONFIG, read, threshold_events)

METHODS = ('B0', 'V1')
COLORS = {'B0':'#3366aa', 'V1':'#d55e00'}


def prepare_raw_annotations(root, cases):
    path=root/'raw_annotations_selected.json'
    if path.exists():return
    tokens=set()
    for case in cases:
        tokens.update(s['token'] for s in load_pickle(STAGE4/'inputs'/(case['scene']+'.pkl'))['samples'])
    source=Path('/home/allen-5070ti/dataset/nuScenes/full_trainval/v1.0-trainval/sample_annotation.json')
    selected=[a for a in iter_json_array(source) if a['sample_token'] in tokens]
    write_json(path,selected)


def wrap(angle):
    return (np.asarray(angle)+np.pi) % (2*np.pi)-np.pi


def box_iou(row, annotation):
    from geometry.nusc_box import NuscBox
    from geometry.nusc_distance import iou_3d
    def geom(center, size, quat):
        box=NuscBox(center,size,quat,name='car')
        return {'np_dets':np.array([[*center,*size,0.,0.,*quat,1.,2.]]),
                'np_dets_bottom_corners':np.array([box.bottom_corners_])}
    _,iou=iou_3d(geom(row[:3],row[3:6],row[8:12]),
                       geom(annotation['translation'],annotation['size'],annotation['rotation']))
    return float(iou[0,0])


def summary(value):
    a=np.asarray(value,dtype=float)
    return dict(count=len(a),mean=float(a.mean()) if len(a) else None,
                max=float(a.max()) if len(a) else None)


def same_bev_limits(axes):
    """Identical square metric extent prevents a straight path collapsing a panel."""
    xlims=[a.get_xlim() for a in axes];ylims=[a.get_ylim() for a in axes]
    x0,x1=min(x[0] for x in xlims),max(x[1] for x in xlims)
    y0,y1=min(y[0] for y in ylims),max(y[1] for y in ylims)
    half=max(x1-x0,y1-y0,4.)/2
    for ax in axes:
        ax.set_xlim((x0+x1)/2-half,(x0+x1)/2+half)
        ax.set_ylim((y0+y1)/2-half,(y0+y1)/2+half)


def raw_motion(history, frame):
    """Causal secants of actual raw annotations, never interpolated evaluation GT."""
    values=[v for f,v in sorted(history.items()) if f<=frame]
    if not values:return {}
    current=values[-1];result={'gt_yaw':Quaternion(current['rotation']).yaw_pitch_roll[0]}
    if len(values)<2:return result
    def secant(a,b):
        dt=(b['timestamp_us']-a['timestamp_us'])/1e6
        v=(np.asarray(b['translation'])[:2]-a['translation'][:2])/dt
        return dt,float(np.linalg.norm(v)),float(wrap(Quaternion(b['rotation']).yaw_pitch_roll[0]-Quaternion(a['rotation']).yaw_pitch_roll[0])/dt)
    dt,speed,omega=secant(values[-2],current)
    result.update(gt_past_speed=speed,gt_past_yaw_rate=omega,gt_motion_span_s=dt)
    if len(values)>2:
        dt0,speed0,omega0=secant(values[-3],values[-2])
        result.update(gt_past_accel=(speed-speed0)/((dt+dt0)/2),
                      gt_past_yaw_accel=(omega-omega0)/((dt+dt0)/2))
    return result


def detection_candidate(record, gt, neighbors):
    """Nearest Car detection within 2m XY, with IoU and ambiguity diagnostics.

    This is an analysis proxy, not an observed detector object identity.
    """
    values=[]
    for stage,key in [('mix','mix_np_dets_3d'),('pure3d','single_np_dets_3d')]:
        ds=record['detections'].get(key)
        for i,d in enumerate([] if ds is None else ds):
            if int(d[13])==2:
                values.append((float(np.linalg.norm(d[:2]-gt['translation'][:2])),stage,i,np.asarray(d)))
    values.sort(key=lambda x:(x[0],x[1],x[2]))
    if not values or values[0][0]>=2:return None
    distance,stage,i,d=values[0]
    other=sorted((float(np.linalg.norm(d[:2]-b['translation'][:2])),b['instance_token']) for b in neighbors)
    nearest=other[0][1] if other else None
    iou=box_iou(d,gt)
    return dict(stage=stage,index=i,box=d,distance=distance,iou=iou,
        second_distance=values[1][0] if len(values)>1 else None,
        nearest_gt=nearest,confident=bool(nearest==gt['instance_token'] and iou>=.3),
        annotation='nearest Car center <2m; reliable proxy iff nearest raw GT identity agrees and 3D IoU>=0.3')


def assignment_info(record,tid,candidate):
    result={}
    if candidate is None:return result
    stage,index=candidate['stage'],candidate['index']
    allocation=next((a for a in record.get('allocations',[]) if a['stage']==stage and a['detection_index']==index),None)
    result.update(candidate_stage=stage,candidate_index=index,candidate_gt_xy_m=candidate['distance'],
        candidate_gt_iou3d=candidate['iou'],candidate_score=float(candidate['box'][12]),
        candidate_reliable=candidate['confident'],candidate_nearest_raw_gt=candidate['nearest_gt'],
        candidate_allocated_id=None if allocation is None else allocation['track_id'],
        candidate_allocation_kind=None if allocation is None else allocation['kind'])
    if tid is None or tid not in record['car_prediction']:return result
    prediction=next(row for row in record['predictions'] if int(row[14])==tid)
    cost=association_cost(prediction,candidate['box']);xyz=float(np.linalg.norm(prediction[:3]-candidate['box'][:3]))
    limit=1.1 if stage=='mix' else 1.5
    result.update(raw_cost=cost,cost_limit=limit,spatial_xyz_m=xyz,spatial_pass=xyz<3.,
        cost_pass=cost<=limit,cost_gate_margin=limit-cost,candidate_assigned_to_reference=allocation is not None and allocation['track_id']==tid)
    st=next((s for s in record['stages'] if s['stage']==stage),None)
    if st is None or tid not in st['track_ids']:
        result.update(matrix_present=False,cascade_excluded=True)
    else:
        col=list(st['track_ids']).index(tid);matrix=st['cost'][2];recorded=float(matrix[index,col])
        if np.isfinite(recorded):
            np.testing.assert_allclose(recorded,cost,rtol=0,atol=1e-10)
        result.update(matrix_present=True,cascade_excluded=False,
            recorded_cost=recorded if np.isfinite(recorded) else None,recorded_cost_inf=bool(np.isinf(recorded)))
        valid=sorted((float(v),int(st['track_ids'][j])) for j,v in enumerate(matrix[index]) if np.isfinite(v) and v<=limit)
        result['candidate_eligible_tracks']=len(valid)
        result['candidate_best_two_margin']=valid[1][0]-valid[0][0] if len(valid)>=2 else None
        result['best_track_id']=valid[0][1] if valid else None
        if allocation and allocation['track_id'] in st['track_ids']:
            selected_col=list(st['track_ids']).index(allocation['track_id'])
            result['candidate_assigned_cost']=float(matrix[index,selected_col])
    own=next((a for a in record.get('allocations',[]) if a['track_id']==tid and a['kind']=='matched'),None)
    if own:
        key='mix_np_dets_3d' if own['stage']=='mix' else 'single_np_dets_3d'
        selected=record['detections'][key][own['detection_index']]
        result.update(reference_selected_stage=own['stage'],reference_selected_index=own['detection_index'],
                      reference_selected_xy=selected[:2].tolist())
    return result


def track_mean_score(predictions,tid):
    values=[b.tracking_score for boxes in predictions.values() for b in boxes if b.tracking_id==str(tid)]
    return float(values[0]) if values else None


def correction_diagnostic(record,tid):
    """Recalculate the saved successful 3D update; do not run/modify a tracker."""
    from motion_module.motion_model import CTRV
    from pre_processing import arraydet2box
    allocation=next((a for a in record.get('allocations',[]) if a['track_id']==tid and a['kind']=='matched'),None)
    if allocation is None:return {}
    key='mix_np_dets_3d' if allocation['stage']=='mix' else 'single_np_dets_3d'
    detection=record['detections'][key][allocation['detection_index']]
    box=arraydet2box(np.array([detection]))[0][0]
    model=CTRV(has_velo=True,has_geofilter=False,noise_est=False,dt=.25)
    pred=record['car_prediction'][tid];post=record['car_posterior'].get(tid)
    if post is None:return {}
    state=np.mat(pred['state']).T;P=np.asarray(pred['P'])
    H=np.asarray(model.getMeaStateH(state));R=np.asarray(model.getMeaNoiseR(2))
    residual=model.getMeasureInfo(dict(nusc_box=box,np_array=detection))-model.StateToMeasure(state)
    model.warpResYawToPi(residual)
    S=H@P@H.T+R;K=np.linalg.solve(S,(P@H.T).T).T
    corrected=state+np.mat(K)@residual;model.warpStateYawToPi(corrected)
    error=float(np.max(np.abs(np.asarray(corrected).ravel()-post['state'])))
    # Independent floating-point arithmetic may differ slightly from np.matrix inverse.
    if error>1e-8:raise AssertionError('Saved correction does not reproduce: '+str(error))
    return dict(correction_reproduction_max_error=error,correction_S_condition=float(np.linalg.cond(S)),
                correction_K_xx=float(K[0,0]),correction_K_yy=float(K[1,1]),
                selected_detection_gt_proxy_rule='actual allocated detection, not reassigned by analysis')


def row_for(record,gt,neighbors,tid,basis,method,scene,gtid,event,unfiltered,predictions,threshold,history):
    t=record['timestamp_us'];p=record['car_prediction'].get(tid);before=record['car_before'].get(tid)
    posterior=record['car_posterior'].get(tid)
    curid=None if event is None or event['track_id'] is None else int(event['track_id'])
    candidate=detection_candidate(record,gt,neighbors)
    row=dict(scene=scene,gt_instance=gtid,method=method,frame_idx=record['frame_idx'],timestamp_us=t,
        reference_track_id=tid,reference_identity_basis=basis,output_event=None if event is None else event['event'],
        common_threshold=threshold,output_track_id=curid,
        unthresholded_event=None if unfiltered is None else unfiltered['event'],
        unthresholded_track_id=None if unfiltered is None else unfiltered['track_id'],
        gt_xy=gt['translation'][:2],gt_num_points=gt['num_lidar_pts']+gt['num_radar_pts'],
        **raw_motion(history,record['frame_idx']))
    if p is not None:
        state=p['state'];b=before['state'];actual=(t-record['source_timestamps_us'][tid])/1e6
        source_stamp=record['source_timestamps_us'][tid]
        source_gt=next((g for _,g in history.items() if g['timestamp_us']==source_stamp),None)
        row.update(prediction_xy=state[:2].tolist(),prediction_xy_error_m=float(np.linalg.norm(state[:2]-gt['translation'][:2])),
            prediction_speed=float(state[6]),prediction_yaw=float(state[7]),prediction_yaw_rate=float(state[8]),
            before_speed=float(b[6]),before_yaw=float(b[7]),before_yaw_rate=float(b[8]),
            actual_dt_s=actual,source_timestamp_us=source_stamp,
            integration_dt_s=.25 if method=='B0' else actual,
            prediction_P_trace_xy=float(np.trace(p['P'][:2,:2])),prediction_P_min_eig=float(np.linalg.eigvalsh((p['P']+p['P'].T)/2).min()),
            reference_camera_matched=any(a['track_id']==tid for a in record.get('camera_matches',[])),
            reference_raw_output=any(int(a['tracking_id'])==tid for a in record['output']),
            reference_dead=tid in record['dead_car_ids'],
            source_xy_error_m=None if source_gt is None else float(np.linalg.norm(b[:2]-source_gt['translation'][:2])))
        row['effective_accel']=(float(state[6])-float(b[6]))/actual
        row['effective_yaw_accel']=(float(state[8])-float(b[8]))/actual
        available={f:g for f,g in history.items() if g['timestamp_us']<=source_stamp}
        if available:
            row.update({'gt_at_source_'+k:v for k,v in raw_motion(available,max(available)).items()})
        row['reference_mean_score']=track_mean_score(predictions,tid)
        # Offline mean-only propagation of the saved state. It does not change
        # association/P/history and is not a rollout or a new evaluated model.
        from motion_module.motion_model import CTRV
        physical=CTRV(has_velo=True,has_geofilter=False,noise_est=True,dt=actual)
        actual_mean=np.asarray(physical.stateTransition(np.mat(b).T)).ravel()
        physical.dt=.25
        nominal_mean=np.asarray(physical.stateTransition(np.mat(b).T)).ravel()
        row.update(same_anchor_actual_ctrv_xy_error_m=float(np.linalg.norm(actual_mean[:2]-gt['translation'][:2])),
            same_anchor_nominal_ctrv_xy_error_m=float(np.linalg.norm(nominal_mean[:2]-gt['translation'][:2])),
            same_anchor_actual_ctrv_vs_trace_xy_m=float(np.linalg.norm(actual_mean[:2]-state[:2])))
    if posterior is not None:
        row.update(posterior_xy=posterior['state'][:2].tolist(),posterior_xy_error_m=float(np.linalg.norm(posterior['state'][:2]-gt['translation'][:2])),
            posterior_speed=float(posterior['state'][6]),posterior_yaw_rate=float(posterior['state'][8]),
            posterior_life=posterior['life'],posterior_time_since_update=posterior['time_since_update'],
            posterior_score=posterior['score']['final_score'],posterior_P_trace_xy=float(np.trace(posterior['P'][:2,:2])))
        if p is not None:row.update(correction_diagnostic(record,tid))
    row.update(assignment_info(record,tid,candidate))
    if curid is not None:
        row['output_track_mean_score']=track_mean_score(predictions,curid)
        current_prediction=record['car_prediction'].get(curid)
        current_posterior=record['car_posterior'].get(curid)
        if current_prediction is not None:
            row['output_track_pre_xy']=current_prediction['state'][:2].tolist()
            row['output_track_pre_xy_error_m']=float(np.linalg.norm(current_prediction['state'][:2]-gt['translation'][:2]))
            if curid!=tid:
                row.update({'output_track_'+k:v for k,v in correction_diagnostic(record,curid).items()})
        if current_posterior is not None:
            row['output_track_posterior_xy_error_m']=float(np.linalg.norm(current_posterior['state'][:2]-gt['translation'][:2]))
    if event and event['event']=='MISS':
        row['miss_mechanism']='score_filter' if unfiltered and unfiltered['event'] in ('MATCH','SWITCH') else 'geometry_or_missing_output'
    return row


def clean_json(value):
    if isinstance(value,np.ndarray):return clean_json(value.tolist())
    if isinstance(value,np.generic):return clean_json(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    if isinstance(value,dict):return {str(k):clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean_json(v) for v in value]
    return value


def serial_rows(rows):
    return [{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in clean_json(rows)]


def classify(row):
    """Conservative observable mechanism; not a causal attribution to training."""
    category='5. Other / undetermined';mechanism='insufficient direct evidence';confidence='Low'
    if row.get('miss_mechanism')=='score_filter':
        mechanism='track-average score threshold removes an otherwise GT-matched output';confidence='High'
    elif row.get('output_event')=='MATCH' and row.get('unthresholded_event')=='SWITCH':
        mechanism='common-threshold MATCH hides an unthresholded ID switch; coverage/score effect';confidence='High'
    elif row.get('reference_dead'):
        category='4. Track lifecycle';mechanism='previous GT-matched identity already dead';confidence='Medium'
    elif row.get('candidate_reliable') and row.get('prediction_xy_error_m') is not None:
        if row.get('spatial_pass') is False or row.get('cost_pass') is False:
            category='2. Association ambiguity / gating failure'
            mechanism='spatial gate rejects GT-proxy pair' if not row.get('spatial_pass') else 'geometry cost gate rejects GT-proxy pair'
            confidence='High'
        elif row.get('candidate_assigned_to_reference') is False:
            category='2. Association ambiguity / gating failure'
            mechanism='eligible GT-proxy pair not selected by actual cascade/Hungarian';confidence='High'
        elif row.get('output_event')=='MISS' and row.get('posterior_xy_error_m',0)>=2:
            category='3. Covariance / correction'
            mechanism='3D association succeeds, corrected output remains outside 2m evaluation gate';confidence='High'
        elif row.get('candidate_assigned_to_reference'):
            mechanism='GT-proxy association and identity continuation confirmed';confidence='High'
    elif row.get('candidate_gt_xy_m') is not None:
        mechanism='GT-proxy quality insufficient (IoU/nearest-object ambiguity); root cause not assigned'
    return dict(cause=category,mechanism=mechanism,evidence_confidence=confidence,
                attribution_limit='Observed mechanism only; High vs V1 also changes timestamps and covariance/Jacobian')


def analyze(root):
    from nuscenes.eval.common.config import config_factory
    selection=read(root/'selected_cases.json');threshold=selection['threshold']
    status=read(root/'traces/collection_status.json')
    if status['status']!='complete' or len(status['checks'])!=12:raise ValueError('Need complete six-scene/two-method traces')
    with (root/'selected_evaluation.pkl').open('rb') as f:archive=pickle.load(f)
    prepare_raw_annotations(root,selection['cases'])
    raw=read(root/'raw_annotations_selected.json')
    data_root=Path('/home/allen-5070ti/dataset/nuScenes/full_trainval/v1.0-trainval')
    categories={r['token']:r['name'] for r in read(data_root/'category.json')}
    car_ids={r['token'] for r in read(data_root/'instance.json') if categories[r['category_token']]=='vehicle.car'}
    raw=[r for r in raw if r['instance_token'] in car_ids]
    raw_by_sample=defaultdict(list)
    for r in raw:raw_by_sample[r['sample_token']].append(r)
    all_rows=[];event_rows=[];scene_results={};provenance=[];all_fp=[]
    for case in selection['cases']:
        scene,token=case['scene'],case['scene_token']
        cache=load_pickle(STAGE4/'inputs'/(scene+'.pkl'))
        samples=cache['samples']; histories=defaultdict(dict)
        for frame,sample in enumerate(samples):
            for ann in raw_by_sample[sample['token']]:
                histories[ann['instance_token']][frame]=dict(ann,timestamp_us=sample['timestamp'])
        traces={};events={};no_score={};results={};trace_checks={}
        for method in METHODS:
            path=root/f'traces/{scene}_{method}.pkl.gz';info=read(root/f'traces/{scene}_{method}.json')
            original=(STAGE4/'tracking/B0' if method=='B0' else V1/'scenes/T3')/(scene+'.json')
            for key,p in [('source_sha256',original),('cache_sha256',STAGE4/'inputs'/(scene+'.pkl')),
                          ('checkpoint_sha256',CHECKPOINT),('config_sha256',CONFIG)]:
                if digest(p)!=info['inputs'][key]:raise ValueError('Changed '+str(p))
            with gzip.open(path,'rb') as f:records=pickle.load(f)
            assert len(records)==info['steps']==len(cache['steps'])
            old=read(original)['results'];maximum=0.;verified=0
            for record,step in zip(records,cache['steps']):
                assert record['timestamp_us']==step['timestamp_us'] and record['token']==step['data']['sample_token']
                if record['is_keyframe']:
                    maximum=max(maximum,compare_outputs(old[record['token']],record['output'])['max_abs_error']);verified+=1
                for tid,p in record['car_prediction'].items():
                    box=next(v for v in record['predictions'] if int(v[14])==tid)
                    np.testing.assert_allclose(p['state'][:3],box[:3],rtol=0,atol=1e-10)
                    assert np.isfinite(p['P']).all() and record['source_timestamps_us'][tid]<record['timestamp_us']
            traces[method]=records
            events[method]={(r['gt_id'],r['timestamp_us']):r for r in archive['events'][method][token] if r['gt_id']}
            _,unfiltered=threshold_events({token:archive['gt'][token]},
                {token:archive['predictions'][method][token]},-np.inf,config_factory('tracking_nips_2019'))
            no_score[method]={(r['gt_id'],r['timestamp_us']):r for r in unfiltered if r['gt_id']}
            check=dict(scene=scene,method=method,trace_sha256=digest(path),verified_keyframes=verified,
                       max_output_error=maximum,collection_seconds=info['seconds'],bytes=info['trace_bytes'],inputs=info['inputs'])
            provenance.append(check);trace_checks[method]=check
        # All 3D detector observations must remain identical across methods.
        for b,v in zip(traces['B0'],traces['V1']):
            for key in ['mix_np_dets_3d','single_np_dets_3d']:
                x,y=b['detections'].get(key),v['detections'].get(key)
                if x is None or y is None:assert x is None and y is None
                else:np.testing.assert_array_equal(x,y)
        gtids=[g['gt_instance'] for g in case['candidates']]
        scene_rows=[]
        for gtid in gtids:
            history=histories[gtid]
            for method in METHODS:
                last_common=last_unfiltered=None
                for record in traces[method]:
                    if not record['is_keyframe']:continue
                    frame=record['frame_idx'];t=record['timestamp_us'];event=events[method].get((gtid,t));unfiltered=no_score[method].get((gtid,t))
                    if frame in history:
                        tid,basis=(last_common,'previous common-threshold GT match') if last_common is not None else (
                            (last_unfiltered,'previous unthresholded GT match') if last_unfiltered is not None else (
                             (int(unfiltered['track_id']),'current unthresholded GT match; no previous identity') if unfiltered and unfiltered['track_id'] else (None,'no GT-matched reference')))
                        row=row_for(record,history[frame],raw_by_sample[record['token']],tid,basis,method,scene,gtid,event,unfiltered,
                            archive['predictions'][method][token],threshold,history)
                        official=next((b for b in archive['gt'][token][t] if b.tracking_id==gtid),None)
                        row['evaluation_gt_interpolated']=official is not None and official.sample_token!=record['token']
                        row['evaluation_gt_present']=official is not None
                        row['evaluation_gt_xy']=None if official is None else list(official.translation[:2])
                        row['evaluation_gt_raw_xy_difference_m']=None if official is None else float(np.linalg.norm(np.array(official.translation[:2])-history[frame]['translation'][:2]))
                        row['raw_gt_present']=True
                        recent=[r for r in traces[method] if r['timestamp_us']<t and tid in r['car_posterior']][-3:]
                        if len(recent)>=2:
                            a,b=recent[-2:];dt=(b['timestamp_us']-a['timestamp_us'])/1e6
                            sa,sb=a['car_posterior'][tid]['state'],b['car_posterior'][tid]['state']
                            row.update(track_past_accel=float((sb[6]-sa[6])/dt),
                                track_past_yaw_accel=float((sb[8]-sa[8])/dt),track_past_span_s=dt)
                        row.update(classify(row))
                        scene_rows.append(row)
                    elif event is not None:
                        # Devkit creates GT boxes inside annotation gaps. Keep
                        # the evaluation event without inventing raw GT errors.
                        missing=dict(scene=scene,gt_instance=gtid,method=method,frame_idx=frame,
                            timestamp_us=t,common_threshold=threshold,raw_gt_present=False,
                            evaluation_gt_present=True,evaluation_gt_interpolated=True,
                            output_event=event['event'],output_track_id=event['track_id'],
                            unthresholded_event=None if unfiltered is None else unfiltered['event'],
                            cause='5. Other / undetermined',evidence_confidence='Low for root cause',
                            mechanism='official interpolated GT without a raw annotation at this frame; no prediction error assigned')
                        tid=last_common if last_common is not None else last_unfiltered
                        missing['reference_track_id']=tid
                        p=record['car_prediction'].get(tid);post=record['car_posterior'].get(tid)
                        if p is not None:
                            state=p['state']
                            missing.update(prediction_xy=state[:2].tolist(),prediction_speed=float(state[6]),
                                prediction_yaw=float(state[7]),prediction_yaw_rate=float(state[8]))
                        if post is not None:missing['posterior_xy']=post['state'][:2].tolist()
                        scene_rows.append(missing)
                    if event and event['track_id'] is not None:last_common=int(event['track_id'])
                    if unfiltered and unfiltered['track_id'] is not None:last_unfiltered=int(unfiltered['track_id'])
        for group in case['candidates']:
            for event in group['differing_events']:
                for method in METHODS:
                    row=next((r for r in scene_rows if r['method']==method and r['gt_instance']==group['gt_instance'] and r['timestamp_us']==event['timestamp_us']),None)
                    if row:event_rows.append(dict(row,selection_reason=case['reason'],B0_event=event['B0_event'],V1_event=event['V1_event']))
        fp=fp_rows(case,archive,traces,raw_by_sample,threshold)
        all_fp.extend(fp);all_rows.extend(scene_rows)
        scene_results[scene]=dict(rows=scene_rows,traces=traces,histories=histories,case=case,fp=fp,raw_by_sample=raw_by_sample)
        scene_results[scene]['official_predictions']={m:archive['predictions'][m][token] for m in METHODS}
        print('ANALYZED',scene,'history rows',len(scene_rows),'FP rows',len(fp),flush=True)
    paired=defaultdict(dict)
    for row in event_rows:paired[(row['scene'],row['gt_instance'],row['frame_idx'])][row['method']]=row
    for pair in paired.values():
        b,v=pair.get('B0'),pair.get('V1')
        if not b or not v or v.get('output_event')!='MATCH' or b.get('output_event')!='SWITCH':continue
        if v.get('unthresholded_event')!='MATCH' or not v.get('candidate_reliable') or not v.get('candidate_assigned_to_reference'):continue
        if b.get('prediction_xy_error_m') is None or v.get('prediction_xy_error_m') is None:continue
        if v['prediction_xy_error_m']<b['prediction_xy_error_m']:
            v.update(cause='1. Motion prediction / observed improvement',
                mechanism='smaller pre-update XY error accompanies actual GT-proxy association and ID continuation')
        else:
            v.update(cause='2. Association geometry / observed improvement',
                mechanism='association/ID improves despite larger XY error; yaw/shape/candidate competition must be considered')
    for fp in all_fp:
        fp.update(cause='5. Other / evaluation filtering' if fp['official_interpolated'] else '5. Other / unmatched output',
                  evidence_confidence='High for FP/interpolation status; no detector correctness claim')
    for row in event_rows:row['event_kind']='paired_GT_event'
    # Include the explicitly selected FP diagnostic scene in the deliverable,
    # while preserving the fact that these rows have no official GT match.
    fp_scenes={c['scene'] for c in selection['cases'] if c['reason']=='FP increase'}
    event_rows.extend(dict(f,gt_instance=None,event_kind='unmatched_FP',common_threshold=threshold,
        output_event='FP',mechanism='official interpolated FP' if f['official_interpolated'] else 'unmatched raw output',
        attribution_limit='No GT object identity is assigned to an FP') for f in all_fp if f['scene'] in fp_scenes)
    write_csv(root/'prediction_history.csv',serial_rows(all_rows))
    write_csv(root/'case_analysis.csv',serial_rows(event_rows))
    write_json(root/'case_analysis.json',clean_json(event_rows))
    write_csv(root/'fp_analysis.csv',serial_rows(all_fp))
    fp_comparison=fp_by_birth(scene_results)
    write_json(root/'fp_birth_comparison.json',clean_json(fp_comparison))
    write_json(root/'analysis_provenance.json',dict(phase='C',traces=provenance,
        collection_status_sha256=digest(root/'traces/collection_status.json'),
        raw_annotation_sha256=digest(root/'raw_annotations_selected.json'),analysis_source_sha256=digest(__file__),
        checkpoint_sha256=digest(CHECKPOINT),threshold=threshold,
        note='Saved traces only; no tracker or training executed. Raw keyframe GT used for prediction errors; official interpolated GT retained only for evaluation attribution.'))
    write_json(root/'diagnostic_summary.json',clean_json(dict(
        rows=len(all_rows),event_rows=len(event_rows),fp_rows=len(all_fp),
        event_cause_counts=dict(Counter(r['cause'] for r in event_rows)),
        correction_checks=sum('correction_reproduction_max_error' in r for r in all_rows),
        max_correction_reproduction_error=max((r.get('correction_reproduction_max_error',0.) for r in all_rows),default=0.),
        selected_gt_prediction_error={m:summary([r['prediction_xy_error_m'] for r in all_rows if r['method']==m and 'prediction_xy_error_m' in r and not r['evaluation_gt_interpolated']]) for m in METHODS})))
    draw_cases(root,scene_results)
    selection['phase']='C_complete'
    for case in selection['cases']:
        case['trace_status']='complete; all saved keyframe outputs reverified'
        case['analysis_status']='complete; see case_analysis.csv and README for confidence/limits'
    write_json(root/'selected_cases.json',selection)
    write_json(root/'analysis_complete.json',dict(status='complete',phase='C',scenes=len(scene_results),
        gt_event_rows=sum(r['event_kind']=='paired_GT_event' for r in event_rows),
        fp_case_rows=sum(r['event_kind']=='unmatched_FP' for r in event_rows),
        figures=[p.name for p in sorted((root/'figures').glob('*.png'))],
        analysis_source_sha256=digest(__file__)))
    return scene_results,event_rows,all_fp


def fp_by_birth(results):
    comparisons=[]
    for scene,result in results.items():
        by_method={}
        for method in METHODS:
            lineages={}
            for rec in result['traces'][method]:
                for tid,v in rec.get('after',{}).items():
                    lineages[tid]=v['lineage']
            values={}
            for tid,lineage in lineages.items():
                fps=[f for f in result['fp'] if f['method']==method and f['track_id']==tid]
                values[lineage]=dict(track_id=tid,fp=len(fps),interpolated_fp=sum(f['official_interpolated'] for f in fps),
                    fp_frames=[f['frame_idx'] for f in fps],score=track_mean_score(result['official_predictions'][method],tid))
            by_method[method]=values
        for lineage in sorted(set(by_method['B0'])|set(by_method['V1'])):
            b,v=(by_method[m].get(lineage,{'fp':0,'interpolated_fp':0}) for m in METHODS)
            if not (b['fp'] or v['fp']):continue
            comparisons.append(dict(scene=scene,birth_lineage=lineage,B0=b,V1=v,delta_fp=v['fp']-b['fp']))
    return comparisons


def fp_rows(case,archive,traces,raw_by_sample,threshold):
    rows=[];token=case['scene_token'];scene=case['scene']
    for method in METHODS:
        by_time={r['timestamp_us']:r for r in traces[method] if r['is_keyframe']}
        for event in archive['events'][method][token]:
            if event['event']!='FP':continue
            t=event['timestamp_us'];tid=int(event['track_id']);record=by_time[t]
            official=next(b for b in archive['predictions'][method][token][t] if b.tracking_id==str(tid))
            output=next((b for b in record['output'] if int(b['tracking_id'])==tid),None)
            ann=raw_by_sample[record['token']]
            nearest=min(ann,key=lambda a:np.linalg.norm(np.array(a['translation'][:2])-official.translation[:2])) if ann else None
            after=record['car_posterior'].get(tid)
            lineage=next((r['after'][tid]['lineage'] for r in traces[method] if tid in r.get('after',{})),None)
            rows.append(dict(scene=scene,method=method,frame_idx=record['frame_idx'],timestamp_us=t,track_id=tid,
                birth_lineage=lineage,official_score=official.tracking_score,official_xy=list(official.translation[:2]),
                raw_output_present=output is not None,official_interpolated=official.sample_token!=record['token'],
                nearest_raw_gt=None if nearest is None else nearest['instance_token'],
                nearest_raw_gt_xy_m=None if nearest is None else float(np.linalg.norm(np.array(nearest['translation'][:2])-official.translation[:2])),
                state_life=None if after is None else after['life'],time_since_update=None if after is None else after['time_since_update'],
                current_3d_observation=any(a['track_id']==tid for a in record.get('allocations',[])),
                current_camera_observation=any(a['track_id']==tid for a in record.get('camera_matches',[]))))
    return rows


# A fixed representative in each of the six preselected scenes. Others remain in CSV/JSON.
FOCUS={
 'scene-0099':('d7d1485e099c46829ac2a8ea8012458d',20,17,23),
 'scene-0969':('8037bbb414e545c087424e8fd51ada41',23,18,26),
 'scene-0332':('bcc631db371344978f84c096f65df455',13,8,16),
 'scene-0094':('82d84c7722a94a66866f1a7175ca06ec',4,1,7),
 'scene-0558':(None,21,1,24),
 'scene-0559':('c23e9d4ec710452fa139dd0c0bc1e5d7',23,19,25)}


def draw_cases(root,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon
    from geometry.nusc_box import NuscBox
    plt.rcParams.update({'font.size':9})
    for scene,result in results.items():
        gtid,focus,start,end=FOCUS[scene]
        traces=result['traces'];histories=result['histories'];rows=result['rows']
        if gtid is None:
            draw_fp(root,scene,result);continue
        history=histories[gtid];origin=np.array(history[focus]['translation'][:2]);window=range(start,end+1)
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        for ax,method in zip(axes,METHODS):
            color=COLORS[method]
            gtxy=np.array([history[f]['translation'][:2] for f in window if f in history])-origin
            ax.plot(*gtxy.T,'o-',c='black',lw=2,label='Raw keyframe GT')
            selected=[r for r in rows if r['method']==method and r['gt_instance']==gtid and start<=r['frame_idx']<=end]
            for field,marker,label,ls in [('prediction_xy','x','Pre-update prediction','--'),('posterior_xy','s','Posterior','-')]:
                points=np.array([r[field] for r in selected if field in r])-origin
                if len(points):ax.plot(*points.T,marker=marker,color=color,ls=ls,lw=1,label=label,alpha=.8)
            detections=[]
            for r in selected:
                if r['frame_idx'] not in history:continue
                rec=next(t for t in traces[method] if t['is_keyframe'] and t['frame_idx']==r['frame_idx'])
                cand=detection_candidate(rec,history[r['frame_idx']],result['raw_by_sample'][rec['token']])
                if cand is not None:
                    detections.append(cand['box'][:2]-origin)
                    if r['frame_idx']==focus and 'prediction_xy' in r:
                        pred=np.array(r['prediction_xy'])-origin;det=cand['box'][:2]-origin
                        ax.plot([pred[0],det[0]],[pred[1],det[1]],color='green' if r.get('candidate_assigned_to_reference') else 'red',lw=2.2)
                        ax.annotate('f{} / ID{}\ncost {:.3f} / {:.1f}\ndet -> ID{} ({})'.format(focus,r['reference_track_id'],r.get('raw_cost',np.nan),r.get('cost_limit',np.nan),r.get('candidate_allocated_id'),r.get('candidate_allocation_kind')),pred,xytext=(7,10),textcoords='offset points',fontsize=8)
                        predicted_box=next(b for b in rec['predictions'] if int(b[14])==r['reference_track_id'])
                        for box_values,edge in [(predicted_box,color),(cand['box'],'#009e73')]:
                            box=NuscBox(box_values[:3],box_values[3:6],box_values[8:12],name='car')
                            ax.add_patch(Polygon(box.bottom_corners_-origin,fill=False,edgecolor=edge,lw=1,alpha=.7))
                        chosen=r.get('reference_selected_xy')
                        if chosen is not None and not r.get('candidate_assigned_to_reference'):
                            q=np.array(chosen)-origin;ax.plot([pred[0],q[0]],[pred[1],q[1]],c='purple',lw=2,label='Actual competing assignment')
            if detections:ax.scatter(*np.array(detections).T,marker='+',s=65,c='#009e73',label='GT-nearest detection proxy')
            ax.scatter(0,0,s=90,facecolors='none',edgecolors='black',lw=1.5)
            g=history[focus];gtbox=NuscBox(g['translation'],g['size'],g['rotation'],name='car')
            ax.add_patch(Polygon(gtbox.bottom_corners_-origin,fill=False,edgecolor='black',lw=1.4))
            ax.set(title=method+' | frame {}-{}'.format(start,end),xlabel='Global X - focus GT X (m)',ylabel='Global Y - focus GT Y (m)',aspect='equal')
            ax.grid(alpha=.2);ax.legend(fontsize=7,loc='best')
        same_bev_limits(axes)
        fig.suptitle(scene+' | GT '+gtid[:10]+' | green=proxy assigned, red=rejected/reassigned\nReference = previous GT-matched ID (unthresholded fallback); IDs can change after SWITCH')
        fig.tight_layout();fig.savefig(root/f'figures/{scene}_bev.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(4,1,figsize=(10,9),sharex=True)
        for method in METHODS:
            selected=[r for r in rows if r['method']==method and r['gt_instance']==gtid and start<=r['frame_idx']<=end]
            for ax,field,label in zip(axes,['prediction_xy_error_m','prediction_speed','prediction_yaw_rate','posterior_xy_error_m'],
                                      ['Pre-update XY error (m)','Signed speed (m/s)','Yaw rate (rad/s)','Posterior XY error (m)']):
                vals=[r for r in selected if field in r]
                ax.plot([r['frame_idx'] for r in vals],[r[field] for r in vals],'o-',ms=4,c=COLORS[method],label=method)
                if field=='prediction_xy_error_m':
                    changed=[r for r in selected if r.get('output_track_id')!=r.get('reference_track_id') and 'output_track_pre_xy_error_m' in r]
                    if changed:ax.scatter([r['frame_idx'] for r in changed],[r['output_track_pre_xy_error_m'] for r in changed],marker='D',facecolors='none',edgecolors=COLORS[method],s=65,label=method+' actual output ID pre-update')
                ax.set_ylabel(label);ax.grid(alpha=.2);ax.axvline(focus,color='gray',ls='--')
        representative=[r for r in rows if r['method']=='V1' and r['gt_instance']==gtid and start<=r['frame_idx']<=end]
        for ax,field in [(axes[1],'gt_past_speed'),(axes[2],'gt_past_yaw_rate')]:
            vals=[r for r in representative if field in r];ax.plot([r['frame_idx'] for r in vals],[r[field] for r in vals],c='black',ls=':',label='Raw GT causal secant')
        axes[0].legend();axes[1].legend();axes[2].legend();axes[-1].set_xlabel('Keyframe index (0-based)')
        fig.suptitle(scene+' | raw keyframe GT errors; no mid/official-interpolated GT in prediction errors')
        fig.tight_layout();fig.savefig(root/f'figures/{scene}_motion.png',dpi=160);plt.close(fig)


def draw_fp(root,scene,result):
    import matplotlib.pyplot as plt
    # Match common birth observation lineage, never equal numeric IDs across methods.
    lineage='28cce0b8fdb7437db096beb047179453:mix:2'
    tracks={}
    for m in METHODS:
        for rec in result['traces'][m]:
            for tid,v in rec.get('after',{}).items():
                if v['lineage']==lineage:tracks[m]=tid
    assert len(tracks)==2
    allrecords={m:[r for r in result['traces'][m] if r['is_keyframe'] and 1<=r['frame_idx']<=24] for m in METHODS}
    origin=np.asarray(next(r for r in allrecords['V1'] if r['frame_idx']==1)['car_posterior'][tracks['V1']]['state'][:2])
    fig,axes=plt.subplots(1,2,figsize=(12,5));fig2,ax2=plt.subplots(3,1,figsize=(10,8),sharex=True)
    for ax,m in zip(axes,METHODS):
        tid=tracks[m];rs=allrecords[m];pts=[];pred=[];official=[]
        for r in rs:
            if tid in r['car_prediction']:pred.append((r['frame_idx'],r['car_prediction'][tid]['state'][:2]-origin))
            b=next((b for b in r['output'] if int(b['tracking_id'])==tid),None)
            if b:pts.append((r['frame_idx'],np.asarray(b['translation'][:2])-origin))
        for values,label,style in [(pred,'Pre-update state','x--'),(pts,'Raw output','s-')]:
            if values:ax.plot(*np.array([v[1] for v in values]).T,style,c=COLORS[m],ms=4,label=label)
        fp=[f for f in result['fp'] if f['method']==m and f['birth_lineage']==lineage and f['frame_idx']<=24]
        if fp:
            ax.plot(*np.array([np.array(f['official_xy'])-origin for f in fp]).T,':',c='magenta',label='Official evaluated output\n(includes interpolation)')
        obs=[]
        for r in rs:
            for alloc in r.get('allocations',[]):
                if alloc['track_id']==tid:
                    key='mix_np_dets_3d' if alloc['stage']=='mix' else 'single_np_dets_3d'
                    obs.append(r['detections'][key][alloc['detection_index']][:2]-origin)
        if obs:ax.scatter(*np.asarray(obs).T,c='#009e73',marker='+',s=60,label='Actual assigned 3D detection')
        ax.set(title=m+' | same birth observation',xlabel='Global X offset (m)',ylabel='Global Y offset (m)',aspect='equal');ax.grid(alpha=.2);ax.legend(fontsize=6,loc='upper left')
        for j,field in enumerate(['nearest_raw_gt_xy_m','time_since_update']):
            valid=[f for f in fp if f[field] is not None];ax2[j].plot([f['frame_idx'] for f in valid],[f[field] for f in valid],'o-',ms=4,c=COLORS[m],label=m+' evaluated FP')
        valid=[(r['frame_idx'],r['car_prediction'][tid]['state'][6]) for r in rs if tid in r['car_prediction']]
        ax2[2].plot([v[0] for v in valid],[v[1] for v in valid],'o-',ms=4,c=COLORS[m],label=m+' pre-update speed')
    fig.suptitle(scene+' | FP-dominant birth lineage | no correct GT correspondence assigned')
    same_bev_limits(axes)
    fig.tight_layout();fig.savefig(root/f'figures/{scene}_bev.png',dpi=160);plt.close(fig)
    for ax,label in zip(ax2,['Distance to nearest raw Car GT (m)','Time since update (keyframes)','Signed speed (m/s)']):
        ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend(fontsize=7)
    ax2[-1].set_xlabel('Keyframe index (0-based)');fig2.suptitle('FP episode: nearest-GT distance is not prediction error for a known object')
    fig2.tight_layout();fig2.savefig(root/f'figures/{scene}_motion.png',dpi=160);plt.close(fig2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=DEFAULT_OUT)
    a=p.parse_args();analyze(a.output_dir)

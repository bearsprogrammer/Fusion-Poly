"""Per-track V1 tolerance replay/rollout using original association, correction and lifecycle.

Only Car prediction is replaced. Other classes execute original code. This runner
never changes original modules/config/results; official evaluation remains separate.
"""
import argparse
import copy
import io
import json
import multiprocessing as mp
from pathlib import Path
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
import yaml
# Preserve original import order.
from ctmot.proto.association_replay import tracker_module
from ctmot.stage4.common import load_pickle, sorted_output, compare_outputs
from ctmot.main.ct_motion import CTMotionPrediction
from ctmot.models import NeuralCTRVDynamics
from ctmot.solvers import RKF45
from ctmot.training.evaluate_tolerance import TOLERANCES, digest, numerical, distribution
from ctmot.training.reporting import write_json, write_csv


def model_from_checkpoint(path):
    c=torch.load(path,map_location='cpu',weights_only=True)
    model=NeuralCTRVDynamics(hidden_dim=c['hidden_dim']);model.load_state_dict(c['model_state_dict'])
    model.eval().requires_grad_(False)
    return model


def predictor(path,method,jacobian_method='autograd'):
    c=torch.load(path,map_location='cpu',weights_only=True)
    return CTMotionPrediction(model_from_checkpoint(path),RKF45(*TOLERANCES[method],c['config']['max_step_s']),jacobian_method)


class LearnedTracker(tracker_module.Tracker):
    def __init__(self,config,adapter,collect=False,original=False):
        super().__init__(config,None);self.adapter=adapter;self.original=original
        self.query_us=None;self.stamps={};self.collect=collect;self.snapshots=[];self.prediction_rows=[]
        self.counters=dict(car_predictions=0,key_predictions=0,mid_predictions=0,nfe=0,
                           accepted_steps=0,rejected_steps=0,nonfinite=0,negative_covariance=0,rhs_evaluations_total=0)
        self.association_log=[]
        self.health=dict(max_prediction_P_norm=0.,max_F_norm=0.,min_prediction_eigenvalue=None,
                         max_posterior_P_norm=0.,posterior_nonfinite=0,posterior_negative_covariance=0)

    def advance(self,data,timestamp_us):
        if data['is_first_frame']:self.stamps={}
        self.query_us=int(timestamp_us);self.tracking(data)
        if not self.original:
            for track in self.valid_tras.values():
                if track.class_label!=2:continue
                P=np.asarray(track.motion_management.P)
                if not np.isfinite(P).all():
                    self.health['posterior_nonfinite']+=1
                    raise RuntimeError('Nonfinite learned posterior covariance')
                self.health['max_posterior_P_norm']=max(self.health['max_posterior_P_norm'],float(np.linalg.norm(P)))
                self.health['posterior_negative_covariance']+=int(np.linalg.eigvalsh((P+P.T)/2).min() < -1e-8)
        # Births and corrections describe this event time. IDs can never reset mid-scene.
        self.stamps={tid:self.query_us for tid in self.valid_tras}

    def data_association(self):
        result=super().data_association()
        if self.collect:
            ids=list(self.valid_tras)
            rows=[]
            for key,detkey in [('m_asso_1','mix_np_dets_3d'),('m_asso_2','single_np_dets_3d')]:
                for di,ti in result[key].items():
                    tid=ids[ti]
                    if self.valid_tras[tid].class_label==2:
                        rows.append(dict(stage=key,track_id=tid,det_index=int(di),detection=self.det_infos[detkey][di].tolist()))
            self.association_log.append(dict(timestamp_us=self.query_us,frame_id=self.frame_id,
                is_key_frame=self.is_key_frame,matches=rows))
        return result

    def predict_car(self, tid, state, stamp):
        return self.adapter.predict(state, stamp, self.query_us, with_jacobian=True)

    def tras_predict(self):
        if self.original and not self.collect:
            return super().tras_predict()
        old=[]
        for tid,track in self.valid_tras.items():
            if track.class_label!=2:continue
            motion=track.motion_management
            state=np.asarray(motion.state).copy();P=np.asarray(motion.P).copy();Q=np.asarray(motion.Q).copy()
            if state.shape!=(9,1):raise ValueError('Expected Car CTRV9')
            stamp=self.stamps[tid]
            if self.query_us<=stamp:raise ValueError('Actual timestamps must increase')
            if self.collect:
                self.snapshots.append(dict(state=state[:,0],P=P,Q=Q,source_timestamp_us=stamp,
                    query_timestamp_us=self.query_us,track_id=tid,frame_id=self.frame_id,
                    is_key_frame=self.is_key_frame,has_update=self.frame_id-1 in motion.frame_objects and
                    motion.frame_objects[self.frame_id-1].update_state is not None))
            if self.original:continue
            info=self.predict_car(tid,state,stamp)
            F=np.asarray(info['transition_jacobian']);mean=np.asarray(info['state'])
            pm=F@P@F.T+Q if self.is_key_frame else P.copy()
            if not np.isfinite(pm).all() or not np.isfinite(mean).all():raise RuntimeError('Nonfinite learned prediction')
            eig=float(np.linalg.eigvalsh((pm+pm.T)/2).min())
            self.health['max_prediction_P_norm']=max(self.health['max_prediction_P_norm'],float(np.linalg.norm(pm)))
            self.health['max_F_norm']=max(self.health['max_F_norm'],float(np.linalg.norm(F)))
            previous_eig=self.health['min_prediction_eigenvalue']
            self.health['min_prediction_eigenvalue']=eig if previous_eig is None else min(eig,previous_eig)
            self.counters['negative_covariance']+=int(eig < -1e-8)
            self.counters['car_predictions']+=1;self.counters['key_predictions' if self.is_key_frame else 'mid_predictions']+=1
            self.counters['nfe']+=info['solver']['nfev'];self.counters['accepted_steps']+=info['solver']['accepted_steps'];self.counters['rejected_steps']+=info['solver']['rejected_steps']
            self.counters['rhs_evaluations_total']+=info['rhs_evaluations_total']
            # Temporary instance method only. Original trajectory continues its usual
            # life/geometry/score prediction around this motion.predict call.
            def replacement(timestamp,is_key_frame,m=motion,pred=info):
                m.F=pred['transition_jacobian'].copy();m.state=pred['state'].copy()
                if is_key_frame:m.P=m.F*m.P*m.F.T+m.Q
                m.addFrameObject(timestamp,dict(inner_state=m.state.copy(),exter_state=m.getOutputInfo(m.state),
                                               cov_mat=m.P[:2,:2].copy()),'predict')
            old.append((motion,motion.predict));motion.predict=replacement
        try:
            super().tras_predict()
        finally:
            for motion,method in old:
                del motion.predict  # Restore class method; no global patch.


def timing_path(output,label):
    path=Path(output)/'timing'/label;path.mkdir(parents=True,exist_ok=True)
    tracker_module.TIME_COST_ROOT=str(path)+'/'


def scene_job(checkpoint,cache_dir,config_path,output,method,scene,collect=False,jacobian_method='autograd'):
    torch.set_num_threads(1)
    cached=load_pickle(Path(cache_dir)/(scene+'.pkl'))
    config=yaml.safe_load(Path(config_path).read_text());timing_path(output,method+'_'+scene)
    tracker=LearnedTracker(config,None if method=='B0' else predictor(checkpoint,method,jacobian_method),collect=collect,original=method=='B0')
    results={};seconds=0.;started=time.perf_counter()
    for step in cached['steps']:
        data=copy.deepcopy(step['data']);t=time.perf_counter();tracker.advance(data,step['timestamp_us']);seconds+=time.perf_counter()-t
        if data['is_key_frame']:results[data['sample_token']]=sorted_output(data)
    runtime=dict(tracking_seconds=seconds,scene_wall_seconds=time.perf_counter()-started,steps=len(cached['steps']),
                 keyframes=len(results),counters=tracker.counters,jacobian_method=jacobian_method,health=tracker.health)
    dest=Path(output)/'scenes'/method;dest.mkdir(parents=True,exist_ok=True)
    write_json(dest/(scene+'.json'),dict(results=results,runtime=runtime))
    if collect:
        import pickle
        with (dest/(scene+'_posterior.pkl')).open('wb') as stream:pickle.dump(tracker.snapshots,stream,protocol=4)
        write_json(dest/(scene+'_associations.json'),tracker.association_log)
    return scene,method,runtime


def replay(checkpoint,cache_dir,config_path,output,scenes):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);rows=[]
    for scene in scenes:
        scene_job(checkpoint,cache_dir,config_path,output,'B0',scene,True)
        snapshots=load_pickle(output/'scenes'/'B0'/(scene+'_posterior.pkl'))
        # Causal actual tracker states sampled uniformly in ordered stream, key/mid separate.
        chosen=[]
        for is_key in [True,False]:
            candidates=[s for s in snapshots if s['is_key_frame']==is_key]
            if candidates:
                ix=np.unique(np.linspace(0,len(candidates)-1,min(64,len(candidates)),dtype=int))
                chosen.extend(candidates[i] for i in ix)
        arrays={};reference=None
        for method in ['T0','T2','T3']:
            adapter=predictor(checkpoint,method);means=[];Fs=[];Ps=[];nfes=[];covrows=[]
            for s in chosen:
                info=adapter.predict(s['state'][:,None],s['source_timestamp_us'],s['query_timestamp_us'],True)
                F=np.asarray(info['transition_jacobian']);P=F@s['P']@F.T+s['Q'] if s['is_key_frame'] else s['P'].copy();means.append(np.asarray(info['state'])[:,0]);Fs.append(F);Ps.append(P);nfes.append(info['solver']['nfev'])
            means,Fs,Ps=np.array(means),np.array(Fs),np.array(Ps)
            if method=='T0':reference=(means.copy(),Fs.copy(),Ps.copy())
            dF=Fs-reference[1];dP=Ps-reference[2];frel=np.linalg.norm(dF,axis=(1,2))/np.linalg.norm(reference[1],axis=(1,2));prel=np.linalg.norm(dP,axis=(1,2))/np.linalg.norm(reference[2],axis=(1,2))
            row=dict(scene=scene,method=method,count=len(chosen),
                numerical=numerical(means,reference[0]),F_relative_frobenius=distribution(frel),
                P_relative_frobenius=distribution(prel),F_max_abs=float(abs(dF).max()),P_max_abs=float(abs(dP).max()),
                symmetry_max=float(abs(Ps-Ps.transpose(0,2,1)).max()),min_eigenvalue=float(np.linalg.eigvalsh((Ps+Ps.transpose(0,2,1))/2).min()),
                nonfinite_count=int((~np.isfinite(Ps)).sum()+(~np.isfinite(Fs)).sum()),nfe=distribution(nfes))
            rows.append(row);arrays[method+'_mean']=means;arrays[method+'_F']=Fs;arrays[method+'_Pminus']=Ps
        arrays.update(states=np.array([s['state'] for s in chosen]),P=np.array([s['P'] for s in chosen]),Q=np.array([s['Q'] for s in chosen]),
                      source_timestamp_us=np.array([s['source_timestamp_us'] for s in chosen]),query_timestamp_us=np.array([s['query_timestamp_us'] for s in chosen]),
                      track_ids=np.array([s['track_id'] for s in chosen]),frame_ids=np.array([s['frame_id'] for s in chosen]),is_key_frame=np.array([s['is_key_frame'] for s in chosen]))
        np.savez_compressed(output/(scene+'_posterior_replay.npz'),**arrays)
        write_json(output/'replay.json',rows);print('REPLAY',scene,flush=True)
    return rows


def full(checkpoint,cache_dir,config_path,output,workers,scenes,methods,jacobian_method='autograd'):
    from nuscenes.utils.splits import create_splits_scenes
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest_path=output/'manifest.json'
    sourcehash=digest(checkpoint);confighash=digest(config_path)
    prediction_hashes={p:digest(p) for p in ['ctmot/main/ct_motion.py','ctmot/models/dynamics.py','ctmot/solvers/rkf45.py']}
    cached_manifest=json.loads((Path(cache_dir)/'manifest.json').read_text())
    if confighash != cached_manifest['input_hashes']['tracker_config']:raise ValueError('Cached tracker config differs')
    for scene in scenes:
        if digest(Path(cache_dir)/(scene+'.pkl'))!=cached_manifest['scenes'][scene]['cache_sha256']:
            raise ValueError('Cached scene hash mismatch: '+scene)
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text())
        if previous['checkpoint_sha256']!=sourcehash or previous['tracker_config_sha256']!=confighash:raise ValueError('Run manifest mismatch')
        if previous.get('jacobian_method','autograd')!=jacobian_method:raise ValueError('Jacobian method mismatch; use a separate output directory')
        if 'prediction_source_sha256' in previous and previous['prediction_source_sha256']!=prediction_hashes:
            raise ValueError('Prediction source changed; use a separate output directory')
    else:
        (output/'checkpoint_snapshot.pt').write_bytes(Path(checkpoint).read_bytes())
        write_json(manifest_path,dict(checkpoint_sha256=sourcehash,tracker_config_sha256=confighash,checkpoint=str(checkpoint),
            cache=str(cache_dir),methods=methods,class_scope='Car only; other classes original',precision='float64',device='cpu',
            integration='per-track CTMotionPrediction, actual dt; '+jacobian_method+' flow Jacobian',
            jacobian_method=jacobian_method,prediction_source_sha256=prediction_hashes,
            covariance='existing CT policy: FPF.T+Q key only; mid unchanged, no accumulated mid Jacobian',
            workers=workers,torch_threads_per_process=1,source_sha256=digest(__file__),
            original_source_sha256={str(p):digest(p) for d in ['tracking','motion_module','dataloader','pre_processing','geometry','utils'] for p in Path(d).rglob('*.py')},
            checkpoint_epoch=torch.load(checkpoint,map_location='cpu',weights_only=True)['epoch'],
            input_hashes=cached_manifest['input_hashes']))
    started=time.perf_counter();jobs={};failures=[]
    write_json(output/'rollout_status.json',dict(status='running',scenes=len(scenes),methods=methods))
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork')) as pool:
        for method in methods:
            for scene in scenes:
                path=output/'scenes'/method/(scene+'.json')
                if path.exists():continue
                job=pool.submit(scene_job,output/'checkpoint_snapshot.pt',cache_dir,config_path,output,method,scene,False,jacobian_method)
                jobs[job]=(method,scene)
        for future in as_completed(jobs):
            try:
                scene,method,runtime=future.result()
                print('ROLLOUT',method,scene,round(runtime['tracking_seconds'],2),runtime['counters']['car_predictions'],flush=True)
            except Exception as error:
                method,scene=jobs[future]
                failures.append(dict(method=method,scene=scene,exception=repr(error),traceback=traceback.format_exc()))
                write_json(output/'rollout_failures.json',failures)
                print('ROLLOUT FAILED',method,scene,repr(error),flush=True)
    complete=[method for method in methods if all((output/'scenes'/method/(scene+'.json')).exists() for scene in scenes)]
    aggregate(output,scenes,complete)
    write_json(output/'rollout_status.json',dict(status='failed' if failures else 'complete',scenes=len(scenes),
        methods=methods,complete_methods=complete,failures=failures,wall_seconds=time.perf_counter()-started))
    if failures:
        raise RuntimeError('Tracking failed for {} scene/variant jobs; see rollout_status.json. Completed scenes were preserved.'.format(len(failures)))


def aggregate(output,scenes,methods):
    output=Path(output)
    for method in methods:
        results={};runtimes=[]
        for scene in scenes:
            a=json.loads((output/'scenes'/method/(scene+'.json')).read_text());results.update(a['results']);runtimes.append(a['runtime'])
        seconds=sum(r['tracking_seconds'] for r in runtimes);steps=sum(r['steps'] for r in runtimes)
        dest=output/'runs'/'full'/method;dest.mkdir(parents=True,exist_ok=True)
        health={}
        for key in runtimes[0].get('health',{}):
            values=[r['health'][key] for r in runtimes if r.get('health',{}).get(key) is not None]
            health[key]=(min(values) if key.startswith('min_') else max(values) if key.startswith('max_') else sum(values)) if values else None
        write_json(dest/'results.json',dict(results=results,meta=dict(use_camera=True,use_lidar=True,use_radar=False,use_map=False,use_external=False)))
        write_json(dest/'runtime.json',dict(scenes=len(scenes),keyframes=len(results),steps=steps,tracking_seconds=seconds,
            keyframe_fps=len(results)/seconds,event_fps=steps/seconds,
            counters={k:sum(r['counters'].get(k,0) for r in runtimes) for k in runtimes[0]['counters']},
            jacobian_method=runtimes[0].get('jacobian_method','autograd'),
            health=health,
            note='Sum scene worker wall time; includes mean+Jacobian, association/correction and original timing I/O; excludes cache load/preprocessing. Autograd: nfe counts mean only (two forwards). Variational: nfe counts the single joint state/F solve. rhs_evaluations_total counts all RHS calls when available.' ))



if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--cache-dir',type=Path,default=Path('ctmot/proto/outputs/stage4/inputs'))
    p.add_argument('--tracker-config',type=Path,default=Path('Fusion_Poly_EXP/eval_results/nusc_config_high/config.yaml'))
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--workers',type=int,default=6)
    p.add_argument('--mode',choices=['replay','full'],default='replay');p.add_argument('--scenes',nargs='+')
    p.add_argument('--methods',nargs='+',choices=['T0','T2','T3','B0'],default=['T0','T2','T3'])
    p.add_argument('--jacobian-method',choices=['autograd','variational'],default='autograd')
    a=p.parse_args()
    from nuscenes.utils.splits import create_splits_scenes
    scenes=a.scenes or (['scene-1072','scene-0099','scene-0101','scene-0915','scene-0969','scene-1062'] if a.mode=='replay' else sorted(create_splits_scenes()['val']))
    if not set(scenes)<=set(create_splits_scenes()['val']):raise ValueError('Val scenes only')
    if a.mode=='replay':
        if a.jacobian_method!='autograd':p.error('Variational validation uses --mode full (optionally --scenes)')
        replay(a.checkpoint,a.cache_dir,a.tracker_config,a.output_dir,scenes)
    else:full(a.checkpoint,a.cache_dir,a.tracker_config,a.output_dir,a.workers,scenes,a.methods,a.jacobian_method)


def critical_flow_check(checkpoint, critical_state_path, output):
    """Independent diagnostic only: finite differences and augmented variational flow.

    Does not replace the tracker predictor. Input NPZ is a captured actual state.
    """
    from ctmot.training.evaluate_tolerance import differences
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    z=np.load(critical_state_path);state=z['state'];t0,tq=int(z['start']),int(z['end'])
    rows=[]
    for method in ['T0','T2','T3']:
        ad=predictor(checkpoint,method);info=ad.predict(state,t0,tq,True);F=np.asarray(info['transition_jacobian'])
        row=dict(method=method,F=F.tolist(),F_norm=float(np.linalg.norm(F)),solver=info['solver'],finite_difference=[])
        for eps in [1e-4,1e-6,1e-8]:
            fd=np.empty((9,9))
            for j in range(9):
                xp,xm=state.copy(),state.copy();xp[j,0]+=eps;xm[j,0]-=eps
                yp=np.asarray(ad.predict(xp,t0,tq)['state'])[:,0];ym=np.asarray(ad.predict(xm,t0,tq)['state'])[:,0]
                fd[:,j]=differences(yp[None],ym[None])[0]/(2*eps)
            row['finite_difference'].append(dict(epsilon=eps,F_norm=float(np.linalg.norm(fd)),F=fd.tolist(),
                relative_difference=float(np.linalg.norm(F-fd)/np.linalg.norm(fd))))
        rows.append(row)
    ad=predictor(checkpoint,'T0');model=ad.dynamics;x=torch.tensor(state[:,0]);origin=x[:3].clone()
    local=torch.cat([torch.zeros_like(origin),x[3:]])
    def state_jac(value):
        speed,yaw=value[6],value[7];h=torch.tanh(model.hidden(value[[6,8]]))
        J2=(model.output.weight*(1-h*h))@model.hidden.weight;J=torch.zeros((9,9),dtype=torch.float64)
        J[0,6]=torch.cos(yaw);J[0,7]=-speed*torch.sin(yaw);J[1,6]=torch.sin(yaw);J[1,7]=speed*torch.cos(yaw);J[7,8]=1
        J[6,6]=J2[0,0];J[6,8]=J2[0,1];J[8,6]=J2[1,0];J[8,8]=J2[1,1]
        return J
    jacauto=torch.autograd.functional.jacobian(lambda v:model(0,v),local)
    np.testing.assert_allclose(state_jac(local).detach(),jacauto.detach(),atol=1e-13)
    def augmented(t,value):
        y,F=value[:9],value[9:].reshape(9,9)
        return torch.cat([model(t,y),(state_jac(y)@F).flatten()])
    initial=torch.cat([local,torch.eye(9,dtype=torch.float64).flatten()]);references=[]
    with torch.no_grad():
        for rtol,atol in [(1e-7,1e-9),(1e-9,1e-11)]:
            value,stats=RKF45(rtol,atol,.05).integrate(augmented,initial,(tq-t0)*1e-6)
            F=value[9:].reshape(9,9).numpy();mean=value[:9].clone();mean[:3]+=origin
            references.append(dict(rtol=rtol,atol=atol,F=F.tolist(),F_norm=float(np.linalg.norm(F)),state=mean.tolist(),solver=stats))
    write_json(output/'critical_flow_reproduced.json',dict(original_adapter=rows,augmented_reference=references,
               policy='Diagnostic only: integrates dF/dt=J_f F with adaptive error including F; no production/tracker changes',
               initial_state_sha256=digest(critical_state_path),checkpoint_sha256=digest(checkpoint)))
    return rows,references

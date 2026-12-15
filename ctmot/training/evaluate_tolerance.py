"""Frozen-checkpoint RKF45 sensitivity evaluation; never trains or edits tracker defaults."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch
import yaml

from ctmot.models import NeuralCTRVDynamics
from ctmot.solvers import RKF45
from ctmot.main.ct_motion import CTMotionPrediction
from ctmot.training.train import load_pairs, predict_batch, physical_ctrv
from ctmot.training.reporting import Diagnostics, write_json, write_csv

TOLERANCES = {f'T{i}': (10.**(-7+i), 10.**(-9+i)) for i in range(5)}
BINS = [(0., .5, '0-0.5'), (.5, 2., '0.5-2'), (2., 5., '2-5'),
        (5., 15., '5-15'), (15., np.inf, '15+')]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def differences(prediction, reference):
    error = prediction - reference
    error[:, 7] = np.arctan2(np.sin(error[:, 7]), np.cos(error[:, 7]))
    return error


def distribution(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return dict(mean=None, median=None, rmse=None, p95=None, max=None)
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                rmse=float(np.sqrt(np.mean(values**2))),
                p95=float(np.quantile(values, .95)), max=float(values.max()))


def numerical(prediction, reference):
    e = differences(prediction, reference)
    return {name: distribution(value) for name, value in [
        ('xy_m', np.linalg.norm(e[:, :2], axis=1)), ('speed_m_s', np.abs(e[:, 6])),
        ('yaw_rad', np.abs(e[:, 7])), ('yaw_rate_rad_s', np.abs(e[:, 8]))]}


def accuracy(prediction, target, speed, scales):
    e = differences(prediction, target)
    d = Diagnostics(scales)
    d.add(e, speed, dict(nfev=0, accepted_steps=0, rejected_steps=0))
    result = d.finish()
    result.pop('solver'); result.pop('gradient'); result.pop('speed_bins')
    xy = np.linalg.norm(e[:, :2], axis=1)
    result.update(xy_error_p95_m=float(np.quantile(xy, .95)), xy_error_max_m=float(xy.max()))
    return result


def efficiency(rows):
    accepted = sum(r['accepted_steps'] for r in rows)
    rejected = sum(r['rejected_steps'] for r in rows)
    seconds = sum(r['seconds'] for r in rows)
    return dict(nfe=distribution([r['nfev'] for r in rows]), accepted_steps=accepted,
                rejected_steps=rejected, rejection_ratio=rejected/max(1, accepted+rejected),
                inference_seconds=seconds, batch_mean_seconds=seconds/len(rows),
                throughput_pairs_s=sum(r['count'] for r in rows)/seconds,
                solver_failures=0, nan_count=0, inf_count=0)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def evaluate(model, solver, initial, durations, batches, label):
    """Preloaded inputs; synchronized forward wall time excludes metrics and file I/O."""
    pred = np.empty(tuple(initial.shape), dtype=np.float64)
    rows = []
    with torch.no_grad():
        warm = torch.as_tensor(batches[0], device=initial.device)
        for _ in range(3):
            predict_batch(model, solver, initial[warm], durations[warm])
        sync(initial.device)
        for b, idx in enumerate(batches):
            ix = torch.as_tensor(idx, device=initial.device)
            x, dt = initial[ix], durations[ix]
            sync(initial.device)
            started = time.perf_counter()
            y, stats = predict_batch(model, solver, x, dt, return_stats=True)
            sync(initial.device)
            seconds = time.perf_counter() - started
            values = y.cpu().numpy()
            if not np.isfinite(values).all():
                raise RuntimeError('Non-finite prediction: ' + label)
            pred[idx] = values
            rows.append(dict(batch=b, count=len(idx), seconds=seconds, **stats))
            if (b+1) % 250 == 0:
                print(f'{label}: {b+1}/{len(batches)} batches', flush=True)
    return pred, rows


def stratified_indices(speed, per_bin):
    rng = np.random.default_rng(42)
    result = []
    for lo, hi, _ in BINS:
        pool = np.flatnonzero((speed >= lo) & (speed < hi))
        result.extend(sorted(rng.choice(pool, min(per_bin, len(pool)), replace=False).tolist()))
    return np.array(result, dtype=np.int64)


def ekf_check(output, model, pairs, indices, config_path, max_step):
    # Existing tracker adapter, one object at a time. These are GT initial states,
    # not posterior states. P is original Car initialization, plus a fixed SPD stress case.
    import pre_processing  # Original module import order.
    from motion_module.motion_model import CTRV
    cfg = yaml.safe_load(config_path.read_text())
    original = CTRV(cfg['basic']['has_velo'], cfg['geometry_model']['use'][2],
                    cfg['motion_model']['noise_est'][2], cfg['basic']['LiDAR_interval'])
    P = np.asarray(original.getInitCovP(2)); Q = np.asarray(original.getProcessNoiseQ(2))
    if P.shape != (9, 9):
        raise ValueError('EKF check requires original CTRV9 covariance')
    rng = np.random.default_rng(42); a = rng.normal(size=(9, 9)); r = a @ a.T + np.eye(9)
    r /= np.sqrt(np.outer(np.diag(r), np.diag(r)))
    ps = dict(car_init=P, correlated_stress=np.sqrt(np.diag(P))[:, None]*r*np.sqrt(np.diag(P))[None, :])
    results, arrays, refs = [], {}, {}
    for name, (rtol, atol) in TOLERANCES.items():
        adapter = CTMotionPrediction(model, RKF45(rtol, atol, max_step))
        fs, ys, nfes, acc, rej = [], [], [], [], []
        for idx in indices:
            info = adapter.predict(pairs.initial[idx, :, None], int(pairs.timestamps_us[idx]),
                                   int(pairs.query_timestamps_us[idx]), with_jacobian=True)
            fs.append(np.asarray(info['transition_jacobian'])); ys.append(np.asarray(info['state'])[:, 0])
            nfes.append(info['solver']['nfev']);acc.append(info['solver']['accepted_steps']);rej.append(info['solver']['rejected_steps'])
        fs, ys = np.array(fs), np.array(ys)
        if name == 'T0':
            refs['F'], refs['state'] = fs.copy(), ys.copy()
        arrays[name+'_F'], arrays[name+'_state'] = fs, ys
        for p_name, covariance in ps.items():
            pm = fs @ covariance @ fs.transpose(0, 2, 1) + Q
            if name == 'T0':
                refs[p_name] = pm.copy()
            fdiff, pdiff = fs-refs['F'], pm-refs[p_name]
            row = dict(method=name, covariance=p_name, count=len(indices),
                       f_difference_frobenius=distribution(np.linalg.norm(fdiff, axis=(1, 2))),
                       f_relative_frobenius=distribution(np.linalg.norm(fdiff, axis=(1, 2))/np.linalg.norm(refs['F'], axis=(1, 2))),
                       f_max_abs=float(np.abs(fdiff).max()),
                       p_difference_frobenius=distribution(np.linalg.norm(pdiff, axis=(1, 2))),
                       p_relative_frobenius=distribution(np.linalg.norm(pdiff, axis=(1, 2))/np.linalg.norm(refs[p_name], axis=(1, 2))),
                       p_max_abs=float(np.abs(pdiff).max()),
                       symmetry_max_abs=float(np.abs(pm-pm.transpose(0, 2, 1)).max()),
                       min_eigenvalue=float(np.linalg.eigvalsh((pm+pm.transpose(0, 2, 1))/2).min()),
                       nonfinite_count=int((~np.isfinite(fs)).sum()+(~np.isfinite(pm)).sum()),
                       nfe_single_object=distribution(nfes), accepted_steps=sum(acc), rejected_steps=sum(rej),
                       numerical=numerical(ys, refs['state']))
            results.append(row); arrays[name+'_P_'+p_name] = pm
        print('EKF completed '+name, flush=True)
    # Independent central finite differences on one state from each speed band.
    finite_rows = []
    adapter = CTMotionPrediction(model, RKF45(*TOLERANCES['T0'], max_step))
    selected = [next(i for i, idx in enumerate(indices) if lo <= pairs.initial[idx, 6] < hi)
                for lo, hi, _ in BINS if any(lo <= pairs.initial[idx, 6] < hi for idx in indices)]
    for local_i in selected:
        idx = indices[local_i]; x = pairs.initial[idx].copy(); fd = np.empty((9, 9)); eps = 1e-4
        for j in range(9):
            xp, xm = x.copy(), x.copy(); xp[j] += eps; xm[j] -= eps
            yp = np.asarray(adapter.predict(xp[:, None], int(pairs.timestamps_us[idx]), int(pairs.query_timestamps_us[idx]))['state'])[:, 0]
            ym = np.asarray(adapter.predict(xm[:, None], int(pairs.timestamps_us[idx]), int(pairs.query_timestamps_us[idx]))['state'])[:, 0]
            fd[:, j] = differences(yp[None], ym[None])[0]/(2*eps)
        finite_rows.append(dict(source_row=int(idx), epsilon=eps,
                                max_abs=float(np.abs(fd-refs['F'][local_i]).max()),
                                relative_frobenius=float(np.linalg.norm(fd-refs['F'][local_i])/np.linalg.norm(refs['F'][local_i]))))
    np.savez_compressed(output/'ekf_arrays.npz', source_rows=indices, P=P, Q=Q,
                        P_correlated=ps['correlated_stress'], **arrays)
    write_json(output/'ekf.json', dict(results=results, finite_difference_T0=finite_rows,
               policy='GT initial states; Car init P/Q and correlated SPD stress P; not tracker posteriors. '
                      'Single-object existing CTMotionPrediction flow Jacobian; detached adaptive control, no yaw wrap derivative.'))
    write_csv(output/'ekf.csv', [{k: v for k, v in row.items() if not isinstance(v, dict)} |
              {key+'_'+stat: value for key in ['f_relative_frobenius','p_relative_frobenius','nfe_single_object']
               for stat, value in row[key].items()} for row in results])
    return results


def figures(output, mixed, homogeneous, predictions, pairs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(TOLERANCES); x = np.arange(5)
    def save(fig, name):
        fig.savefig(output/(name+'.png'), dpi=160); fig.savefig(output/(name+'.pdf')); plt.close(fig)
    for field, ylabel, filename in [('nfe','Mean NFE / mixed batch','tolerance_nfe'),
                                   ('time','Validation forward time (s), median of 3','tolerance_time'),
                                   ('rmse','GT prediction RMSE (m)','tolerance_rmse')]:
        fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
        if field == 'nfe': ax.plot(x, [mixed[n]['efficiency']['nfe']['mean'] for n in names], 'o-')
        if field == 'time': ax.plot(x, [mixed[n]['timing']['median_seconds'] for n in names], 'o-')
        if field == 'rmse':
            for key, label in [('xy_rmse_m','Overall'),('moving_car_xy_rmse_m','Moving'),('stationary_car_xy_rmse_m','Slow')]:
                ax.plot(x, [mixed[n]['accuracy'][key] for n in names], 'o-', label=label)
            ax.legend()
        ax.set(xticks=x, xticklabels=[f'{n}\nrtol={TOLERANCES[n][0]:.0e}' for n in names], ylabel=ylabel);ax.grid(alpha=.25)
        save(fig, filename)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for n in names:
        xx=mixed[n]['efficiency']['nfe']['mean'];yy=mixed[n]['accuracy']['moving_car_xy_rmse_m']
        ax.scatter(xx, yy);ax.annotate(n,(xx,yy),xytext=(5,5),textcoords='offset points')
    reference = mixed['T0']['accuracy']['moving_car_xy_rmse_m']
    ax.axhline(reference, color='gray', ls=':', label='T0')
    ax.axhline(reference*1.001, color='red', ls='--', label='T0 + 0.1% limit')
    ax.set(ylim=(reference*.9998, reference*1.0012), xlabel='Mean NFE / mixed batch',ylabel='Moving car XY RMSE (m)')
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    ax.legend();ax.grid(alpha=.25);save(fig,'tradeoff')
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for col, (mode, records) in enumerate([('mixed',mixed),('homogeneous',homogeneous)]):
        for n in names:
            rows=records[n]['speed_bins']
            axes[0,col].plot(range(5),[r['nfe_mean'] for r in rows],'o-',label=n)
            axes[1,col].plot(range(5),[r['xy_rmse_m'] for r in rows],'o-',label=n)
        axes[0,col].set_title(mode+(' (sample-weighted batch exposure)' if col==0 else ' (batch mean)'))
        for ax in axes[:,col]:ax.set_xticks(range(5),[b[2] for b in BINS]);ax.grid(alpha=.25)
        axes[0,col].set_ylabel('NFE (not per-object NFE)');axes[1,col].set(xlabel='Initial speed (m/s)',ylabel='XY RMSE (m)');axes[0,col].legend()
    save(fig,'speed_bins')
    fig, axes = plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    for n in names[1:]:
        e=differences(predictions[n],predictions['T0'])
        for ax, values, label in zip(axes.flat,[np.linalg.norm(e[:,:2],axis=1),abs(e[:,6]),abs(e[:,7]),abs(e[:,8])],
                                     ['XY difference (m)','Speed difference (m/s)','Wrapped yaw difference (rad)','Yaw-rate difference (rad/s)']):
            ax.plot(np.maximum(np.sort(values),1e-16),np.arange(1,len(values)+1)/len(values),label=n)
            ax.set(xscale='log',xlabel=label,ylabel='Empirical CDF');ax.grid(alpha=.25)
    axes.flat[0].legend();save(fig,'numerical_error_cdf')



def inspect_saved(output):
    """No full re-evaluation: inspect worst saved homogeneous errors and redraw figures."""
    output = Path(output)
    manifest = json.loads((output/'manifest.json').read_text())
    checkpoint = torch.load(output/'checkpoint_snapshot.pt', map_location='cpu', weights_only=True)
    pairs = load_pairs(Path(manifest.get('val_data', checkpoint['config']['val_data'])), 'val')
    mixed = json.loads((output/'mixed.json').read_text())
    homogeneous = json.loads((output/'homogeneous.json').read_text())
    predictions = {n: np.load(output/f'{n}_mixed_predictions.npz')['prediction'] for n in TOLERANCES}
    href = np.load(output/'T0_homogeneous_predictions.npz')['prediction']
    rows, worst = [], set()
    for n in TOLERANCES:
        y = np.load(output/f'{n}_homogeneous_predictions.npz')['prediction']
        rows.extend(dict(method=n, mode='homogeneous', field=f, **d) for f,d in numerical(y,href).items())
        if n != 'T0':
            e = differences(y, href)
            for values in [np.linalg.norm(e[:,:2],axis=1),abs(e[:,6]),abs(e[:,7]),abs(e[:,8])]:
                worst.add(int(np.argmax(values)))
    write_csv(output/'homogeneous_numerical.csv', rows)
    indices = np.array(sorted(worst), dtype=np.int64)
    extreme_dir = output/'ekf_extremes'
    extreme_dir.mkdir(exist_ok=True)
    write_json(extreme_dir/'selection.json', dict(policy='Union of maximum homogeneous-vs-T0 error rows, '
        'for every T1-T4 and XY/speed/yaw/yaw-rate; all variants use identical rows; additional stress test',
        rows=indices.tolist(), scenes=pairs.scene_names[indices].tolist()))
    model = NeuralCTRVDynamics(hidden_dim=checkpoint['hidden_dim']).to(manifest['device'])
    model.load_state_dict(checkpoint['model_state_dict']); model.eval(); model.requires_grad_(False)
    config_path = Path(manifest.get('tracker_config', 'config/nusc_config_high.yaml'))
    if digest(config_path) != manifest['source_hashes'][str(config_path)]:
        raise ValueError('Tracker config changed since full evaluation')
    ekf_check(extreme_dir, model, pairs, indices, config_path, manifest['max_step_s'])
    figures(output, mixed, homogeneous, predictions, pairs)
    write_json(output/'postprocessing.json', dict(source_sha256=digest(Path(__file__)),
        scope='Saved-result homogeneous numerical errors, worst-case single-object EKF, figure axis correction. '
              'No full validation rerun or weight update.', extreme_count=len(indices)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--val-data',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--tracker-config',type=Path,default=Path('config/nusc_config_high.yaml'))
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--ekf-per-bin',type=int,default=8)
    args=parser.parse_args();output=args.output_dir
    if output.exists() and any(output.iterdir()):parser.error('Output must be empty; never overwrite results')
    if args.ekf_per_bin < 1:parser.error('ekf-per-bin must be positive')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(42)
    raw=args.checkpoint.read_bytes();checkpoint=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    cfg=checkpoint['config'];pairs=load_pairs(args.val_data,'val');count=len(pairs.initial)
    if count != 70835 or cfg['val_count'] != count:raise ValueError('Requires full 70835 validation pairs')
    expected=cfg['input_sha256'].get(str(args.val_data.resolve()))
    if expected is None or digest(args.val_data)!=expected:raise ValueError('Validation data must match checkpoint hash')
    if cfg['dtype']!='float64' or cfg['batch_size']!=64:raise ValueError('Expected existing V1 float64/batch64 protocol')
    device=torch.device(args.device);model=NeuralCTRVDynamics(hidden_dim=checkpoint['hidden_dim']).to(device)
    model.load_state_dict(checkpoint['model_state_dict']);model.eval();model.requires_grad_(False)
    weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    batch_size=cfg['batch_size'];scales=np.asarray(cfg['loss_scales']);max_step=cfg['max_step_s']
    output.mkdir(parents=True,exist_ok=True);(output/'checkpoint_snapshot.pt').write_bytes(raw)
    manifest=dict(checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
                  epoch=checkpoint['epoch'],checkpoint_validation=checkpoint['validation'],
                  data_sha256=expected,val_data=str(args.val_data.resolve()),tracker_config=str(args.tracker_config),
                  count=count,batch_size=batch_size,precision='float64',device=str(device),
                  gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,torch_version=str(torch.__version__),
                  loss_scales=scales.tolist(),max_step_s=max_step,tolerances=TOLERANCES,
                  speed_bins=['0-0.5','0.5-2','2-5','5-15','15+'],moving_threshold=.5,
                  timing='3 warmup batches each pass; 3 mixed passes in forward/reverse/forward order; '
                  'synchronized wall forward time, preloaded GPU inputs, excludes metrics/copies to CPU and I/O; '
                  'Physical CTRV uses original CPU numpy implementation, no neural NFE',
                  command=shlex.join([sys.executable,'-m','ctmot.training.evaluate_tolerance',*sys.argv[1:]]),
                  source_hashes={str(p):digest(p) for p in [Path(__file__),Path('ctmot/training/train.py'),
                       Path('ctmot/solvers/rkf45.py'),Path('ctmot/models/dynamics.py'),args.tracker_config,
                       Path('ctmot/main/ct_motion.py'),Path('motion_module/motion_model.py'),Path('data/script/NUSC_CONSTANT.py')]})
    write_json(output/'manifest.json',manifest)
    write_json(output/'status.json',dict(status='running'))
    initial=torch.tensor(pairs.initial,device=device);dt=(pairs.query_timestamps_us-pairs.timestamps_us)*1e-6
    durations=torch.tensor(dt,device=device);speed=pairs.initial[:,6]
    batches=[np.arange(i,min(i+batch_size,count)) for i in range(0,count,batch_size)]
    predictions={};mixed={};homogeneous={};times={n:[] for n in TOLERANCES}
    try:
        # Physical original transition, same data order/batch size; CPU timing explicitly labeled.
        physical_ctrv(pairs.initial[:64],dt[:64]);ptimes=[]
        for _ in range(3):
            parts=[];elapsed=0.
            for idx in batches:
                started=time.perf_counter();part=physical_ctrv(pairs.initial[idx],dt[idx]);elapsed+=time.perf_counter()-started;parts.append(part)
            pp=np.concatenate(parts);ptimes.append(elapsed)
        physical=dict(accuracy=accuracy(pp,pairs.target,speed,scales),timing_seconds=ptimes,
                      median_seconds=float(np.median(ptimes)),device='CPU original numpy',neural_nfe=None)
        write_json(output/'physical.json',physical)
        for repeat, names in enumerate([list(TOLERANCES),list(reversed(TOLERANCES)),list(TOLERANCES)]):
            for name in names:
                solver=RKF45(*TOLERANCES[name],max_step)
                pred,rows=evaluate(model,solver,initial,durations,batches,f'mixed {name} repeat {repeat+1}')
                times[name].append(sum(r['seconds'] for r in rows));write_csv(output/f'{name}_mixed_batches_repeat{repeat+1}.csv',rows)
                if repeat == 0:
                    predictions[name]=pred
                    metrics=accuracy(pred,pairs.target,speed,scales)
                    if name=='T0':
                        for key in ['loss','xy_rmse_m','moving_car_xy_rmse_m','stationary_car_xy_rmse_m','speed_rmse_m_s','yaw_rmse_rad','yaw_rate_rmse_rad_s']:
                            if not np.isclose(metrics[key],checkpoint['validation'][key],rtol=1e-10,atol=1e-12):
                                raise RuntimeError('T0 checkpoint reproduction failed: '+key)
                        print('T0 checkpoint validation reproduced',flush=True)
                    exposure=np.empty(count)
                    for idx,row in zip(batches,rows):exposure[idx]=row['nfev']
                    bins=[]
                    for lo,hi,label in BINS:
                        mask=(speed>=lo)&(speed<hi)
                        bins.append(dict(bin=label,nfe_mean=float(exposure[mask].mean()),
                                         **accuracy(pred[mask],pairs.target[mask],speed[mask],scales)))
                    mixed[name]=dict(accuracy=metrics,efficiency=efficiency(rows),numerical=numerical(pred,predictions['T0']),speed_bins=bins)
                    np.savez_compressed(output/f'{name}_mixed_predictions.npz',prediction=pred)
                elif not np.array_equal(pred,predictions[name]):
                    raise RuntimeError('Deterministic repeat changed predictions: '+name)
                mixed[name]['timing']=dict(seconds=times[name],median_seconds=float(np.median(times[name])))
                write_json(output/'mixed.json',mixed)
                print(f'{name} mixed pass {repeat+1}: {times[name][-1]:.2f}s NFE={efficiency(rows)["nfe"]["mean"]:.2f}',flush=True)
        for name in TOLERANCES:
            solver=RKF45(*TOLERANCES[name],max_step);allpred=np.empty_like(pairs.initial);binrows=[]
            for lo,hi,label in BINS:
                indices=np.flatnonzero((speed>=lo)&(speed<hi));bs=[indices[i:i+batch_size] for i in range(0,len(indices),batch_size)]
                pred,rows=evaluate(model,solver,initial,durations,bs,'homogeneous '+name+' '+label)
                allpred[indices]=pred[indices];eff=efficiency(rows)
                binrows.append(dict(bin=label,nfe_mean=eff['nfe']['mean'],efficiency=eff,
                                    **accuracy(pred[indices],pairs.target[indices],speed[indices],scales)))
                write_csv(output/f'{name}_homogeneous_{label}_batches.csv',rows)
            homogeneous[name]=dict(speed_bins=binrows,accuracy=accuracy(allpred,pairs.target,speed,scales),
                                   numerical_vs_mixed_same_tolerance=numerical(allpred,predictions[name]))
            np.savez_compressed(output/f'{name}_homogeneous_predictions.npz',prediction=allpred)
            write_json(output/'homogeneous.json',homogeneous);print('Homogeneous completed '+name,flush=True)
        indices=stratified_indices(speed,args.ekf_per_bin)
        write_json(output/'ekf_subset.json',dict(seed=42,rows=indices.tolist(),per_bin=args.ekf_per_bin))
        ekf=ekf_check(output,model,pairs,indices,args.tracker_config,max_step)
        summary=[];numrows=[];binrows=[]
        summary.append(dict(method='Physical CTRV',**{k:v for k,v in physical['accuracy'].items() if not isinstance(v,dict)},
                            mean_nfe=None,inference_seconds=physical['median_seconds'],speedup=mixed['T0']['timing']['median_seconds']/physical['median_seconds']))
        for name,data in mixed.items():
            a=data['accuracy'];eff=data['efficiency'];seconds=data['timing']['median_seconds']
            row=dict(method=name,**{k:v for k,v in a.items() if not isinstance(v,dict)},
                     mean_nfe=eff['nfe']['mean'],median_nfe=eff['nfe']['median'],p95_nfe=eff['nfe']['p95'],max_nfe=eff['nfe']['max'],
                     accepted_steps=eff['accepted_steps'],rejected_steps=eff['rejected_steps'],rejection_ratio=eff['rejection_ratio'],
                     inference_seconds=seconds,batch_mean_seconds=seconds/len(batches),throughput_pairs_s=count/seconds,
                     speedup=mixed['T0']['timing']['median_seconds']/seconds,
                     nfe_reduction_percent=100*(1-eff['nfe']['mean']/mixed['T0']['efficiency']['nfe']['mean']),
                     solver_failures=0,nan_count=0,inf_count=0)
            for key in ['xy_rmse_m','moving_car_xy_rmse_m','stationary_car_xy_rmse_m','speed_rmse_m_s','yaw_rmse_rad','yaw_rate_rmse_rad_s']:
                row[key+'_increase_percent']=100*(a[key]/mixed['T0']['accuracy'][key]-1)
            row['xy_criteria_pass']=all(row[k+'_increase_percent']<=.1 for k in ['xy_rmse_m','moving_car_xy_rmse_m'])
            summary.append(row)
            numrows.extend(dict(method=name,field=f,**v) for f,v in data['numerical'].items())
            for mode,record in [('mixed',data),('homogeneous',homogeneous[name])]:
                for b in record['speed_bins']:
                    binrows.append(dict(method=name,mode=mode,**{k:v for k,v in b.items() if not isinstance(v,dict)}))
        write_csv(output/'comparison.csv',summary);write_json(output/'comparison.json',summary)
        write_csv(output/'numerical.csv',numrows);write_csv(output/'speed_bins.csv',binrows)
        figures(output,mixed,homogeneous,predictions,pairs)
        if any(not torch.equal(v.detach().cpu(),weights[k]) for k,v in model.state_dict().items()):raise RuntimeError('Weights changed')
        if digest(args.checkpoint)!=manifest['checkpoint_sha256']:raise RuntimeError('Source checkpoint changed externally during evaluation')
        inspect_saved(output)
        write_json(output/'status.json',dict(status='complete',weights_unchanged=True,source_checkpoint_unchanged=True,T0_reproduced=True))
    except Exception as exc:
        write_json(output/'status.json',dict(status='failed',error=repr(exc)))
        raise
    print('Completed '+str(output),flush=True)


if __name__=='__main__':
    main()

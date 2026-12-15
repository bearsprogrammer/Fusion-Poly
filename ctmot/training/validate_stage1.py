"""Controlled T0/T2 gradients and small-training validation; original trainer unchanged."""
import argparse
import copy
import io
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from ctmot.models import NeuralCTRVDynamics
from ctmot.solvers import RKF45
from ctmot.training.train import load_pairs, subset_pairs, predict_batch, residual, run_epoch
from ctmot.training.reporting import write_json, write_csv
from ctmot.training.evaluate_tolerance import digest, TOLERANCES, BINS, sync


def gradient_once(model, initial, target, dt, scales, solver):
    model.zero_grad(set_to_none=True)
    sync(initial.device); start=time.perf_counter()
    prediction,stats=predict_batch(model,solver,initial,dt,True)
    loss=((residual(prediction,target)/scales)**2).mean()
    sync(initial.device);forward=time.perf_counter()-start;start=time.perf_counter()
    loss.backward()
    sync(initial.device);backward=time.perf_counter()-start
    gradient=torch.cat([p.grad.detach().flatten() for p in model.parameters()]).cpu().numpy()
    return dict(loss=float(loss.detach()),gradient=gradient,forward_seconds=forward,
                backward_seconds=backward,**stats)


def gradient_comparison(reference, candidate):
    a,b=reference['gradient'],candidate['gradient'];den=np.linalg.norm(a)
    cosine=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))) if den*np.linalg.norm(b)>0 else None
    return dict(relative_l2=float(np.linalg.norm(b-a)/max(den,1e-30)),max_abs=float(abs(b-a).max()),
                reference_norm=float(den),candidate_norm=float(np.linalg.norm(b)),cosine=cosine,
                loss_abs_difference=abs(reference['loss']-candidate['loss']))


def run(output,checkpoint_path,train_path,val_path,device='cuda',epochs=20,initialization='scratch'):
    output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError('Output must be empty')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(42)
    device=torch.device(device);raw=Path(checkpoint_path).read_bytes();ckpt=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu')
    cfg=ckpt['config']
    for path in [train_path,val_path]:
        if digest(path)!=cfg['input_sha256'][str(Path(path).resolve())]:raise ValueError('Data hash differs')
    train,train_rows=subset_pairs(load_pairs(Path(train_path),'train'),4096,42)
    val,val_rows=subset_pairs(load_pairs(Path(val_path),'val'),2048,43)
    fullval=load_pairs(Path(val_path),'val')
    torch.manual_seed(42);scratch=NeuralCTRVDynamics(hidden_dim=ckpt['hidden_dim']);initial=copy.deepcopy(scratch.state_dict())
    output.mkdir(parents=True);(output/'checkpoint_snapshot.pt').write_bytes(raw)
    write_json(output/'config.json',dict(checkpoint=str(checkpoint_path),checkpoint_epoch=ckpt['epoch'],
        checkpoint_sha256=digest(output/'checkpoint_snapshot.pt'),train_rows=train_rows,val_rows=val_rows,
        train_count=len(train.initial),val_count=len(val.initial),epochs=epochs,initialization=initialization,batch_size=64,seed=42,
        loss_scales=cfg['loss_scales'],optimizer='Adam',lr=cfg['lr'],gradient_clip_norm=10.,dtype='float64',
        device=str(device),timing='3 warmups and 3 measured repeats, CUDA synchronized; forward includes loss, backward excludes gradient extraction/clip/step',
        source_sha256={str(p):digest(p) for p in [Path(__file__),Path('ctmot/models/dynamics.py'),Path('ctmot/solvers/rkf45.py'),Path('ctmot/training/train.py')]}))
    scales=torch.tensor(cfg['loss_scales'],dtype=torch.float64,device=device)
    rng=np.random.default_rng(42);batches={'mixed':np.sort(rng.choice(len(fullval.initial),64,False))}
    speed=fullval.initial[:,6]
    for lo,hi,name in BINS:
        pool=np.flatnonzero((speed>=lo)&(speed<hi));batches[name]=np.sort(rng.choice(pool,min(64,len(pool)),False))
    gradient_rows=[];arrays={};finite_rows=[]
    for state,weights in [('scratch',initial),('learned_epoch36',ckpt['model_state_dict'])]:
        for batch,idx in batches.items():
            x=torch.tensor(fullval.initial[idx],device=device);y=torch.tensor(fullval.target[idx],device=device)
            dt=torch.tensor((fullval.query_timestamps_us[idx]-fullval.timestamps_us[idx])*1e-6,device=device)
            refs={}
            for name in ['T0','T2']:
                model=NeuralCTRVDynamics(hidden_dim=ckpt['hidden_dim']).to(device);model.load_state_dict(weights)
                solver=RKF45(*TOLERANCES[name],cfg['max_step_s'])
                for _ in range(3):gradient_once(model,x,y,dt,scales,solver)
                runs=[gradient_once(model,x,y,dt,scales,solver) for _ in range(3)]
                for v in runs[1:]:np.testing.assert_array_equal(v['gradient'],runs[0]['gradient'])
                r=runs[0];refs[name]=r;arrays[state+'_'+batch+'_'+name]=r['gradient']
                row=dict(state=state,batch=batch,method=name,count=len(idx),source_rows=idx.tolist(),loss=r['loss'],
                    nfe=r['nfev'],accepted_steps=r['accepted_steps'],rejected_steps=r['rejected_steps'],
                    forward_seconds=float(np.median([a['forward_seconds'] for a in runs])),
                    backward_seconds=float(np.median([a['backward_seconds'] for a in runs])),
                    **gradient_comparison(refs['T0'],r))
                gradient_rows.append(row)
                if name=='T0' and batch=='mixed':
                    # Independent central finite differences of four largest-gradient parameters.
                    flat=torch.cat([p.detach().flatten() for p in model.parameters()]);chosen=np.argsort(abs(r['gradient']))[-4:]
                    for j in chosen:
                        losses=[];eps=1e-5
                        for sign in [1,-1]:
                            values=flat.clone();values[int(j)]+=sign*eps;offset=0
                            with torch.no_grad():
                                for param in model.parameters():
                                    param.copy_(values[offset:offset+param.numel()].reshape(param.shape));offset+=param.numel()
                                pred=predict_batch(model,solver,x,dt);loss=((residual(pred,y)/scales)**2).mean();losses.append(float(loss))
                        finite_rows.append(dict(state=state,flat_parameter=int(j),autograd=float(r['gradient'][j]),
                            central_difference=(losses[0]-losses[1])/(2*eps),epsilon=eps))
            print('GRADIENT',state,batch,'relative L2',gradient_rows[-1]['relative_l2'],flush=True)
    write_json(output/'gradients.json',gradient_rows);write_csv(output/'gradients.csv',gradient_rows)
    np.savez_compressed(output/'gradients.npz',**arrays)
    write_json(output/'finite_difference.json',finite_rows)
    history=[];final={};models={}
    # Run both variants from exact same initialization and per-epoch shuffle seed.
    for name in ['T0','T2']:
        model=NeuralCTRVDynamics(hidden_dim=ckpt['hidden_dim']).to(device);model.load_state_dict(initial if initialization=='scratch' else ckpt['model_state_dict'])
        optimizer=torch.optim.Adam(model.parameters(),lr=cfg['lr']);solver=RKF45(*TOLERANCES[name],cfg['max_step_s'])
        generator=torch.Generator().manual_seed(42);models[name]=model
        baseline=run_epoch(model,solver,val,64,scales)
        final[name]=dict(initial=baseline,epochs=[])
        for epoch in range(1,epochs+1):
            tm=run_epoch(model,solver,train,64,scales,optimizer,generator)
            vm=run_epoch(model,solver,val,64,scales)
            final[name]['epochs'].append(dict(epoch=epoch,train=tm,validation=vm))
            params=np.concatenate([p.detach().cpu().numpy().ravel() for p in model.parameters()])
            arrays[name+'_epoch'+str(epoch)]=params
            row=dict(method=name,epoch=epoch,train_loss=tm['loss'],val_loss=vm['loss'],xy_rmse_m=vm['xy_rmse_m'],
                moving_xy_rmse_m=vm['moving_car_xy_rmse_m'],slow_xy_rmse_m=vm['stationary_car_xy_rmse_m'],
                train_seconds=tm['seconds'],val_seconds=vm['seconds'],train_nfe=tm['solver']['forward_nfe_per_batch'],
                val_nfe=vm['solver']['forward_nfe_per_batch'],gradient_norm=tm['gradient']['preclip_norm_mean'])
            history.append(row);write_csv(output/'training.csv',history);write_json(output/'training.json',final)
            torch.save(dict(epoch=epoch,model_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                           optimizer_state_dict=optimizer.state_dict(),variant=name,validation=vm),output/(name+'_last.pt'))
            print('TRAIN',name,epoch,row,flush=True)
    distances=[]
    for epoch in range(1,epochs+1):
        a,b=arrays['T0_epoch'+str(epoch)],arrays['T2_epoch'+str(epoch)]
        distances.append(dict(epoch=epoch,parameter_relative_l2=float(np.linalg.norm(b-a)/np.linalg.norm(a)),
                              parameter_max_abs=float(abs(b-a).max())))
    write_csv(output/'parameter_divergence.csv',distances);np.savez_compressed(output/'gradients_and_parameters.npz',**arrays)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for ax,(key,label) in zip(axes.flat,[('train_loss','Train loss'),('val_loss','Validation loss'),('xy_rmse_m','Validation XY RMSE (m)'),
                                      ('moving_xy_rmse_m','Moving XY RMSE (m)'),('train_seconds','Train epoch time (s)'),('train_nfe','Train mean NFE / batch')]):
        for n in ['T0','T2']:
            rows=[r for r in history if r['method']==n];ax.plot([r['epoch'] for r in rows],[r[key] for r in rows],label=n)
        ax.set(xlabel='Epoch',ylabel=label);ax.grid(alpha=.25)
    axes.flat[0].legend();fig.savefig(output/'training_comparison.png',dpi=160);fig.savefig(output/'training_comparison.pdf');plt.close(fig)
    if digest(checkpoint_path)!=digest(output/'checkpoint_snapshot.pt'):raise RuntimeError('Source checkpoint changed')
    write_json(output/'status.json',dict(status='complete',checkpoint_unchanged=True,full_training=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--train-data',type=Path,required=True)
    p.add_argument('--val-data',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--initialization',choices=['scratch','checkpoint'],default='scratch')
    a=p.parse_args();run(a.output_dir,a.checkpoint,a.train_data,a.val_data,a.device,a.epochs,a.initialization)

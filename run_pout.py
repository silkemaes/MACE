'''
Non-interactive MACE training with p_out (Phantom data), for SLURM clusters.
Script version of routine_pout.ipynb: autoencoder (ae) -> latent ODE with frozen AE (ode) -> joint (joint).

Run from anywhere; the script moves to the repo root (data paths use Path.cwd()).

    python -u run_pout.py --input pout_phantom --stages ae,ode,joint
    python -u run_pout.py --init model/pout_tests/example_phantom --stages ode,joint

Example SLURM job (adapt partition/modules/environment to your cluster):

    #!/bin/bash
    #SBATCH --job-name=mace_pout
    #SBATCH --nodes=1
    #SBATCH --ntasks=1
    #SBATCH --cpus-per-task=8
    #SBATCH --mem=32G
    #SBATCH --time=24:00:00
    #SBATCH --output=logs/%x_%j.out
    cd "$SLURM_SUBMIT_DIR"
    python -u run_pout.py --init model/pout_tests/example_phantom --stages ode,joint

Outputs in model/<name>/: meta.json, run_args.json, nn/nn.pt (latest, overwritten every epoch),
nn/nn_<stage>.pt (end of each stage), losses/<stage>/{train,valid}/, figs/loss.png.

Notes
- Phantom time steps normalise to dt ~ 2.55e-6 (dt_max of minmax_1D.json is set for the CSE models), so the gradients of
  g (C, A, B) are ~1e-10, below Adam's default eps = 1e-8. Every optimiser over g therefore uses eps = --g-eps (1e-15),
  otherwise g does not train. With that, lr ~ 3 is right for g (stage ode converges in ~5 000 steps, < 1 epoch).
- Joint stage: an AE lr of 3e-4 (the CSE recipe) wrecks the pretrained AE + ODE (rollout window MSE x7-50 worse within
  ~100 steps, also with windows mixed across models). With AE lr <= 1e-5 nothing breaks, but no gain was measurable in
  500 steps either: the validation error is set by the AE's generalisation, not by the ODE.
- Most of the 'abs' training loss comes from the first window of every trace (the jump from the initial abundances),
  which the model does not learn; a flat-looking total loss does not mean nothing is learned.
- The data are parsed once and kept in memory (~2-3 GB for 40+9 Phantom traces); no DataLoader workers are used.
'''
import os
import sys
import json
import argparse
import datetime
from pathlib import Path
from time import time

## work from the repo root: imports are src.mace.*, data paths use Path.cwd()
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')                       ## no display on compute nodes; set before src.mace imports pyplot
import matplotlib.pyplot    as plt
import torch

import src.mace.dataset     as ds
import src.mace.train       as train
import src.mace.test        as test
import src.mace.load        as load
import src.mace.mace        as mace
import src.mace.loss        as loss
import src.mace.utils       as utils
from src.mace.meta          import Meta


## joint-stage defaults (see the Notes in the docstring)
JOINT_EPOCHS = 2
JOINT_AE_LR  = 1e-5
JOINT_G_LR   = 1e-1


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input',  default='pout_phantom', help='input/<input>.in, or a path to an .in file')
    ap.add_argument('--name',   default=None, help='output dir model/<name> (default pout_tests/<date>_<time>[_<jobid>])')
    ap.add_argument('--init',   default=None, help='model dir whose nn/nn.pt initialises the weights (same architecture)')
    ap.add_argument('--stages', default='ae,ode,joint', help='comma-separated subset of ae,ode,joint, run in that order')
    ap.add_argument('--threads', type=int, default=None, help='torch threads (default $SLURM_CPUS_PER_TASK or all cores)')
    ap.add_argument('--seed',   type=int, default=None, help='torch seed (default: seed of the input file)')
    ap.add_argument('--g-eps',  type=float, default=1e-15, help='Adam eps for the parameters of g (see Notes)')
    ## stage ae: rows (n, p) shuffled over all models, no ODE
    ap.add_argument('--ae-epochs', type=int,   default=300)
    ap.add_argument('--ae-batch',  type=int,   default=64)
    ap.add_argument('--ae-lr',     type=float, default=None, help='default: lr of the input file')
    ap.add_argument('--ae-lr-min', type=float, default=1e-5)
    ## stage ode: g only, AE frozen
    ap.add_argument('--ode-epochs', type=int,   default=1)
    ap.add_argument('--ode-evol',   type=int,   default=4)
    ap.add_argument('--ode-batch',  type=int,   default=32)
    ap.add_argument('--ode-lr',     type=float, default=3.)
    ap.add_argument('--ode-lr-min', type=float, default=3e-2)
    ## stage joint: everything, separate lr for the AE and for g
    ap.add_argument('--joint-epochs',     type=int,   default=JOINT_EPOCHS)
    ap.add_argument('--joint-evol',       type=int,   default=None, help='default: nb_evol of the input file')
    ap.add_argument('--joint-batch',      type=int,   default=32)
    ap.add_argument('--joint-ae-lr',      type=float, default=JOINT_AE_LR)
    ap.add_argument('--joint-g-lr',       type=float, default=JOINT_G_LR)
    ap.add_argument('--joint-lr-min-frac', type=float, default=1e-2, help='cosine decays every lr to this fraction')
    ap.add_argument('--joint-loss', default='abs_idn_pidn')
    ap.add_argument('--joint-weights', default='1,1,0.1')
    ap.add_argument('--no-test', action='store_true', help='skip the Eq. 23 rollout test on the validation models')
    return ap.parse_args()

class MemoryLoader:
    '''
    Stand-in for the DataLoader that train.train expects: yields (n, p, dt) of one 1D model with a batch dimension of 1.
    The models are parsed once; shuffle=True gives a new model order every pass.
    '''
    def __init__(self, dataset:ds.ChemData, shuffle:bool):
        self.items   = [dataset[i] for i in range(len(dataset))]
        self.shuffle = shuffle

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        order = torch.randperm(len(self.items)).tolist() if self.shuffle else range(len(self.items))
        for i in order:
            n, p, dt = self.items[i]
            yield n[None], p[None], dt[None]

    def rows(self) -> tuple[torch.Tensor, torch.Tensor]:
        '''All (n[i], p[i]) rows, as train.stack_rows, without parsing again.'''
        return torch.cat([n[:-1] for n, _, _ in self.items]), torch.cat([p for _, p, _ in self.items])

    def nb_batches(self, nb_evol:int, batch_size:int) -> int:
        '''Optimiser steps per epoch of train.run_epoch: ceil(#windows / batch_size) per model, #windows = N - nb_evol.'''
        return sum(-(-(n.shape[0] - nb_evol) // batch_size) for n, _, _ in self.items)


def cosine(optimiser, total_steps:int, min_frac:float):
    '''Cosine decay of every param group from its lr to min_frac * lr over total_steps (flat afterwards).'''
    import math
    return torch.optim.lr_scheduler.LambdaLR(optimiser,
        lambda s: min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))


def run_stage(stage, model, train_loader, valid_loader, train_loss, valid_loss, optimiser, scheduler,
              nb_epochs, nb_evol, batch_size, path):
    '''train.train one epoch at a time, so weights and losses are on disk after every epoch (walltime limits).'''
    exit_code, tic = 0, time()
    for epoch in range(nb_epochs):
        exit_code += train.train(model, train_loader, valid_loader, train_loss, valid_loss,
                                 optimiser=optimiser, scheduler=scheduler,
                                 nb_epochs=1, nb_evol=nb_evol, batch_size=batch_size, print_every=0)
        report(stage, epoch, nb_epochs, train_loss, valid_loss, optimiser, tic, exit_code)
        checkpoint(stage, model, train_loss, valid_loss, path)
    return exit_code


def report(stage, epoch, nb_epochs, train_loss, valid_loss, optimiser, tic, exit_code=None):
    lrs   = ', '.join(f'{g["lr"]:.1e}' for g in optimiser.param_groups)
    fails = '' if exit_code is None else f' | failed solves {exit_code}'
    print(f'[{stage}] epoch {epoch+1}/{nb_epochs}: train {train_loss.getTotHistory()[-1]:.3e} | '
          f'valid {valid_loss.getTotHistory()[-1]:.3e} | lr {lrs}{fails} | {time()-tic:.0f} s', flush=True)


def checkpoint(stage, model, train_loss, valid_loss, path):
    torch.save(model.state_dict(), f'{path}/nn/nn.pt')
    train_loss.save(f'{path}/losses/{stage}/train')
    valid_loss.save(f'{path}/losses/{stage}/valid')


def main():
    args = parse_args()
    stages = [s.strip() for s in args.stages.split(',') if s.strip()]
    if not set(stages) <= {'ae', 'ode', 'joint'}:
        raise ValueError(f'Unknown stage in --stages {args.stages}')
    stages = [s for s in ('ae', 'ode', 'joint') if s in stages]

    threads = args.threads or int(os.environ.get('SLURM_CPUS_PER_TASK', 0)) or os.cpu_count()
    torch.set_num_threads(threads)

    ## output dir
    if args.name is None:
        job  = os.environ.get('SLURM_JOB_ID')
        args.name = 'pout_tests/' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + (f'_{job}' if job else '')
    path = str(ROOT / 'model' / args.name)
    for d in ('', '/nn', '/figs'):
        utils.makeOutputDir(path + d)

    ## meta (no name argument: Meta(infile, name) appends to the .in file)
    infile = Path(args.input) if Path(args.input).is_file() else ROOT / 'input' / f'{args.input}.in'
    meta = Meta(infile=str(infile))
    meta.name = args.name
    meta.print()
    meta.makeMeta(path)
    with open(f'{path}/run_args.json', 'w') as f:
        json.dump(vars(args) | {'threads': threads, 'stages': stages}, f, indent=4)
    print(f'Output: {path} | torch threads: {threads} | stages: {stages}', flush=True)

    ## model
    torch.manual_seed(meta.seed if args.seed is None else args.seed)
    model = mace.MACE(meta.n_dim, meta.p_dim, meta.z_dim, ae_type=meta.ae_type, p_out=meta.p_out,
                      atol=meta.atol, rtol=meta.rtol)
    if args.init:
        load.overwrite_weights(model, args.init)
        print(f'Initial weights from {args.init}/nn/nn.pt', flush=True)
    print(f'The model has {utils.count_parameters(model)} trainable parameters', flush=True)

    ## data, parsed once
    tic = time()
    traindata, validdata, _, _ = ds.get_data(meta=meta, batch_size=1, kwargs={'num_workers': 4}, verbose=False)
    train_loader = MemoryLoader(traindata, shuffle=True)
    valid_loader = MemoryLoader(validdata, shuffle=False)
    print(f'Loaded {len(train_loader)} train / {len(valid_loader)} valid models in {time()-tic:.0f} s', flush=True)

    losses, exit_code = {}, 0

    ## ---- stage ae: autoencoder only ----
    if 'ae' in stages:
        train_rows, valid_rows = train_loader.rows(), valid_loader.rows()
        trainloss, validloss = loss.setup_loss(meta.lossweights), loss.setup_loss(meta.lossweights)
        model.freeze()
        opt = torch.optim.Adam(model.parameters(), lr=args.ae_lr or meta.lr)
        steps = -(-len(train_rows[0]) // args.ae_batch)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.ae_epochs * steps, eta_min=args.ae_lr_min)
        print(f'[ae] {len(train_rows[0])} rows, {steps} steps per epoch', flush=True)
        tic = time()
        for epoch in range(args.ae_epochs):
            train.train_ae(model, train_rows, valid_rows, trainloss, validloss, optimiser=opt,
                           nb_epochs=1, batch_size=args.ae_batch, scheduler=sch, print_every=0)
            report('ae', epoch, args.ae_epochs, trainloss, validloss, opt, tic)
            if (epoch + 1) % 10 == 0 or epoch + 1 == args.ae_epochs:
                checkpoint('ae', model, trainloss, validloss, path)
        torch.save(model.state_dict(), f'{path}/nn/nn_ae.pt')
        losses['ae'] = (trainloss, validloss)
        del train_rows, valid_rows

    ## ---- stage ode: g only, AE frozen ----
    if 'ode' in stages:
        trainloss, validloss = loss.setup_loss('abs'), loss.setup_loss('abs')
        model.freeze(encoder=True, decoder=True)
        opt = torch.optim.Adam(model.g.parameters(), lr=args.ode_lr, eps=args.g_eps)
        steps = train_loader.nb_batches(args.ode_evol, args.ode_batch)
        sch = cosine(opt, args.ode_epochs * steps, args.ode_lr_min / args.ode_lr)
        print(f'[ode] {steps} steps per epoch', flush=True)
        exit_code += run_stage('ode', model, train_loader, valid_loader, trainloss, validloss, opt, sch,
                               args.ode_epochs, args.ode_evol, args.ode_batch, path)
        torch.save(model.state_dict(), f'{path}/nn/nn_ode.pt')
        losses['ode'] = (trainloss, validloss)

    ## ---- stage joint: everything; g keeps its own lr and eps ----
    if 'joint' in stages:
        nb_evol = args.joint_evol or meta.nb_evol
        weights = [float(w) for w in args.joint_weights.split(',')]
        trainloss = loss.setup_loss(args.joint_loss, weights=weights)
        validloss = loss.setup_loss(args.joint_loss, weights=weights)
        model.freeze()
        opt = torch.optim.Adam([
            {'params': list(model.encoder.parameters()) + list(model.decoder.parameters()), 'lr': args.joint_ae_lr},
            {'params': model.g.parameters(), 'lr': args.joint_g_lr, 'eps': args.g_eps}])
        steps = train_loader.nb_batches(nb_evol, args.joint_batch)
        sch = cosine(opt, args.joint_epochs * steps, args.joint_lr_min_frac)
        print(f'[joint] nb_evol {nb_evol}, {steps} steps per epoch', flush=True)
        exit_code += run_stage('joint', model, train_loader, valid_loader, trainloss, validloss, opt, sch,
                               args.joint_epochs, nb_evol, args.joint_batch, path)
        torch.save(model.state_dict(), f'{path}/nn/nn_joint.pt')
        losses['joint'] = (trainloss, validloss)

    torch.save(model.state_dict(), f'{path}/nn/nn.pt')
    meta.updateMeta(exit_code=exit_code)

    ## loss figure, one panel per stage
    if losses:
        fig, axes = plt.subplots(len(losses), 1, figsize=(8, 3.5 * len(losses)), squeeze=False)
        for ax, (stage, (tl, vl)) in zip(axes[:, 0], losses.items()):
            loss.plot({'train': tl, 'valid': vl}, ax=ax)
            ax.set_title(stage)
        fig.tight_layout()
        fig.savefig(f'{path}/figs/loss.png', dpi=150)
        plt.close(fig)

    ## Eq. 23 on the validation models: AE reconstruction (idn) and full autoregressive rollout (evol)
    if not args.no_test:
        tic = time()
        errors, times = test.testModel(model, valid_loader)
        meta.updateMeta(test_errors={k + '_valid': v for k, v in errors.items()}, test_times=times)
        print(f'Valid Eq. 23: idn {errors["idn"]:.2f} | evol {errors["evol"]:.2f} ({time()-tic:.0f} s)', flush=True)

    print(f'Done: {path}', flush=True)


if __name__ == '__main__':
    main()

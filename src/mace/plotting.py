'''
This script contains a function to plot the 1D abundance profiles of a model,
together with the predictions of MACE for this model.

Version 2.1

#TODO: Make hairplot and identityplot return scaled values 
'''

import torch
import numpy             as np
import numpy.typing      as npt
import matplotlib.pyplot as plt
from matplotlib          import rcParams
from matplotlib.figure   import Figure
rcParams.update({'figure.dpi': 200})

import src.mace.utils           as utils
import src.mace.dataset         as ds
import src.mace.train           as train
from src.mace.mace import MACE
from src.mace.loss import Loss
from src.mace.meta import Meta
from pathlib import Path
import os

type AxesArray = npt.NDArray[np.object_]


def plot_n(model1D, modeltype, n, n_hat, specs, step=False
           ) -> tuple[Figure, AxesArray]:
    '''
    Function to plot the 1D abundance profiles of a model (middle panel, ax1), 
    together with the density (rho) and temperature (T) profile (upper panel, ax0 & ax4, respectively).
    Also the error between the real and predicted abundances is plotted (lower panel, ax2).
        The error is defined as 
            error = ( log10(n) - log10(n_hat) ) / log10(n) in an element-wise way. 
        See Maes et al. (2024), Eq. (23) for more information.

    The real model will be plotted in dashed lines, 
    the predicted step model by MACE in dotted lines,
    the predicted evolution model by MACE in solid lines.

    Input:
        - model1D: 1D model
        - n: real abundances
        - n_hat: predicted abundances
        - specs: list of species to plot
        - step: boolean that indicated which type of MACE prediction is plotted.
            - False (default) = evolution
            - True = step
    '''
    if modeltype.lower() == 'phantom':
        specs_dict = utils.get_specs('phantom')
    else:
        specs_dict = utils.get_specs()

    r = model1D.radius
    rho = model1D.get_dens()
    T = model1D.get_temp()

    a = 0.7
    ms = 1
    lw = 1

    fig, axes = plt.subplots(3,
                            1,
                            gridspec_kw={'height_ratios': [1, 4, 1.5]},
                            figsize=(6, 5))
    ax0 = axes[0]
    ax1 = axes[1]
    ax2 = axes[2]
    ax4 = ax0.twinx()

    if len(n_hat) == 0:
        n_hat = n

    ## ------------------- plot abundance profile -------------------

    err, err_mean = utils.error(n, n_hat)

    for spec in specs:
        idx = specs_dict[spec]
        if step == True:
            ls = 'none'
            marker = 'o'
        else:
            ls = '-'
            marker = '.'
        ## predicted abundances
        line, = ax1.plot(r,
                         n_hat[:, idx],
                         ls=ls,
                         marker=marker,
                         label=spec,
                         ms=ms,
                         lw=lw)
        ## real abundances
        ax1.plot(r, n[:, idx], '--', lw=lw, color=line.get_color(), alpha=a)
        ## relative error
        ax2.plot(r,
                 err[:, idx],
                 '-',
                 label=spec,
                 ms=ms,
                 lw=lw,
                 color=line.get_color())
    ## indicate where 0 is on the error plot
    ax2.plot([1e14, 1e18], [0, 0], '--k', lw=0.5)

    ## plot the physical parameters (density, rho, and temperature, T)
    ax0.plot(r, rho, 'k-.', lw=lw)
    tempc = 'darkgrey'
    ax4.plot(r, T, ls='-', c=tempc, lw=lw)

    ## ------------------- settings -------------------

    ax1.xaxis.set_ticklabels([])

    fs = 14

    ax1.set_ylabel('abundance relative to H$_2$', fontsize=fs)
    ax2.set_ylabel('error', fontsize=fs)
    ax2.set_xlabel('Radius [cm]', fontsize=fs)
    ax0.set_ylabel('$\\rho$ [cm$^{-3}$]', fontsize=fs)
    ax4.set_ylabel('$T$ [K]', color=tempc, fontsize=fs)

    for ax in axes:
        ax.set_yscale('log')
        ax.set_xscale('log')
        ax.set_xlim([1e14, 1e18])
        ax.tick_params(labelsize=14)
    ax4.set_xscale('log')
    ax0.set_yscale('linear')

    ax2.set_yscale('linear')

    for ax in [ax1, ax0, ax4]:
        ax.set_xticklabels([])

    ax1.grid(True, linestyle='--', linewidth=0.2)
    ax2.grid(True, linestyle='--', linewidth=0.2)

    ax1.set_ylim([1e-20, 1e-2])
    ax2.set_ylim([-2,2])

    ax1.legend(fontsize=10, loc='lower left')

    plt.subplots_adjust(hspace=0.00001)

    plt.tight_layout()

    return fig, axes



def plot_real_dyn(model:MACE, meta:Meta, test_path:Path, 
                 specs:list[str]=['CO', 'H2O', 'OH', 'C2H2', 'C2H', 'CH3C5NH+', 'C10H2+'],
                 step:bool=False, **kwargs) -> tuple[Figure, AxesArray]:
    '''
    Plots (from test path):
    - The physical parameters, 
    - The passed chemical species, and their full evolution
    - Error on chemical evolution prediction

    Input:
    - model:    The model to test
    - meta:     Model metadata
    - test_path: Path to evaluation data
    - specs:    Chemical species to test (as string names)
    - step:     Plot 1-step prediction instead of full evolution

    Wrapper for plot_n with formalism of the other plotting functions.
    '''
    model1D, (n, p, dt), _ = ds.get_test_data(test_path, meta)
    with torch.no_grad():
        n_hat, _, _ = model.rollout(n[0:1], p[None], dt[None])
    n_evol = torch.cat((n[0:1], n_hat[0]), dim=0)      ## (N, 468)
    n_real = ds.get_n(n)
    n_evol = ds.get_n(n_evol)
    fig, axes = plot_n(model1D, meta.data_type, n_real, n_evol, specs=specs, step=step, **kwargs)
    fig.suptitle(f'Real dynamics on {test_path}', y=1.0)
    return fig, axes



def plot_hairs(model:MACE, meta:Meta, test_path:Path, nb_evol:int, 
               specs:list[str]=['CO', 'H2O', 'OH', 'C2H2', 'C2H', 'CH3C5NH+', 'C10H2+'], 
               interval:int=1, **kwargs) -> tuple[Figure, AxesArray]:
    '''
    ZEvolves model for nb_evol steps on the test data at test_path. 

    Plots this evolution for each datapoint with interval between.
    '''
    specs_dict = utils.get_specs(meta.data_type)

    model1D, (n, p, dt), info = ds.get_test_data(test_path, meta) #TODO: figure out a better name for model1D
    r  = model1D.radius

    n0, p_seq, dt_seq, _ = train.make_windows(n, p, dt, nb_evol)

    # Make hairs
    with torch.no_grad():
        hairs, _, status = model.rollout(n0[::interval], # Slice with step
                                         p_seq[::interval], 
                                         dt_seq[::interval])
        
    hairs = torch.concatenate((n0[::interval,None], hairs), dim=1) # Plop n0 to the front of each hair
    n = ds.get_n(n)          # denormalise
    hairs  = ds.get_n(hairs)

    # Plot every species in separate panel
    n_figs = len(specs)
    fig, axes = plt.subplots(-(-n_figs//2), 2, figsize=(8, n_figs), sharex=True ,squeeze=False, layout='constrained')
    fig.get_layout_engine().set(h_pad=0, hspace=0) #type:ignore panels touch
    for spec, ax in zip(specs, axes.flat):

        idx = specs_dict[spec]
        ax.loglog(r, n[:,idx], 'black') # Species over r
        ax.set_ylabel(f"{spec} abundance")

        for i, hair in enumerate(hairs):
            r_hair = r[i*interval : i*interval+nb_evol+1]
            ax.loglog(r_hair, hair[:,idx], lw=.5) # Hair over subset r

    ax.set_xlabel('Radius [cm]')
    fig.suptitle(f"Evolutions over {nb_evol} steps on {test_path}")
    return fig, axes



def plot_identity(model:MACE, meta:Meta, test_path:Path, 
                 specs:list[str]=['CO', 'H2O', 'OH', 'C2H2', 'C2H', 'CH3C5NH+', 'C10H2+'],
                 **kwargs) -> tuple[Figure, AxesArray]:
    '''
    Plots the autoencoded forms of the given specs. 

    Input:
    - model:    The model to test
    - meta:     Model metadata
    - test_path: Path to evaluation data
    - specs:    Chemical species to test (as string names)
    
    If model.p_out, plots reconstruction of p (dashed). Everything is denormalised.
    '''
    specs_dict = utils.get_specs(meta.data_type)

    if "data_type" in kwargs: data_type = kwargs["data_type"]
    else: data_type = meta.data_type
        
    data    = ds.get_type_class(data_type, ds.DATA_CLASSES)(meta=meta, train=False)
    model1D = data.load_model(test_path)
    n, p, _ = data.preprocess(model1D)
    r  = model1D.radius

    # n has one row more than p: n[j] with p[j] is the state at r[j]
    with torch.no_grad():
        n_hat, p_hat = model.autoencode(n[:-1], p)
    n     = ds.get_n(n)               # denormalise
    n_hat = ds.get_n(n_hat)
    p     = ds.get_phys(p, data)
    if model.p_out:
        p_hat = ds.get_phys(p_hat, data)

    fig, axes = plt.subplots(2, figsize=(8, 8), sharex=True ,squeeze=False, layout='constrained')
    axp, axn = axes.ravel()[0], axes.ravel()[1]
    fig.get_layout_engine().set(h_pad=0, hspace=0) #type:ignore panels touch

    # Physical state
    p_names = ['ρ', 'T', 'ξ', 'A_V']
    for k, param in enumerate(p_names):
        color = f"C{k}"
        axp.loglog(r[:-1], p[:,k], lw=1, color=color, label=param)
        if model.p_out and (p_hat is not None):
            axp.loglog(r[:-1], p_hat[:,k], lw=1, ls='--', color=color)
    axp.set_ylabel("Physical state")
    axp.legend()

    # Abundances
    for k, spec in enumerate(specs):
        idx = specs_dict[spec]
        color = f"C{k}"
        axn.loglog(r, n[:,idx], lw=1, color=color, label=spec) # Species over r
        axn.loglog(r[:-1], n_hat[:,idx], lw=1, ls='--', color=color) # Autoencoded, same rows as p
    axn.set_ylabel(r"Abundances relative to $H_2$")
    axn.set_xlabel('Radius [cm]')
    axn.legend()

    fig.suptitle(f"Identity loss of autoencoder on {test_path}")
    return fig, axes



def plot_latent_traj(model:MACE, meta:Meta, test_path:Path, **kwargs
                     ) -> tuple[Figure, AxesArray]:
    '''
    Shows ideal trajectories in latent space.

    Input:
    - model:    The model to test
    - meta:     Model metadata
    - test_path: Path to evaluation data
    
    As it stands, this is very ooga-booga; the real and predicted quantities might be an index off (?) but it works :D
    '''
    model1D, (n, p, _), _ = ds.get_test_data(test_path, meta)
    r  = model1D.radius

    with torch.no_grad():
        z = torch.cat((model.encode(n[0:1], p[0:1]),
                   model.encode(n[1:], p)), dim=0)
    n_figs = meta.z_dim

    fig, axes = plt.subplots(-(-n_figs//2), 2, figsize=(8, n_figs), sharex=True ,squeeze=False, layout='constrained')
    for i, ax in enumerate(axes.ravel()[:n_figs]):
        ax.semilogx(r, z[:, i], ls='--', lw=1, color=f'C{i%10}', label=f"Latent trajectory {i+1}", **kwargs)
        ax.set_ylim(-1.1,1.1)
        ax.set_ylabel(fr"$z_{i+1}$")
        ax.legend()
    axes.ravel()[-1].set_xlabel('Radius [cm]')
    
    fig.suptitle(f"Latent trajectories on {test_path}")
    return fig, axes



def plot_latent_dyn(model:MACE, meta:Meta, test_path:Path, **kwargs
                    ) -> tuple[Figure, AxesArray]:
    '''
    Shows latent trajectories for a full rollout, alongside "true" latent trajectories

    Input:
    - model:    The model to test
    - meta:     Model metadata
    - test_path:Path to evaluation data
    '''
    model1D, (n, p, dt), _ = ds.get_test_data(test_path, meta)
    r  = model1D.radius

    with torch.no_grad():
        z = model.encode(n[:-1], p)
        _, z_hat, _ = model.rollout(n[0:1], p[None], dt[None])
        z_evol = torch.cat((z[0:1], z_hat[0]), dim=0) # weld starting point to z_hat
    n_figs = meta.z_dim

    fig, axes = plot_latent_traj(model=model, meta=meta, test_path=test_path, **kwargs)
    for i, ax in enumerate(axes.ravel()[:n_figs]):
        ax.plot(r, z_evol[:, i], ls='-', lw=1, color=f'C{i%10}', label=f"Latent prediction {i+1}", **kwargs)
        ax.legend()

    fig.suptitle(f"Latent dynamics on {test_path}")
    return fig, axes



def diagnose(model:MACE, meta:Meta, test_path:str|Path, nb_evol:int, 
             specs:list[str]=['CO', 'H2O', 'OH', 'C2H2', 'C2H', 'CH3C5NH+', 'C10H2+'], 
             interval:int=1, step:bool=False, **kwargs):
    '''
    Plots all following plots from plotting.py:
    - plot_identity     (model, meta, test_path, specs)
    - plot_real_dyn     (model, meta, test_path, specs, step)
    - plot_latent_dyn   (model, meta, test_path)
    - plot_hairs        (model, meta, test_path, specs, nb_evol, interval)

    Refer to their docs for arguments.
    '''
    
    test_path = Path(test_path)
    # Ensure model folder exists
    if not hasattr(meta, 'path'):
        print("Model does not have a directory! Use meta.makeMeta('path'). Defaulting to /temp")         
        default_path = Path.cwd()/'temp'
        default_path.mkdir(parents=True, exist_ok=True)
        meta.makeMeta(default_path)
        (meta.path/'figs').mkdir(parents=True, exist_ok=True)

    # IDENTITY PLOT
    fig, _ = plot_identity(model, meta, test_path, specs, **kwargs)
    fig.savefig(meta.path/'figs/identity.png')
    plt.show()

    # REAL DYNAMICS PLOT
    fig, _ = plot_real_dyn(model, meta, test_path, specs, step, **kwargs)
    fig.savefig(meta.path/'figs/real_dyn.png')
    plt.show()

    # LATENT DYNAMICS PLOT
    fig, _ = plot_latent_dyn(model, meta, test_path, **kwargs)
    fig.savefig(meta.path/'figs/latent_dyn.png')
    plt.show()

    # HAIR PLOT
    fig, _ = plot_hairs(model, meta, test_path, nb_evol, specs, interval, **kwargs)
    fig.savefig(meta.path/'figs/hairs.png')
    plt.show()
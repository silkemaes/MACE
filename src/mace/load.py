'''
This script loads a trained MACE model 
and provides the user with the possibility to apply (test) the model on a test dataset.

The class Trained_MACE() contains the loaded model, 
together with the training and test losses, and the meta data.

Version 2.1
'''

import src.mace.utils       as utils
import src.mace.loss        as loss
import src.mace.meta        as meta
import src.mace.mace        as mace
import matplotlib.pyplot    as plt
from pathlib import Path
import torch
import os

def load_MACE(dir:str|Path, epoch:int|str=-1, complain:bool=True
              ) -> tuple[mace.MACE, dict[str,dict[str,loss.Loss]], meta.Meta]:
    '''
    Loads a MACE model from weights. Loads losses.

    - dir:      Directory where meta.json is stored
    - epoch:    Epoch to load. Defaults to last weights.
    - complain: Verbosity

    Returns
    - model:    A MACE model with loaded weights
    - stages:   A dict with dicts of Loss objects (train, valid, test)
    - metadata: meta.json
    '''
    dir = Path(dir)
    if complain: print("Recovering metadata...")
    metadata = meta.Meta(meta_path=dir, complain=complain)
    if complain: print("Loading model weights...")
    model, _ = load_model(dir, metadata, epoch)

    stages = {}
    if not os.path.isdir(dir/'losses'): return model, stages, metadata
    
    for stage in [d_ for d_ in (dir/'losses').iterdir() if d_.is_dir()]:
        if complain: print(f"Loading losses from '{stage}' stage...")
        losses = {}
        
        for d_ in [d_ for d_ in stage.iterdir() if d_.is_dir()]:
            d_ = os.path.basename(os.path.normpath(d_))
            if d_ in ('train', 'valid', 'test'):
                if complain: print(f'Found {d_}ing losses')
                losses[d_] = loss.load_loss(stage/d_, verbose=complain)
        stages[stage.name] = losses

    return model, stages, metadata

def load_model(dir:str|Path, meta:meta.Meta, epoch:int|str=-1
               ) -> tuple[mace.MACE, int]:
    '''
    Initializes MACE model. Loads hyperparameters from meta.json.
    Overwrites MACE weights by those found in meta.json.

    - dir:      Directory where meta.json is stored
    - metadata: meta.json
    - epoch:    Epoch to load. Defaults to last weights.
    
    '''
    n_dim = meta.n_dim
    p_dim = meta.p_dim
    z_dim = meta.z_dim
    ae_type = meta.ae_type
    p_out = meta.p_out
    atol = meta.atol
    rtol = meta.rtol
    odescale = meta.odescale

    model = mace.MACE(n_dim, p_dim, z_dim, ae_type, p_in=meta.p_in, p_out=p_out,
                  ode_type=meta.ode_type, atol=atol, rtol=rtol, odescale=odescale)
    overwrite_weights(model, dir, epoch)
    num_params = utils.count_parameters(model)
    
    return model, num_params

def overwrite_weights(model:mace.MACE, dir:str|Path, epoch:int|str=-1):
    '''
    Overwrites a MACE model's weights by those in dir/nn/nn{epoch}.pt
    '''
    if isinstance(epoch, str):
        infile = f'nn/nn{epoch}.pt'
    elif epoch >= 0:
        infile = f'nn/nn{epoch}.pt'
    else:
        infile = 'nn/nn.pt'
    state_dict = torch.load(f'{dir}/{infile}', map_location='cpu', weights_only=True)

    model.eval()
    model.load_state_dict(state_dict) 
    model.eval()
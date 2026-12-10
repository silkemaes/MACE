'''
Metadata holder for MACE models.
Top-level object.

TODO: think really hard about a better way to do this
that doesn't bork user experience, ts spaghetti

Adding meta parameter: 
- add in .setMeta()
- add in .makeMeta() OR .updateMeta()
- add in .print() [optional]

Version 2.1
'''
import json
import os
from pathlib import Path
from typing import Literal

type FileLike_in = str|Path|None
type DirLike_json = str|Path|None
type AEtype  = Literal['simple', 'linear']
type ODEtype = Literal['matrix', 'neural']

dt_fracts = {4:0.296, 5:0.269, 8:0.221, 10:0.175, 12:0.146, 16:0.117, 
             20:0.09, 25:0.078, 32:0.062, 48:0.043, 64:0.033, 128:0.017}

# Only losses from this are recognized
loss_weight_defaults = {
    'idn': 1,
    'abs': 1,
    'pidn': .3,
    'grd': 1 # UNTESTED!!
}

class Meta():
    '''
    Loads metadata from .in or meta.json. Stores metadata to .json files.

    If meta_path is given: search meta_path/meta.json

    If infile is given: search infile
    
    - meta_path:    Path to meta_path/meta.json
    - infile:       Path of infile
    - name:         Name for current model (defaults 'Unnamed')
    - complain:     Give warnings for missing input and edge cases

    For a list of required and optional params, see Meta.setMeta()
    '''
    # Setup
    def __init__(self, infile:FileLike_in=None, meta_path:DirLike_json=None, 
                 name:str|None=None, complain=True):
        self.complain = complain
        self.name = name

        if None not in (meta_path, infile):
            raise ValueError('Too many arguments: choose meta_path or infile.')
        if meta_path is not None:
            self.loadJson(meta_path)
        elif infile is not None:
            self.loadInfile(infile, name)
        else:
            raise ValueError('Needs a meta_path or infile_in.')

    def loadInfile(self, path:str|Path, name:str|None):
        '''
        Setup, dont call
        '''
        self.file = str(path)

        if name is not None:
            self.name = name
        else: self.name = 'Unnamed'

        with open(self.file,'r') as f:
            file = f.readlines()
            lines = []
            for line in file:
                lines.append(line.split())

        self.inputfile = {}
        for i in range(len(lines)):
            if '##' in lines[i]:
                pass
            elif not len(lines[i]) == 0 and len(lines[i]) > 2:
                self.inputfile[lines[i][0]] = lines[i][2]
            elif not len(lines[i]) == 0 and len(lines[i]) <= 2 and self.complain:
                print('You forgot to give an input for '+lines[i][0])

        self.setMeta()

    def loadJson(self, path:str|Path):
        '''
        Load an existing meta.json into self.meta.

        - path:         Path to meta.json
        '''
        with open(os.path.join(path, 'meta.json')) as f:
            self.meta = json.load(f)

        if self.name is None or self.name=='Unnamed': # Overwrite name if empty
            self.name = self.meta.get('name')
        self.meta['name'] = self.name
        self.file = self.meta.get('inputfile')

        self.path = Path(path)
        self.inputfile = self.meta | {
            f'{s}_{l}': w for s in ('ae', 'ode', 'joint') for l, w in self.meta.get(f'{s}_losswgts', {}).items()}
        self.setMeta()

    def setMeta(self):
        '''
        Sets all metadata based on the contents of self.inputfile.
        '''
        ## ARCHITECTURE
        self.n_dim      = int(self._req('n_dim'))
        self.p_dim      = int(self._req('p_dim'))
        self.z_dim      = int(self._req('z_dim'))
        self.ae_type:AEtype = self._choice('ae_type',  ('simple', 'linear'))
        self.p_in       = str(self._opt('p_in', True)).lower() in ('true','1')
        self.p_out      = str(self._opt('p_out', False)).lower() in ('true','1')
        self.ode_type:ODEtype=self._choice('ode_type',  ('matrix', 'neural'))
        self.atol       = float(self._opt('atol', 1e-5))
        self.rtol       = float(self._opt('rtol', 1e-2))
        self.odescale   = float(self._opt('odescale', 5e-3))

        ## TRAINING PARAMS
        self.stages      = str(self._opt('stages', [])).lower().split('_')
        self.paths       = str(self._opt('paths', 'paths_example.txt'))
        self.minmax      = str(self._opt('minmax', 'minmax_1D.json'))
        self.data_type   = str(self._opt('data_type', '1DCSE')).lower()
        self.nb_train    = int(self._req('nb_train'))
        self.nb_valid    = int(self._opt('nb_valid', int(self.nb_train*3/14)))
        self.nb_test     = int(self._opt('nb_test', int(self.nb_train*3/14)))
        self.dt_fract    = dt_fracts[self.z_dim]
        self.seed        = int(self._opt('seed', 0))
        # AE TRAINING
        if 'ae' in self.stages:
            self.ae_lr       = float(self._req('ae_lr'))
            self.ae_lr_decay = float(self._opt('ae_lr_decay', 1))
            self.ae_epochs   = int(self._opt('ae_epochs', 300))
            self.ae_batch    = int(self._opt('ae_batch', 64))
            self.ae_losstype = str(self._opt('ae_losstype', 'idn_pidn' if self.p_out else 'idn')).lower()
            self.ae_losswgts = self._lossweight('ae', self.ae_losstype)
        # ODE TRAINING
        if 'ode' in self.stages:
            self.ode_evol     = int(self._req('ode_evol'))
            self.ode_lr       = float(self._req('ode_lr'))
            self.ode_lr_decay = float(self._opt('ode_lr_decay', 1))
            self.ode_epochs   = int(self._opt('ode_epochs', 1))
            self.ode_batch    = int(self._opt('ode_batch', 32))
            self.ode_losstol  = float(self._opt('ode_losstol', 1e-8))
            self.ode_losstype = str(self._opt('ode_losstype', 'abs')).lower()
            self.ode_losswgts = self._lossweight('ode', self.ode_losstype)
        # JOINT TRAINING
        if 'joint' in self.stages:
            self.joint_evol     = int(self._req('joint_evol'))
            self.joint_ae_lr    = float(self._req('joint_ae_lr'))
            self.joint_ode_lr   = float(self._req('joint_ode_lr'))
            self.joint_lr_decay = float(self._opt('joint_lr_decay', 1))
            self.joint_epochs   = int(self._opt('joint_epochs', 1))
            self.joint_batch    = int(self._opt('joint_batch', 32))
            self.joint_losstol  = float(self._opt('joint_losstol', 1e-8))
            self.joint_losstype = str(self._opt('joint_losstype', 'abs_idn_pidn' if self.p_out else 'abs_idn')).lower()
            self.joint_losswgts = self._lossweight('joint', self.joint_losstype)

        # BINARY CACHING
        self.use_cache = str(self._opt("use_cache", False)).lower() in ('true','1')
        if self.use_cache:
            self.cache_dir = str(self._req("cache_dir"))
            self.cache_redo = str(self._opt("cache_redo", False)).lower() in ('true','1')


    def _req(self, key:str):
        '''
        Find required key in input, error if missing.
        '''
        if key in self.inputfile.keys():
            return self.inputfile[key]
        raise KeyError(f"Missing value for required key {key}.")

    def _opt(self, key:str, default, complain:bool=False):
        '''
        Find optional key in input, go default and complain if missing.
        '''
        if key in self.inputfile.keys():
            return self.inputfile[key]
        if self.complain or complain:
            print(f"Missing value for optional key {key}.")
        return default

    def _choice[T: str](self, key:str, options:tuple[T, ...]) -> T:
        '''
        Find optional key that must be one of options (case-insensitive). Defaults to the first.

        @Claude
        '''
        value = str(self._opt(key, options[0])).lower()
        for option in options:
            if value == option:
                return option
        raise ValueError(f'{key} = {value} is not one of {options}.')

    def _lossweight(self, stage:str, losstype:str) -> dict[str,float]:
        lossweights = {}
        for ltype in losstype.lower().split('_'):
            if ltype not in loss_weight_defaults.keys():
                raise ValueError(f'Unrecognized loss type "{ltype}". See src/mace/meta.loss_weight_defaults.')
            lossweight   = float(self._opt(f'{stage}_{ltype}', loss_weight_defaults[ltype], True))
            lossweights[ltype] = lossweight
        return lossweights

    # Operations
    def print(self):
        '''
        You're never gonna guess what this does.
        '''
        print('------------------------------')
        print('Name:', self.name)
        print('------------------------------')
        print('     Inputfile:', self.file)
        print('          Seed:', self.seed)
        print('###### ARCHITECTURE ######')
        print(f'    #n, #p, #z: {self.n_dim} {self.p_dim} {self.z_dim}')
        print(f'   Autoencoder:', self.ae_type)
        print(f'    Physics in:', self.p_in)
        print(f'   Physics out:', self.p_out)
        print(f'  ODE matrices:', self.ode_type)
        print(f'  ODE abs. tol:', self.atol)
        print(f'  ODE rel. tol:', self.rtol)
        print('###### TRAINING ######')
        print(f'Train|Validate|Test: {self.nb_train}|{self.nb_valid}|{self.nb_test}')
        print(f'    Training stages: {self.stages}')
        print(f'         Data paths: {self.paths}')
        print(f'          Data type: {self.data_type}')
        print('    Use Binary Cache:', self.use_cache)
        if self.use_cache: 
            print('      Cache Location:', self.cache_dir)
            print('       Cache refresh:', self.cache_redo)
        print(f'     Boundary paths: {self.minmax}')
        print(f'    Training stages: {self.stages}')
        if 'ae' in self.stages:
            print('### AE STAGE ###')
            print('    Learning Rate:', self.ae_lr)
            print('Learning Rate Min:', self.ae_lr * self.ae_lr_decay)
            print('           Epochs:', self.ae_epochs)
            print('       Batch Size:', self.ae_batch)
            print('       Batch Size:', self.ae_batch)
            print('        Loss Type:', self.ae_losstype)
            print('     Loss Weights:', self.ae_losswgts)
        if 'ode' in self.stages:
            print('### ODE STAGE ###')
            print('    Learning Rate:', self.ode_lr)
            print('Learning Rate Min:', self.ode_lr * self.ode_lr_decay)
            print('      Window size:', self.ode_evol)
            print('           Epochs:', self.ode_epochs)
            print('       Batch Size:', self.ode_batch)
            print('       Batch Size:', self.ode_batch)
            print('        Loss Type:', self.ode_losstype)
            print('     Loss Weights:', self.ode_losswgts)
        if 'joint' in self.stages:
            print('### JOINT STAGE ###')
            print('   Learning Rates:', self.joint_ae_lr, self.joint_ode_lr)
            print('Learning Rate Min:', self.joint_ae_lr * self.joint_lr_decay, self.joint_ode_lr * self.joint_lr_decay)
            print('      Window size:', self.joint_evol)
            print('           Epochs:', self.joint_epochs)
            print('       Batch Size:', self.joint_batch)
            print('       Batch Size:', self.joint_batch)
            print('        Loss Type:', self.joint_losstype)
            print('     Loss Weights:', self.joint_losswgts)
        print('------------------------------')
        
    def makeMeta(self, path:str|Path):
        '''
        Makes a new meta.json.
        Saves initial metadata to path/meta.json.
        Overwrites existing meta.json.
        '''
        self.path = Path(path)
        self.meta ={
            'name'      : self.name,
            'inputfile' : self.file,
            'seed'      : self.seed,
            'n_dim'     : self.n_dim,
            'p_dim'     : self.p_dim,
            'z_dim'     : self.z_dim,
            'ae_type'   : self.ae_type,
            'p_in'      : self.p_in,
            'p_out'     : self.p_out,
            'ode_type'  : self.ode_type,
            'atol'      : self.atol,
            'rtol'      : self.rtol,
            'stages'    : '_'.join(self.stages),
            'paths'     : self.paths,    
            'minmax'    : self.minmax,    
            'data_type' : self.data_type,
            'use_cache' : self.use_cache,
            'nb_train'  : self.nb_train,
            'nb_valid'  : self.nb_valid,
            'nb_test'   : self.nb_test,
            'odescale'  : self.odescale}

        if 'ae' in self.stages:
            self.meta |= {
                'ae_lr': self.ae_lr,
                'ae_lr_decay': self.ae_lr_decay,
                'ae_epochs': self.ae_epochs,
                'ae_batch': self.ae_batch,
                'ae_batch': self.ae_batch,
                'ae_losstype': self.ae_losstype,
                'ae_losswgts': self.ae_losswgts}
        if 'ode' in self.stages:
            self.meta |= {
                'ode_evol': self.ode_evol,
                'ode_lr': self.ode_lr,
                'ode_lr_decay': self.ode_lr_decay,
                'ode_epochs': self.ode_epochs,
                'ode_batch': self.ode_batch,
                'ode_batch': self.ode_batch,
                'ode_losstol': self.ode_losstol,
                'ode_losstype': self.ode_losstype,
                'ode_losswgts': self.ode_losswgts}
        if 'joint' in self.stages:
            self.meta |= {
                'joint_evol': self.joint_evol,
                'joint_ae_lr': self.joint_ae_lr,
                'joint_ode_lr': self.joint_ode_lr,
                'joint_lr_decay': self.joint_lr_decay,
                'joint_epochs': self.joint_epochs,
                'joint_batch': self.joint_batch,
                'joint_batch': self.joint_batch,
                'joint_losstol': self.joint_losstol,
                'joint_losstype': self.joint_losstype,
                'joint_losswgts': self.joint_losswgts}
        if self.use_cache:
            self.meta |= {
                'cache_dir': self.cache_dir,
                'cache_redo': self.cache_redo
            }

        json_object = json.dumps(self.meta, indent=4)
        with open(os.path.join(path, 'meta.json'), "w") as outfile:
            outfile.write(json_object)
        
    def updateMeta(self, path:DirLike_json=None, **kwargs):
        '''
        Update metadata with any with passed kwargs.
        
        - path:         Write to this path. Uses existing meta.json if None.

        Updates meta.py with any of the following attributes:
        - exit_code:    float
        - test_errors:  dict{str,float}
        - test_times:   dict{str,float}        
        If no meta.json exists, runs .makeMeta
        '''
        # Handle empty paths and nonexistent meta.json
        if not hasattr(self, 'path'): # Checks if meta.json exists
            if path is None: # No existing or given path to search
                raise RuntimeError('No path found to write metadata to.')
            if os.path.exists(os.path.join(path, 'meta.json')): # Check for existing metadata
                self.loadJson(path)
            else: # No meta.json exists yet
                if self.complain:         # Notify of new path
                    print(f'No existing meta.json found, creating at {path}/meta.json')
                self.makeMeta(path)
        if path is None: path = self.path 
        
        possible = ['exit_code','test_errors','test_times']
        for key in kwargs:
            if key not in possible: # Check if valid metadata
                raise AttributeError(f'Unrecognized meta attribute: {key}')
        self.meta.update(kwargs)

        json_object = json.dumps(self.meta, indent=4)
        with open(os.path.join(path, 'meta.json'), "w") as outfile:
            outfile.write(json_object)

import os
import math
import shutil

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset, DataLoader


import src.mace.dataset as ds
import src.mace.meta as meta
from src.mace.utils import unscale, normalise, get_specs

# mockup input file
mockup_in = {'n_dim': 16, 'p_dim': 4, 'z_dim': 8, 'lr': 0.001, 'nb_evol': 100, 'nb_train': 3, 'nb_test': 3, 'losstype': 'abs_idn'}
kwargs = {'num_workers': 1, 'pin_memory': True}
# mockup chemistry
time_mock = np.array([0.42,0.43,0.45])
n_mock = np.array([[0.80085 for _ in range(468)] for _ in range(len(time_mock))])
den_mock = np.array([0.42 + i for i in range(len(time_mock))])
temp_mock = np.array([0.42 + i for i in range(len(time_mock))])
Av_mock = np.array([0.42 + i for i in range(len(time_mock))])
xi_mock = np.array([0.42 + i for i in range(len(time_mock))])


def write_infile(path, data=mockup_in):
    with open(path, 'w') as f:
        for k,v in data.items():
            f.write(f"{k} = {v}\n")

# paths for mock input files
tmp = "tests/tmp"
test_dir = "data/test/low_dens"
infile = tmp + "/input.in"
os.makedirs(tmp, exist_ok=True)
write_infile(infile)
meta_g = meta.Meta(infile=infile)
# mock phantom input
meta_gp = meta.Meta(infile=infile)
meta_gp.data_type = 'Phantom'
meta_gp.paths = 'paths_example_phantom.txt'

#-- Tests for get_data, test_data and data_class --#
def test_get_data_class():
    assert ds.get_data_class(meta_g) == ds.CSEdata

def test_get_data_unknowntype():
    meta_b = meta.Meta(infile=infile)
    meta_b.data_type = "blipbloop"
    with pytest.raises(ValueError):
        ds.get_data_class(meta_b)

def test_get_data():
    train, valid, data_loader, valid_loader = ds.get_data(meta_g,batch_size=1, kwargs=kwargs)
    assert isinstance(train, Dataset)
    assert isinstance(valid, Dataset)
    assert isinstance(data_loader, DataLoader)
    assert isinstance(valid_loader, DataLoader)
    assert len(train.path) == meta_g.nb_train
    assert len(valid.path) == meta_g.nb_valid
    assert len(train.testpath) == meta_g.nb_test

def test_not_enough_data():
    meta_b = meta.Meta(infile=infile)
    meta_b.nb_train = 9000
    with pytest.raises(ValueError):
        ds.get_data(meta_b, batch_size=1, kwargs=kwargs)

def test_get_test_data():
    model, data, name = ds.get_test_data(test_dir,meta_g)
    assert name['name'] == test_dir.split('/')[-1]
    assert name['path'] == test_dir
    assert isinstance(name['Tstar'], float)
    assert isinstance(name['Mdot'], float)
    assert isinstance(name['v'], float)
    assert isinstance(name['eps'], float)
    assert isinstance(model, ds.CSEmod)
    assert len(data) == 3

#-- Tests for get_n and get_phys --#
def test_get_n():
    n = 0.042
    n_scaled = normalise(math.log10(n), -20, math.log10(0.85e-1))
    n_unscaled = ds.get_n(n_scaled)
    print(n_unscaled)
    assert round(n_unscaled, len(str(n).split('.')[-1])) == n

def test_get_phys():
    p = torch.tensor([[0.42,0.42,0.42,0.42]], dtype=torch.float64)
    dataset, _, _, _ = ds.get_data(meta_g,batch_size=1, kwargs=kwargs)
    p_scaled = torch.empty_like(p)
    for i in range(p.shape[1]):
        p_scaled[0,i] = normalise(math.log10(p[0,i]), dataset.mins[i], dataset.maxs[i])
    p_unscaled = ds.get_phys(p_scaled, dataset)
    assert torch.allclose(p, p_unscaled)
    
#-- Tests for Model classes --#
def test_ChemModel_splitin0D():
    model = ds.ChemModel()
    model.time, model.n = time_mock, n_mock
    model.dens, model.temp, model.Av, model.xi = den_mock, temp_mock, Av_mock, xi_mock
    time, n, p = model.split_in_0D()
    for i in range(len(time)):
        assert time[i] == model.time[i+1]-model.time[i]
    assert time.shape[0] == len(model.time)-1
    assert n.shape[0] == len(model.time)
    assert p.shape[0] == len(model.time)-1

def test_CSEmod_readinput():
    for inp in (ds.CSEmod(test_dir).read_input()):
        assert isinstance(inp, float)

def test_CSEmod_readphys():
    mod = ds.CSEmod(test_dir)
    for phys in (mod.read_phys()):
        assert len(phys) == len(mod.time)

def test_CSEmod_missingfile():
    with pytest.raises(FileNotFoundError):
        model = ds.CSEmod(tmp).read_input()
    shutil.copy(test_dir + '/input.txt', tmp)
    with pytest.raises(FileNotFoundError):
        ds.CSEmod('data/test/void').read_data()
    shutil.copy(test_dir + '/csphyspar_smooth.out', tmp)
    with pytest.raises(FileNotFoundError):
        ds.CSEmod('data/test/void').read_phys()
    os.remove(tmp + '/input.txt')
    os.remove(tmp + '/csphyspar_smooth.out')

def test_CSEmod_readdata():
    # test empty file
    shutil.copy(test_dir + '/input.txt', tmp)
    shutil.copy(test_dir + '/csphyspar_smooth.out', tmp)
    with open(tmp + '/csfrac_smooth.out', 'w') as f:
            for _ in range(5):
                f.write("\n")
    data = ds.CSEmod(tmp).read_data()
    assert data is None
    # test normal file
    mod = ds.CSEmod(test_dir)
    data = mod.read_data()
    assert len(data) == len(mod.time)
    os.remove(tmp + '/csfrac_smooth.out')
    os.remove(tmp + '/csphyspar_smooth.out')
    os.remove(tmp + '/input.txt')
    
def test_CSEmod_getnspec():
    with pytest.raises(ValueError):
        ds.CSEmod(test_dir).get_n_spec('H9000')
    specs_dict = get_specs()
    nT = ds.CSEmod(test_dir).get_n_spec('H2')
    n = ds.CSEmod(test_dir).get_n()
    assert nT.all() == n.T[specs_dict['H2']].all()

def test_Phantommod_wrongfile():
    with pytest.raises(FileNotFoundError):
        ds.Phantommod('data/test/void').read_data()
    with open(tmp+'/wrongformat.chem', 'w') as f:
                f.write("wrong line\n")
    with pytest.raises(ValueError):
        ds.Phantommod(tmp+'/wrongformat.chem').read_data()
    os.remove(tmp+'/wrongformat.chem')

def test_Phantommod():
    data = ds.Phantommod('data/test/phantom/5159948.chem')
    assert data.time.shape[0] > 0
    assert data.n.shape[0] == data.time.shape[0]
    assert data.radius.shape[0] == data.time.shape[0]
    assert data.dens.shape[0] == data.time.shape[0]
    assert data.temp.shape[0] == data.time.shape[0]
    assert data.mu.shape[0] == data.time.shape[0]
    assert data.Av.shape[0] == data.time.shape[0]
    assert data.xi.shape[0] == data.time.shape[0]
    assert isinstance(data.xi[0], np.float64)
    assert isinstance(data.Av[0], np.float64)
    assert isinstance(data.mu[0], np.float64)
    assert isinstance(data.temp[0], np.float64)
    assert isinstance(data.dens[0], np.float64)
    assert isinstance(data.radius[0], np.float64)
    assert isinstance(data.n[0][0], np.float64)
    assert isinstance(data.time[0], np.float64)

#-- Tests for Dataset Classes --#

def test_ChemData_setminmax():
    with pytest.raises(FileNotFoundError):
        ds.CSEdata(meta=meta_g).set_minmax(meta_g, 'hellothere.json')
    data = ds.CSEdata(meta=meta_g)
    assert len(data.mins) == 6
    assert len(data.maxs) == 6
    for m in data.mins:
        assert isinstance(m, float)
    for m in data.maxs:
        assert isinstance(m, float)
    
def test_ChemData_splitpaths():
    paths = ['data/test/low_dens/']
    with pytest.raises(ValueError):
        ds.CSEdata(meta=meta_g)._split_paths(paths, meta_g)
    data = ds.CSEdata(meta=meta_g, train=True)
    assert len(data.path) == meta_g.nb_train
    assert len(data.testpath) == meta_g.nb_test
    data = ds.CSEdata(meta=meta_g, train=False)
    assert len(data.path) == meta_g.nb_valid
    assert len(data.testpath) == meta_g.nb_test

def test_ChemData_preprocess():
    data = ds.CSEdata(meta=meta_g)
    preprocessed = data.preprocess(data.load_model(data.path[0]))
    assert len(preprocessed[0]) == len(preprocessed[1]) + 1
    assert len(preprocessed[0]) == len(preprocessed[2]) + 1
    assert isinstance(preprocessed[0], torch.Tensor)
    assert isinstance(preprocessed[1], torch.Tensor)
    assert isinstance(preprocessed[2], torch.Tensor)


def test_ChemData_loadmodel():
    with pytest.raises(NotImplementedError):
        ds.ChemData(meta=meta_g).load_model()

def test_ChemData_findpaths():
    with pytest.raises(NotImplementedError):
        ds.ChemData(meta=meta_g).find_paths()


def test_CSEdata_loadmodels():
    mod = ds.CSEdata(meta=meta_g).load_model(path='data/test/low_dens/')
    assert isinstance(mod, ds.CSEmod)

def test_CSEdata_find_paths():
    with pytest.raises(FileNotFoundError):
        ds.CSEdata(meta=meta_g).find_paths(loc='wrong/', meta=meta_g)
    paths = ds.CSEdata(meta=meta_g).find_paths(loc='', meta=meta_g)
    assert isinstance(paths, np.ndarray)

def test_PhantomData_loadmodel():
    mod = ds.PhantomData(meta=meta_g).load_model(path='data/test/phantom/5159948.chem')
    assert isinstance(mod, ds.Phantommod)

def test_PhantomData_find_paths():
    paths = ds.PhantomData(meta=meta_gp).find_paths(loc='', meta=meta_gp)
    assert isinstance(paths, np.ndarray)
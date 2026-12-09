import os
import math

import pytest

import torch
from torch.utils.data import Dataset, DataLoader


import src.mace.dataset as ds
import src.mace.meta as meta
from src.mace.utils import unscale, normalise

# fake input
fake = {'n_dim': 16, 'p_dim': 4, 'z_dim': 8, 'lr': 0.001, 'nb_evol': 100, 'nb_train': 3, 'nb_test': 3, 'losstype': 'abs_idn'}
kwargs = {'num_workers': 1, 'pin_memory': True}

def write_infile(path, data=fake):
    with open(path, 'w') as f:
        for k,v in data.items():
            f.write(f"{k} = {v}\n")

tmp = "tests/tmp"
infile = tmp + "/input.in"
os.makedirs(tmp, exist_ok=True)
write_infile(infile)
meta_g = meta.Meta(infile=infile)

## Tests for get_data_class()
def test_get_data_class():
    assert ds.get_data_class(meta_g) == ds.CSEdata

def test_get_data_unknowntype():
    meta_b = meta.Meta(infile=infile)
    meta_b.data_type = "blipbloop"
    with pytest.raises(ValueError):
        ds.get_data_class(meta_b)

## Tests for get_data()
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
    testdata = 'data/test/low_dens'
    model, data, name = ds.get_test_data(testdata,meta_g)
    assert name['name'] == testdata.split('/')[-1]
    assert name['path'] == testdata
    assert isinstance(name['Tstar'], float)
    assert isinstance(name['Mdot'], float)
    assert isinstance(name['v'], float)
    assert isinstance(name['eps'], float)
    assert isinstance(model, ds.CSEmod)
    assert len(data) == 3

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
    
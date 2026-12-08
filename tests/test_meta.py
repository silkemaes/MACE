import os
import json

import pytest

import src.mace.meta as meta

# fake input
fake = {'n_dim': 16, 'p_dim': 4, 'z_dim': 8, 'lr': 0.001, 'nb_evol': 100, 'nb_train': 50, 'nb_test': 10, 'losstype': 'abs_idn'}

tmp = "tests/tmp"
infile = tmp + "/input.in"
os.makedirs(tmp, exist_ok=True)

def write_infile(path, data=fake):
    with open(path, 'w') as f:
        for k,v in data.items():
            f.write(f"{k} = {v}\n")

def test_load_toomanyargs():
    with pytest.raises(ValueError, match='Too many arguments: choose meta_path or infile.'):
        meta.Meta(infile='blip', meta_path='bloop')

def test_load_empty():
    with pytest.raises(ValueError, match='Needs a meta_path or infile_in.'):
        meta.Meta()

def test_optionalfields():
    write_infile(infile)
    m = meta.Meta(infile=infile)

    assert m.ae_type == 'simple'
    assert m.atol == 1e-5
    assert m.rtol == 1e-2
    assert m.g_nn == False
    assert m.paths == 'paths_example.txt'
    assert m.minmax == 'minmax_1D.json'
    assert m.ini_epochs == 5
    assert m.nb_epochs == 150
    assert m.data_type == '1DCSE'
    assert m.nb_valid == 3
    assert m.seed == 0
    for ltype in m.losstype.split('_'):
        assert m.lossweights[ltype] == 1.

    os.remove(infile)

def test_load_requiredfields():
    data = fake.copy()
    del data['n_dim']
    write_infile(infile, data)
    with pytest.raises(KeyError):
        meta.Meta(infile=infile)
    os.remove(infile)

def test_makeMeta():
    write_infile(infile)
    m = meta.Meta(infile=infile)
    m.makeMeta(tmp)
    assert os.path.exists(tmp + "/meta.json")
    jm = meta.Meta(meta_path=tmp)
    assert jm.n_dim == m.n_dim
    assert jm.p_dim == m.p_dim
    assert jm.z_dim == m.z_dim
    assert jm.lr == m.lr
    assert jm.nb_evol == m.nb_evol
    assert jm.nb_train == m.nb_train
    assert jm.nb_test == m.nb_test
    assert jm.losstype == m.losstype
    os.remove(tmp + "/meta.json")
    os.remove(infile)

def test_updatejson_wrongfield():
    write_infile(infile)
    m = meta.Meta(infile=infile)
    with pytest.raises(AttributeError):
        m.updateMeta(path=tmp,baduupsh=False)
    os.remove(infile)

def test_updatejson():
    write_infile(infile)
    m = meta.Meta(infile=infile)
    errors =    {
        "idn": 8.459910992905682,
        "evol": 15.186288661129277
    }
    m.updateMeta(path=tmp, exit_code=42, test_errors=errors)
    jm = meta.Meta(meta_path=tmp)
    assert jm.exit_code == 42
    os.remove(infile)
    os.remove(tmp + "/meta.json")





    




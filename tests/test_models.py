"""Tests of the packaged models: each checkpoint loads into its
architecture and scores a read; v3.0 models carry a score reference.
Release files are found in the package or the model directory, and
downloaded there (from file:// URLs here) with their checksum checked."""
import hashlib
import os
import re

import pytest
import torch

from rnakinet.models import model_loader


@pytest.mark.parametrize('name', sorted(model_loader.default_models))
def test_default_model_loads(name):
    info = model_loader.default_models[name]
    path = model_loader.local_checkpoint(name)
    if path is None:
        # a release file, not downloaded (the tests stay offline)
        pytest.skip(f'{name}: checkpoint not on disk')
    checkpoint = model_loader.load_checkpoint(path)
    arch = model_loader.get_arch(info['arch'])
    model = arch()
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    assert info['modification'] in ('5EU', '4SU')
    reference = model_loader.checkpoint_reference(checkpoint)
    if info['arch'] == 'v3.0':
        assert reference is not None
        signal = torch.randn(1, 1, 20000)
        with torch.no_grad():
            score = model(signal, torch.tensor([20000]))
        assert 0 <= float(score) <= 1


@pytest.mark.parametrize('name', sorted(model_loader.default_models))
def test_release_entry(name):
    info = model_loader.default_models[name]
    if 'url' not in info:
        return
    assert info['url'].endswith('/' + os.path.basename(info['path']))
    assert re.fullmatch('[0-9a-f]{64}', info['sha256'])


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A packaged model 'fake' whose checkpoint is a release file at a
    file:// URL; an empty package directory and model directory."""
    source = tmp_path / 'release' / 'fake@v9.0.ckpt'
    source.parent.mkdir()
    source.write_bytes(b'weights')
    monkeypatch.setattr(model_loader, 'PACKAGE_DIR', str(tmp_path / 'pkg'))
    monkeypatch.setenv('RNAKINET_MODEL_DIR', str(tmp_path / 'cache'))
    monkeypatch.setitem(model_loader.default_models, 'fake', {
        'path': 'models/fake@v9.0.ckpt',
        'url': source.as_uri(),
        'sha256': hashlib.sha256(b'weights').hexdigest(),
    })
    return source


def test_download_once(release, tmp_path):
    path = model_loader.checkpoint_path(model_name='fake')
    assert path == str(tmp_path / 'cache' / 'fake@v9.0.ckpt')
    assert open(path, 'rb').read() == b'weights'
    assert os.listdir(tmp_path / 'cache') == ['fake@v9.0.ckpt']
    # later calls use the downloaded file
    release.unlink()
    assert model_loader.checkpoint_path(model_name='fake') == path


def test_package_copy_first(release, tmp_path):
    packaged = tmp_path / 'pkg' / 'models' / 'fake@v9.0.ckpt'
    packaged.parent.mkdir(parents=True)
    packaged.write_bytes(b'bundled')
    assert model_loader.checkpoint_path(model_name='fake') == str(packaged)
    assert not (tmp_path / 'cache').exists()


def test_corrupt_download_replaced(release, tmp_path):
    cached = tmp_path / 'cache' / 'fake@v9.0.ckpt'
    cached.parent.mkdir()
    cached.write_bytes(b'truncat')
    assert model_loader.local_checkpoint('fake') is None
    model_loader.checkpoint_path(model_name='fake')
    assert cached.read_bytes() == b'weights'


def test_checksum_mismatch(release, tmp_path):
    release.write_bytes(b'other weights')
    with pytest.raises(RuntimeError, match='sha256'):
        model_loader.checkpoint_path(model_name='fake')
    assert os.listdir(tmp_path / 'cache') == []


def test_download_failure(release, tmp_path):
    release.unlink()
    with pytest.raises(RuntimeError, match='RNAKINET_MODEL_DIR'):
        model_loader.checkpoint_path(model_name='fake')
    assert os.listdir(tmp_path / 'cache') == []


def test_model_dir_default(monkeypatch, tmp_path):
    monkeypatch.delenv('RNAKINET_MODEL_DIR', raising=False)
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    assert model_loader.model_dir() == str(tmp_path / 'rnakinet')


def test_custom_path_unchanged():
    assert model_loader.checkpoint_path(model_path='x.ckpt') == 'x.ckpt'

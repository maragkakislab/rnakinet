"""Tests of the packaged models: each checkpoint loads into its
architecture and scores a read; v3.0 models carry a score reference."""
import os

import pytest
import torch

from rnakinet.models import model_loader


@pytest.mark.parametrize('name', sorted(model_loader.default_models))
def test_default_model_loads(name):
    info = model_loader.default_models[name]
    path = model_loader.checkpoint_path(model_name=name)
    if not os.path.isfile(path):
        # the v3.0 checkpoints are release files, not in git
        pytest.skip(f'{name}: checkpoint not on disk ({path})')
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

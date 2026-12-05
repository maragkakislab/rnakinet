"""Tests of rnakinet-score-reads on small POD5 files cut from the sample
data: every read is written (unscored outside the length limits), and
overlapping or unreadable inputs are errors. Models: a v3.0 one with random
weights (the packaged checkpoints are release files, not in git), and a
padded architecture outside the package."""
import json
import os
import shutil

import pandas as pd
import pod5
import pytest
import torch

from rnakinet.models.model_v3 import RNAkinetV3
from rnakinet.scripts import score_reads

SAMPLE = os.path.join(os.path.dirname(__file__), '..', 'sample_data',
                      'pod5', 'FAR80924_a3775c6b_390.pod5')

# a padded architecture: reads zero-padded to --max-len (default 20000)
PADDED_ARCH = """
import torch


class Tiny(torch.nn.Module):
    input_mode = 'padded'
    inference_max_len = 20000

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)

    def forward(self, x):
        return torch.sigmoid(self.linear(x.mean(dim=2)))


class NoMaxLen(Tiny):
    inference_max_len = 0
"""


def write_pod5(path, records):
    with pod5.Writer(path) as writer:
        for record in records:
            writer.add_read(record.to_read())


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    """a.pod5: 2 short reads (under --skip + --min-len = 10000 samples)
    and 3 of normal length; b.pod5: 2 more of normal length."""
    with pod5.Reader(SAMPLE) as reader:
        records = list(reader.reads())
        short = [r for r in records if r.num_samples < 10000][:2]
        normal = [r for r in records
                  if 15000 < r.num_samples < 40000][:5]
        d = tmp_path_factory.mktemp('pod5')
        write_pod5(d / 'a.pod5', short + normal[:3])
        write_pod5(d / 'b.pod5', normal[3:])
        ids = {'short': [str(r.read_id) for r in short],
               'normal': [str(r.read_id) for r in normal]}
    return d, ids


@pytest.fixture(scope='module')
def models(tmp_path_factory):
    """Checkpoints of a random v3.0 model and of the padded
    architecture, and the architecture's file."""
    d = tmp_path_factory.mktemp('models')
    torch.manual_seed(0)
    torch.save({'state_dict': RNAkinetV3().state_dict()}, d / 'v3.ckpt')
    (d / 'tiny.py').write_text(PADDED_ARCH)
    linear = torch.nn.Linear(1, 1).state_dict()
    torch.save({'state_dict': {f'linear.{k}': v for k, v in linear.items()}},
               d / 'tiny.ckpt')
    return d


def score(paths, output, *extra, model=None, arch='v3.0'):
    # v3.0 limits: --skip 5000, --min-len 5000, no --max-len
    score_reads.main(['--path', *map(str, paths), '--model-path',
                      str(model), '--arch', arch, '--use-cpu',
                      '--max-workers', '1', '--batch-size', '4',
                      '--output', str(output), *extra])
    return pd.read_csv(output)


@pytest.fixture
def v3(models):
    return {'model': models / 'v3.ckpt'}


def test_every_read_written(runs, v3, tmp_path):
    d, ids = runs
    t = score([d], tmp_path / 'p.csv', **v3)
    assert sorted(t['read_id']) == sorted(ids['short'] + ids['normal'])
    scored = t.set_index('read_id')['mod_score']
    assert scored[ids['short']].isna().all()
    assert scored[ids['normal']].between(0, 1).all()
    assert (t['signal_len'] > 0).all()
    record = json.load(open(tmp_path / 'p.csv.json'))['score_reads']
    assert (record['reads_in_pod5_files'], record['reads_written'],
            record['reads_scored'], record['reads_too_short'],
            record['reads_too_long']) == (7, 7, 5, 2, 0)


def test_read_ids(runs, v3, tmp_path):
    d, ids = runs
    listed = tmp_path / 'ids.txt'
    listed.write_text('\n'.join([ids['short'][0], ids['normal'][0],
                                 'not-a-read']) + '\n')
    t = score([d], tmp_path / 'p.csv', '--read-ids', str(listed), **v3)
    assert sorted(t['read_id']) == sorted([ids['short'][0],
                                           ids['normal'][0]])
    assert t['mod_score'].isna().sum() == 1
    record = json.load(open(tmp_path / 'p.csv.json'))['score_reads']
    assert record['listed_reads_found'] == 2
    assert record['reads_in_pod5_files'] == 7


def test_file_reached_twice(runs, v3, tmp_path):
    d, _ = runs
    with pytest.raises(SystemExit, match='reached more than once'):
        score([d, d / 'a.pod5'], tmp_path / 'p.csv', **v3)
    os.symlink(d / 'b.pod5', tmp_path / 'link.pod5')
    with pytest.raises(SystemExit, match='reached more than once'):
        score([d, tmp_path / 'link.pod5'], tmp_path / 'p.csv', **v3)


def test_duplicate_read_ids(runs, v3, tmp_path):
    d, _ = runs
    shutil.copy(d / 'b.pod5', tmp_path / 'copy.pod5')
    with pytest.raises(SystemExit, match='more than once'):
        score([d, tmp_path / 'copy.pod5'], tmp_path / 'p.csv', **v3)


def test_unreadable_file(runs, v3, tmp_path):
    d, _ = runs
    (tmp_path / 'bad.pod5').write_bytes(b'not a pod5 file')
    with pytest.raises(SystemExit, match='cannot read POD5 file'):
        score([d / 'a.pod5', tmp_path / 'bad.pod5'], tmp_path / 'p.csv',
              **v3)


def test_padded_architecture(runs, models, tmp_path):
    """An architecture outside the package, padded to its own default
    --max-len (20000): longer reads are written unscored."""
    d, ids = runs
    t = score([d], tmp_path / 'p.csv', model=models / 'tiny.ckpt',
              arch=f"{models / 'tiny.py'}:Tiny")
    kept = t['signal_len'] - 5000
    long = kept > 20000
    assert long.any() and not long.all()
    assert t.loc[long, 'mod_score'].isna().all()
    assert t.loc[~long & (kept >= 5000), 'mod_score'].between(0, 1).all()
    record = json.load(open(tmp_path / 'p.csv.json'))['score_reads']
    assert record['reads_too_long'] == int(long.sum())


def test_padded_needs_max_len(runs, models, tmp_path):
    d, _ = runs
    with pytest.raises(ValueError, match='cannot be 0'):
        score([d], tmp_path / 'p.csv', model=models / 'tiny.ckpt',
              arch=f"{models / 'tiny.py'}:NoMaxLen")


def test_kit_removed(runs, tmp_path, capsys):
    d, _ = runs
    with pytest.raises(SystemExit):
        score_reads.main(['--path', str(d), '--kit', 'r10', '--output',
                          str(tmp_path / 'p.csv')])
    assert 'rnakinet 2.0.1' in capsys.readouterr().err

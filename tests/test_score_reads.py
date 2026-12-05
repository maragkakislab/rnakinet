"""Tests of rnakinet-score-reads on small POD5 files cut from the sample
data: every read is written (unscored outside the length limits), and
overlapping or unreadable inputs are errors."""
import json
import os
import shutil

import pandas as pd
import pod5
import pytest

from rnakinet.scripts import score_reads

SAMPLE = os.path.join(os.path.dirname(__file__), '..', 'sample_data',
                      'pod5', 'FAR80924_a3775c6b_390.pod5')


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


def score(paths, output, *extra):
    # r10_5EU_v2.0: its checkpoint is in git (the v3.0 ones are release
    # files); limits --skip 5000, --min-len 5000, --max-len 400000
    score_reads.main(['--path', *map(str, paths), '--model-name',
                      'r10_5EU_v2.0', '--use-cpu', '--max-workers', '1',
                      '--batch-size', '4', '--output', str(output),
                      *extra])
    return pd.read_csv(output)


def test_every_read_written(runs, tmp_path):
    d, ids = runs
    t = score([d], tmp_path / 'p.csv')
    assert sorted(t['read_id']) == sorted(ids['short'] + ids['normal'])
    scored = t.set_index('read_id')['mod_score']
    assert scored[ids['short']].isna().all()
    assert scored[ids['normal']].between(0, 1).all()
    assert (t['signal_len'] > 0).all()
    record = json.load(open(tmp_path / 'p.csv.json'))['score_reads']
    assert (record['reads_in_pod5_files'], record['reads_written'],
            record['reads_scored'], record['reads_too_short'],
            record['reads_too_long']) == (7, 7, 5, 2, 0)


def test_read_ids(runs, tmp_path):
    d, ids = runs
    listed = tmp_path / 'ids.txt'
    listed.write_text('\n'.join([ids['short'][0], ids['normal'][0],
                                 'not-a-read']) + '\n')
    t = score([d], tmp_path / 'p.csv', '--read-ids', str(listed))
    assert sorted(t['read_id']) == sorted([ids['short'][0],
                                           ids['normal'][0]])
    assert t['mod_score'].isna().sum() == 1
    record = json.load(open(tmp_path / 'p.csv.json'))['score_reads']
    assert record['listed_reads_found'] == 2
    assert record['reads_in_pod5_files'] == 7


def test_file_reached_twice(runs, tmp_path):
    d, _ = runs
    with pytest.raises(SystemExit, match='reached more than once'):
        score([d, d / 'a.pod5'], tmp_path / 'p.csv')
    os.symlink(d / 'b.pod5', tmp_path / 'link.pod5')
    with pytest.raises(SystemExit, match='reached more than once'):
        score([d, tmp_path / 'link.pod5'], tmp_path / 'p.csv')


def test_duplicate_read_ids(runs, tmp_path):
    d, _ = runs
    shutil.copy(d / 'b.pod5', tmp_path / 'copy.pod5')
    with pytest.raises(SystemExit, match='more than once'):
        score([d, tmp_path / 'copy.pod5'], tmp_path / 'p.csv')


def test_unreadable_file(runs, tmp_path):
    d, _ = runs
    (tmp_path / 'bad.pod5').write_bytes(b'not a pod5 file')
    with pytest.raises(SystemExit, match='cannot read POD5 file'):
        score([d / 'a.pod5', tmp_path / 'bad.pod5'], tmp_path / 'p.csv')

"""Tests of rnakinet.calibration and the calibrated kinetics on simulated
reads: logit scores normal per class, shifted for short reads (more false
positives and fewer true positives), and transformed per run."""
import json

import numpy as np
import pandas as pd
import pytest

from rnakinet import calibration, kinetics
from rnakinet.scripts import build_reference, sample_kinetics


def simulate(rng, n, labeled, alpha=0.0, beta=1.0):
    """Scores and lengths of n reads; labeled: bool array or share."""
    lengths = np.exp(rng.normal(np.log(30000), 0.6, n)).astype(int)
    if np.isscalar(labeled):
        labeled = rng.random(n) < labeled
    short = lengths < 20000
    z = np.where(labeled, rng.normal(2.0 - short, 1.0),
                 rng.normal(-2.5 + short, 0.8))
    x = alpha + beta * z
    return 1 / (1 + np.exp(-x)), lengths


@pytest.fixture(scope='module')
def reference():
    rng = np.random.default_rng(1)
    unlabeled = {'c1': simulate(rng, 30000, 0.0),
                 'c2': simulate(rng, 30000, 0.0, 0.6, 0.8)}
    labeled = {'l1': (*simulate(rng, 30000, 0.85), 'c1'),
               'l2': (*simulate(rng, 30000, 0.85, 0.6, 0.8), 'c2')}
    return calibration.build_reference(unlabeled, labeled)


def test_reference_roundtrip(reference, tmp_path):
    reference.save(tmp_path / 'r.npz')
    loaded = calibration.Reference.load(tmp_path / 'r.npz')
    assert np.allclose(loaded.f0, reference.f0)
    assert np.allclose(loaded.edges, reference.edges)
    assert reference.n_bins == calibration.N_BINS


def test_feature_fractions_known_densities():
    rng = np.random.default_rng(2)
    truth = np.array([0.0, 0.1, 0.3, 0.6, 1.0])
    codes = np.repeat(np.arange(5), 4000)
    lab = rng.random(len(codes)) < truth[codes]
    x = np.where(lab, rng.normal(1, 1, len(codes)),
                 rng.normal(-1, 1, len(codes)))

    def norm(v, m):
        return np.exp(-0.5 * (v - m) ** 2)

    pi, var, n_eff, k_eff = calibration.feature_fractions(
        norm(x, -1), norm(x, 1), codes)
    assert np.allclose(pi, truth, atol=0.04)
    assert (n_eff > 0).all() and (n_eff < 4000).all()
    assert np.allclose(k_eff, pi * n_eff)
    assert np.all(var[1:4] > 0)


def test_fit_run_recovers_fractions(reference):
    """A run on its own scale, features of known labeled fraction: the
    estimates are unbiased, raw called fractions are not."""
    rng = np.random.default_rng(3)
    truth = np.repeat([0.05, 0.1, 0.2, 0.4], 5)
    codes = np.repeat(np.arange(len(truth)), 1500)
    lab = rng.random(len(codes)) < truth[codes]
    scores, lengths = simulate(rng, len(codes), lab, 0.4, 0.85)
    fit = calibration.fit_run(reference, scores, lengths)
    f0, f1 = calibration.read_densities(reference, fit, scores, lengths)
    pi = calibration.feature_fractions(f0, f1, codes)[0]
    assert np.abs(pi - truth).max() < 0.04
    called = np.bincount(codes, scores > 0.5) / np.bincount(codes)
    # raw fractions are compressed: log ratio 0.4 / 0.05 shrinks
    raw = np.log2(called[15:].mean() / called[:5].mean())
    est = np.log2(pi[15:].mean() / pi[:5].mean())
    assert est == pytest.approx(3, abs=0.4) and raw < 2.5
    # the fitted 5% thresholds hold on unlabeled reads of this run
    s0, l0 = simulate(rng, 20000, 0.0, 0.4, 0.85)
    thr = fit.thresholds(reference)[reference.bins(l0)]
    assert (calibration.logit(s0) > thr).mean() == pytest.approx(0.05,
                                                                 abs=0.015)


def write_sample(path, rng, truth, alpha, beta, reads=600):
    codes = np.repeat(np.arange(len(truth)), reads)
    lab = rng.random(len(codes)) < truth[codes]
    scores, lengths = simulate(rng, len(codes), lab, alpha, beta)
    ids = [f'{path.stem}_{i}' for i in range(len(codes))]
    pd.DataFrame({'read_id': ids, 'mod_score': scores,
                  'mod_prediction': scores > 0.5,
                  'signal_len': lengths}).to_csv(path, index=False)
    pd.DataFrame({'read_id': ids, 'gene': [f'G{c}' for c in codes]}) \
        .to_csv(path.with_suffix('.tsv'), sep='\t', index=False)


def test_sample_kinetics_reference(reference, tmp_path):
    rng = np.random.default_rng(4)
    reference.save(tmp_path / 'r.npz')
    truth = np.array([0.05, 0.2, 0.5])
    write_sample(tmp_path / 's.csv', rng, truth, 0.3, 0.9, reads=3000)
    sample_kinetics.main([
        '--predictions', str(tmp_path / 's.csv'),
        '--assignments', str(tmp_path / 's.tsv'), '--feature', 'gene',
        '--tl', '2', '--reference', str(tmp_path / 'r.npz'),
        '--calibration-log', str(tmp_path / 'fit.json'),
        '--output', str(tmp_path / 'k.tsv')])
    k = pd.read_csv(tmp_path / 'k.tsv', sep='\t')
    for column in ('fraction_called', 'reads_effective',
                   'reads_labeled_effective', 'var_fraction_labeled'):
        assert column in k.columns
    assert np.allclose(k['fraction_labeled'], truth, atol=0.04)
    assert np.allclose(k['decay_rate'],
                       -np.log1p(-k['fraction_labeled']) / 2)
    assert (k['reads_effective'] < k['reads']).all()
    fit = json.load(open(tmp_path / 'fit.json'))
    assert fit['reads'] == 9000 and len(fit['labeled_share']) == 16


def test_needs_lengths(reference):
    predictions = pd.DataFrame({'read_id': ['a'], 'mod_score': [0.9],
                                'mod_prediction': [True]})
    assignments = pd.DataFrame({'read_id': ['a'], 'gene': ['G']})
    with pytest.raises(ValueError, match='signal_len'):
        kinetics.calibrated_counts(predictions, assignments, 'gene',
                                   reference)


def test_uncalibrated_tables_unchanged(tmp_path):
    """Without a reference, fraction_labeled is the called fraction and
    the decay test counts reads."""
    counts = pd.DataFrame({'gene': ['G1'], 'reads': [10],
                           'reads_labeled': [4], 'mean_score': [0.4]})
    out = kinetics.add_rates(counts, 2)
    assert out['fraction_labeled'][0] == out['fraction_called'][0] == 0.4


def test_differential_uses_effective_counts(reference, tmp_path):
    rng = np.random.default_rng(5)
    reference.save(tmp_path / 'r.npz')
    rows = []
    for i, (cond, scale) in enumerate([('A', 1), ('A', 1), ('B', 2),
                                       ('B', 2)]):
        truth = np.clip(np.array([0.05, 0.1, 0.2, 0.3]) * scale, 0, 0.9)
        p = tmp_path / f's{i}.csv'
        write_sample(p, rng, truth, rng.normal(0, 0.3), 0.9, reads=1500)
        sample_kinetics.main([
            '--predictions', str(p), '--assignments',
            str(p.with_suffix('.tsv')), '--feature', 'gene', '--tl', '3',
            '--reference', str(tmp_path / 'r.npz'),
            '--output', str(tmp_path / f'k{i}.tsv')])
        rows.append({'sample': f's{i}', 'condition': cond,
                     'path': str(tmp_path / f'k{i}.tsv')})
    sheet = pd.DataFrame(rows)
    long = kinetics.load_samples(sheet, tl=3)
    assert (long['reads_effective'] < long['reads']).all()
    rates = kinetics.sample_rates(long)
    decay = kinetics.decay_test(rates, 'A', 'B')
    # doubled labeled fractions: log2 fold change of the decay rate ~ 1+
    assert (decay['log2fc_decay_rate'] > 0.7).all()
    # mixing calibrated and uncalibrated tables is refused
    plain = pd.read_csv(tmp_path / 'k0.tsv', sep='\t') \
        .drop(columns=['reads_effective', 'reads_labeled_effective'])
    plain.to_csv(tmp_path / 'plain.tsv', sep='\t', index=False)
    sheet.loc[0, 'path'] = str(tmp_path / 'plain.tsv')
    with pytest.raises(ValueError, match='calibrated'):
        kinetics.load_samples(sheet, tl=3)


def test_build_reference_command(tmp_path):
    rng = np.random.default_rng(6)
    rows = []
    for run, kind, share, control in (('c1', 'unlabeled', 0.0, ''),
                                      ('l1', 'labeled', 0.85, 'c1')):
        scores, lengths = simulate(rng, 20000, share)
        ids = [f'{run}_{i}' for i in range(len(scores))]
        pd.DataFrame({'read_id': ids, 'mod_score': scores,
                      'mod_prediction': scores > 0.5}) \
            .to_csv(tmp_path / f'{run}.csv', index=False)
        pd.DataFrame({'read_id': ids, 'signal_len': lengths}) \
            .to_csv(tmp_path / f'{run}.len.tsv', sep='\t', index=False)
        # every other read assigned to a gene
        pd.DataFrame({'read_id': ids[::2], 'gene': 'G'}) \
            .to_csv(tmp_path / f'{run}.tsv', sep='\t', index=False)
        rows.append({'run': run, 'kind': kind, 'control': control,
                     'predictions': str(tmp_path / f'{run}.csv'),
                     'assignments': str(tmp_path / f'{run}.tsv'),
                     'lengths': str(tmp_path / f'{run}.len.tsv')})
    pd.DataFrame(rows).to_csv(tmp_path / 'runs.tsv', sep='\t', index=False)
    build_reference.main(['--runs', str(tmp_path / 'runs.tsv'),
                          '--output', str(tmp_path / 'ref.npz')])
    ref = calibration.Reference.load(tmp_path / 'ref.npz')
    assert ref.f1.shape == (16, len(calibration.GRID))

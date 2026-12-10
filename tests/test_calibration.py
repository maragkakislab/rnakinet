"""Tests of rnakinet.calibration and the calibrated commands on simulated
reads: logit scores normal per class, shifted for short reads (more false
positives and fewer true positives), and transformed per run."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from rnakinet import calibration, kinetics, provenance
from rnakinet.models import model_loader
from rnakinet.scripts import (annotate_reads, build_reference,
                              calibrate_reads, sample_kinetics)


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


@pytest.fixture
def models(reference, tmp_path):
    """A checkpoint (no reference), its copy with the reference, and
    another model's checkpoint with a reference."""
    state = {'state_dict': {'w': torch.arange(6.0).reshape(2, 3),
                            'b': torch.zeros(2)}}
    torch.save(state, tmp_path / 'plain.ckpt')
    model_loader.save_with_reference(state, reference, tmp_path / 'm.ckpt')
    other = {'state_dict': {'w': torch.ones(2, 3), 'b': torch.zeros(2)}}
    model_loader.save_with_reference(other, reference,
                                     tmp_path / 'other.ckpt')
    return tmp_path


def test_reference_arrays(reference):
    copy = calibration.Reference.from_arrays(reference.to_arrays())
    assert np.allclose(copy.f1, reference.f1)
    assert np.allclose(copy.edges, reference.edges)
    assert reference.n_bins == calibration.N_BINS


def test_checkpoint_reference(reference, models):
    plain = model_loader.load_checkpoint(models / 'plain.ckpt')
    with_ref = model_loader.load_checkpoint(models / 'm.ckpt')
    assert model_loader.checkpoint_reference(plain) is None
    ref = model_loader.checkpoint_reference(with_ref)
    assert np.allclose(ref.f0, reference.f0)
    # the reference does not change the weights' checksum
    assert provenance.weights_sha256(plain['state_dict']) == \
        provenance.weights_sha256(with_ref['state_dict'])
    other = model_loader.load_checkpoint(models / 'other.ckpt')
    assert provenance.weights_sha256(other['state_dict']) != \
        provenance.weights_sha256(plain['state_dict'])


def test_feature_fractions_known_densities():
    rng = np.random.default_rng(2)
    truth = np.array([0.0, 0.1, 0.3, 0.6, 1.0])
    codes = np.repeat(np.arange(5), 4000)
    lab = rng.random(len(codes)) < truth[codes]
    x = np.where(lab, rng.normal(1, 1, len(codes)),
                 rng.normal(-1, 1, len(codes)))

    def norm(v, m):
        return np.exp(-0.5 * (v - m) ** 2)

    f0, f1 = norm(x, -1), norm(x, 1)
    pi, var, n_eff, k_eff = calibration.feature_fractions(f0, f1, codes)
    assert np.allclose(pi, truth, atol=0.04)
    assert (n_eff > 0).all() and (n_eff < 4000).all()
    assert np.allclose(k_eff, pi * n_eff)
    assert np.all(var[1:4] > 0)
    # the same from the log-likelihood ratio alone
    from_llr = calibration.fractions_from_llr(np.log(f1 / f0), codes)
    for a, b in zip(from_llr, (pi, var, n_eff, k_eff)):
        assert np.allclose(a, b)


def test_feature_fractions_boundary():
    """Features whose reads all favor one state are estimated at
    exactly 0 or 1 (not 2^-50 or 1 - 2^-50): no decay rate or
    half-life; their effective counts keep weight."""
    llr = np.array([2.0, 1.5, 3.0,      # all more likely labeled
                    -2.0, -1.0, -3.0,   # all more likely unlabeled
                    2.0, -2.0, 0.5])    # mixed
    codes = np.repeat(np.arange(3), 3)
    pi, var, n_eff, k_eff = calibration.fractions_from_llr(llr, codes)
    assert pi[0] == 1 and pi[1] == 0 and 0 < pi[2] < 1
    assert (n_eff > 0).all()
    p = kinetics.fraction_labeled(k_eff, n_eff)
    assert p[0] == 1 and p[1] == 0
    assert np.isnan(kinetics.decay_rate(p, 3)[:2]).all()
    assert np.isnan(kinetics.half_life(p, 3)[:2]).all()


def test_edge_effective_reads():
    """Near 0 or 1 the effective reads follow the likelihood: a model
    certain of every read gives n_eff = reads, an imperfect one fewer,
    growing with depth (the old 0.5 / reads rule gave < 1 at any depth).
    For a feature truly at 0 the likelihood is flat there, so the bound
    and n_eff scale with sqrt(reads)."""
    certain = np.r_[np.full(40, -40.0), np.full(25, 40.0)]
    codes = np.r_[np.zeros(40, int), np.ones(25, int)]
    pi, _, n_eff, k_eff = calibration.fractions_from_llr(certain, codes)
    assert pi.tolist() == [0, 1]
    assert n_eff == pytest.approx([40, 25], rel=0.02)
    assert k_eff == pytest.approx([0, 25], rel=0.02)
    rng = np.random.default_rng(0)
    weights = []
    for reads in (30, 300):
        llr = rng.normal(-2, 2, reads)          # mostly unlabeled reads
        llr -= max(0, np.log(np.exp(llr).mean())) + 0.01  # keep pi at 0
        pi, _, n_eff, _ = calibration.fractions_from_llr(
            llr, np.zeros(reads, int))
        assert pi[0] == 0 and 1 < n_eff[0] < reads
        weights.append(n_eff[0])
    assert weights[1] > 2 * weights[0]          # 10x reads, ~sqrt(10)


def test_fit_run_recovers_fractions(reference):
    """A run on its own scale, features of known labeled fraction: the
    estimates are unbiased, raw called fractions are not."""
    rng = np.random.default_rng(3)
    truth = np.repeat([0.05, 0.1, 0.2, 0.4], 5)
    codes = np.repeat(np.arange(len(truth)), 1500)
    lab = rng.random(len(codes)) < truth[codes]
    scores, lengths = simulate(rng, len(codes), lab, 0.4, 0.85)
    fit = calibration.fit_run(reference, scores, lengths)
    llr = calibration.log_likelihood_ratio(reference, fit, scores, lengths)
    pi = calibration.fractions_from_llr(llr, codes)[0]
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


def scored_run(path, rng, truth, alpha, beta, sha256, reads=600,
               unassigned=300):
    """score-reads output (with its record) and an assignment table:
    reads per feature of known labeled fraction, plus unassigned reads
    (all unlabeled); every 10th read is outside the length limits
    (no score)."""
    codes = np.repeat(np.arange(len(truth)), reads)
    lab = np.r_[rng.random(len(codes)) < truth[codes],
                np.zeros(unassigned, bool)]
    scores, lengths = simulate(rng, len(lab), lab, alpha, beta)
    scores[::10] = np.nan
    ids = [f'{path.stem}_{i}' for i in range(len(lab))]
    pd.DataFrame({'read_id': ids, 'mod_score': scores,
                  'signal_len': lengths}).to_csv(path, index=False)
    if sha256:
        provenance.write_record(path, None, 'score_reads',
                                {'model_path': 'm.ckpt',
                                 'weights_sha256': sha256})
    assignments = path.with_suffix('.assign.tsv')
    pd.DataFrame({'read_id': ids[:len(codes)],
                  'gene': [f'G{c}' for c in codes]}) \
        .to_csv(assignments, sep='\t', index=False)
    return assignments


def sha(models, name='m.ckpt'):
    return provenance.weights_sha256(
        model_loader.load_checkpoint(models / name)['state_dict'])


def pipeline(models, preds, assignments, tl='2', extra=()):
    out = preds.with_suffix('')
    annotate_reads.main(['--reads', str(preds), '--assignments',
                         str(assignments), '--output', f'{out}.reads.tsv'])
    calibrate_reads.main(['--reads', f'{out}.reads.tsv', '--model-path',
                          str(models / 'm.ckpt'), '--output',
                          f'{out}.cal.tsv', *extra])
    sample_kinetics.main(['--reads', f'{out}.cal.tsv', '--feature', 'gene',
                          '--tl', tl, '--output', f'{out}.gene.tsv'])
    return pd.read_csv(f'{out}.gene.tsv', sep='\t')


def test_commands(models, tmp_path):
    rng = np.random.default_rng(4)
    truth = np.array([0.05, 0.2, 0.5])
    preds = tmp_path / 's.csv'
    assignments = scored_run(preds, rng, truth, 0.3, 0.9, sha(models),
                             reads=3000)
    k = pipeline(models, preds, assignments)
    for column in ('fraction_called', 'reads_effective',
                   'reads_labeled_effective', 'var_fraction_labeled'):
        assert column in k.columns
    assert np.allclose(k['fraction_labeled'], truth, atol=0.04)
    assert np.allclose(k['decay_rate'],
                       -np.log1p(-k['fraction_labeled']) / 2)
    assert (k['reads_effective'] < k['reads_scored']).all()
    # all reads count; a tenth are not scored
    assert (k['reads'] == 3000).all()
    assert (k['reads_scored'] == 2700).all()
    reads = kinetics.read_reads(tmp_path / 's.cal.tsv')
    assert len(reads) == 9300
    assert (reads['llr'].notna() == reads['mod_score'].notna()).all()
    record = json.load(open(tmp_path / 's.gene.tsv.json'))
    assert list(record) == ['score_reads', 'annotate_reads',
                            'calibrate_reads', 'sample_kinetics']
    fit = record['calibrate_reads']
    assert fit['reads_fitted'] == 8100 and fit['model_check'] == \
        'same weights'
    assert len(fit['labeled_share']) == 16


def test_model_check(models, tmp_path):
    rng = np.random.default_rng(5)
    preds = tmp_path / 'o.csv'
    assignments = scored_run(preds, rng, np.array([0.2, 0.3]), 0, 1,
                             sha(models, 'other.ckpt'))
    with pytest.raises(SystemExit, match='different model'):
        pipeline(models, preds, assignments)
    preds = tmp_path / 'n.csv'
    assignments = scored_run(preds, rng, np.array([0.2, 0.3]), 0, 1, None)
    with pytest.raises(SystemExit, match='no rnakinet-score-reads record'):
        pipeline(models, preds, assignments)
    k = pipeline(models, preds, assignments,
                 extra=['--skip-model-check'])
    assert len(k) == 2
    # a checkpoint without a reference cannot calibrate
    with pytest.raises(SystemExit, match='no score reference'):
        calibrate_reads.main(['--reads', str(tmp_path / 'n.reads.tsv'),
                              '--model-path', str(models / 'plain.ckpt'),
                              '--skip-model-check', '--output',
                              str(tmp_path / 'x.tsv')])


def test_differential_uses_effective_counts(models, tmp_path):
    rng = np.random.default_rng(6)
    rows = []
    for i, (cond, scale) in enumerate([('A', 1), ('A', 1), ('B', 2),
                                       ('B', 2)]):
        truth = np.clip(np.array([0.05, 0.1, 0.2, 0.3]) * scale, 0, 0.9)
        preds = tmp_path / f's{i}.csv'
        assignments = scored_run(preds, rng, truth, rng.normal(0, 0.3), 0.9,
                                 sha(models), reads=1500)
        pipeline(models, preds, assignments, tl='3')
        rows.append({'sample': f's{i}', 'condition': cond,
                     'path': str(tmp_path / f's{i}.gene.tsv')})
    sheet = pd.DataFrame(rows)
    long = kinetics.load_samples(sheet, tl=3)
    assert (long['reads_effective'] < long['reads_scored']).all()
    # --min-reads counts scored reads (1350 of each gene's 1500)
    assert kinetics.load_samples(sheet, tl=3, min_reads=1400).empty
    # kinetics tables without reads_scored (rnakinet < 3.0) are refused
    old = pd.read_csv(tmp_path / 's0.gene.tsv', sep='\t')
    old.drop(columns='reads_scored').to_csv(tmp_path / 'old.tsv',
                                             sep='\t', index=False)
    with pytest.raises(ValueError, match='reads_scored'):
        kinetics.load_samples(sheet.assign(path=str(tmp_path / 'old.tsv')),
                              tl=3)
    decay = kinetics.decay_test(kinetics.sample_rates(long), 'A', 'B')
    # doubled labeled fractions: log2 fold change of the decay rate ~ 1+
    assert (decay['log2fc_decay_rate'] > 0.7).all()
    # mixing calibrated and uncalibrated tables is refused
    sample_kinetics.main(['--reads', str(tmp_path / 's0.reads.tsv'),
                          '--feature', 'gene', '--tl', '3',
                          '--use-uncalibrated', '--output',
                          str(tmp_path / 'plain.tsv')])
    sheet.loc[0, 'path'] = str(tmp_path / 'plain.tsv')
    with pytest.raises(ValueError, match='calibrated'):
        kinetics.load_samples(sheet, tl=3)


def test_build_reference_command(models, tmp_path):
    rng = np.random.default_rng(7)
    rows = []
    for run, kind, share, control in (('c1', 'unlabeled', 0.0, ''),
                                      ('l1', 'labeled', 0.85, 'c1')):
        preds = tmp_path / f'{run}.csv'
        assignments = scored_run(preds, rng, np.array([share]), 0, 1,
                                 sha(models, 'plain.ckpt'), reads=20000)
        annotate_reads.main(['--reads', str(preds), '--assignments',
                             str(assignments), '--output',
                             str(tmp_path / f'{run}.reads.tsv')])
        rows.append({'run': run, 'kind': kind, 'control': control,
                     'reads': str(tmp_path / f'{run}.reads.tsv')})
    pd.DataFrame(rows).to_csv(tmp_path / 'runs.tsv', sep='\t', index=False)
    build_reference.main(['--model-path', str(models / 'plain.ckpt'),
                          '--runs', str(tmp_path / 'runs.tsv'),
                          '--output', str(tmp_path / 'built.ckpt')])
    built = model_loader.load_checkpoint(tmp_path / 'built.ckpt')
    ref = model_loader.checkpoint_reference(built)
    assert ref.f1.shape == (16, len(calibration.GRID))
    assert provenance.weights_sha256(built['state_dict']) == \
        sha(models, 'plain.ckpt')
    with pytest.raises(SystemExit, match='different model'):
        build_reference.main(['--model-path', str(models / 'other.ckpt'),
                              '--runs', str(tmp_path / 'runs.tsv'),
                              '--output', str(tmp_path / 'x.ckpt')])

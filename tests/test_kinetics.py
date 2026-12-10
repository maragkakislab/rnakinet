"""Tests of rnakinet.kinetics and the kinetics commands on small
synthetic inputs."""
import gzip
import json

import numpy as np
import pandas as pd
import pysam
import pytest

from rnakinet import kinetics
from rnakinet.scripts import annotate_reads, differential_kinetics
from rnakinet.scripts import sample_kinetics


def write_bam(path, reads):
    """reads: (read_id, reference index, flag)."""
    header = {'HD': {'VN': '1.6'},
              'SQ': [{'SN': 'ENST01.2', 'LN': 1000},
                     {'SN': 'ENST02.1', 'LN': 1000}]}
    with pysam.AlignmentFile(path, 'wb', header=header) as bam:
        for name, ref, flag in reads:
            a = pysam.AlignedSegment()
            a.query_name, a.query_sequence, a.flag = name, 'A' * 10, flag
            a.reference_id, a.reference_start = ref, 0
            a.cigarstring = '10M'
            bam.write(a)


@pytest.fixture
def sample(tmp_path):
    write_bam(tmp_path / 's.bam', [
        ('r1', 0, 0), ('r2', 0, 0), ('r3', 1, 0), ('r3', 0, 256),
        ('r4', 1, 2048), ('r5', 1, 4), ('r7', 1, 0)])
    # r7: outside the length limits, not scored
    pd.DataFrame({
        'read_id': ['r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7'],
        'mod_score': [.9, .2, .7, .9, .9, .9, np.nan],
        'signal_len': [20000] * 6 + [6000],
    }).to_csv(tmp_path / 'p.csv', index=False)
    # unversioned ids: matched without the BAM's versions
    pd.DataFrame({'transcript': ['ENST01', 'ENST02'],
                  'gene': ['G1', 'G1'], 'gene_name': ['A', 'A'],
                  'other': [1, 2]}).to_csv(tmp_path / 't.tsv', sep='\t',
                                           index=False)
    return tmp_path


def test_rate_functions():
    p = np.array([0, 0.5, 1])
    k = kinetics.decay_rate(p, 2)
    assert np.isnan(k[0]) and k[1] == pytest.approx(np.log(2) / 2)
    assert np.isnan(k[2])
    assert np.isnan(kinetics.decay_rate_variance(p, 10, 2)[[0, 2]]).all()
    hl = kinetics.half_life(p, 2)
    assert np.isnan(hl[0]) and hl[1] == pytest.approx(2) and np.isnan(hl[2])
    assert kinetics.decay_rate_variance(0.5, 10, 2) == pytest.approx(
        0.5 / (10 * 4 * 0.5))
    assert kinetics.synthesis_rate(0.5, 100, 2) == pytest.approx(
        100 * np.log(2) / 2)
    assert np.isnan(kinetics.fraction_labeled([1], [0])[0])


def test_assign_genes(sample):
    reads = kinetics.assign_genes(
        kinetics.read_alignments(sample / 's.bam'),
        kinetics.read_transcript_gene_table(sample / 't.tsv'))
    # r3's secondary, r4 supplementary only, r5 unmapped
    assert sorted(reads['read_id']) == ['r1', 'r2', 'r3', 'r7']
    assert list(reads.columns) == ['read_id', 'transcript', 'gene',
                                   'gene_name']
    assert (reads['gene'] == 'G1').all()


def annotated(sample):
    return kinetics.annotate_reads(
        kinetics.read_predictions(sample / 'p.csv'),
        kinetics.assign_genes(
            kinetics.read_alignments(sample / 's.bam'),
            kinetics.read_transcript_gene_table(sample / 't.tsv')))


def test_annotate(sample):
    reads = annotated(sample)
    # every read, scored or not (r7); r4-r6 not assigned
    assert reads['read_id'].tolist() == ['r1', 'r2', 'r3', 'r4', 'r5', 'r6',
                                         'r7']
    assert reads['assigned'].tolist() == [True] * 3 + [False] * 3 + [True]
    assert list(reads.columns) == ['read_id', 'transcript', 'gene',
                                   'gene_name', 'mod_score', 'signal_len',
                                   'assigned']


def test_counts(sample):
    reads = annotated(sample)
    tx = kinetics.add_rates(kinetics.count_reads(reads, 'transcript',
                                                 calibrated=False), 2)
    assert list(tx.columns) == ['transcript', 'gene', 'gene_name', 'reads',
                                'reads_scored', 'reads_labeled',
                                'mean_score', 'fraction_called',
                                'fraction_labeled', 'decay_rate',
                                'half_life']
    assert tx['decay_rate'].iloc[0] == pytest.approx(np.log(2) / 2)
    # all reads for expression; fractions from the scored ones
    assert tx['reads'].tolist() == [2, 2]
    assert tx['reads_scored'].tolist() == [2, 1]
    assert tx['mean_score'].iloc[1] == pytest.approx(0.7)
    assert tx['half_life'].iloc[0] == pytest.approx(2)
    assert np.isnan(tx['half_life'].iloc[1])
    # transcript has two values for G1: not kept
    gene = kinetics.add_rates(kinetics.count_reads(reads, 'gene',
                                                   calibrated=False), 2)
    assert gene[['gene', 'gene_name', 'reads', 'reads_scored',
                 'reads_labeled']].values.tolist() == [['G1', 'A', 4, 3, 2]]
    with pytest.raises(ValueError, match='feature'):
        kinetics.count_reads(reads, 'exon', calibrated=False)
    with pytest.raises(ValueError, match='llr'):
        kinetics.count_reads(reads, 'gene')


def test_any_feature(tmp_path):
    preds = pd.DataFrame({'read_id': ['a', 'b', 'c', 'd'],
                          'mod_score': [.9, .1, .8, .9],
                          'signal_len': [20000] * 4})
    # e.g. genes from featureCounts on a genome alignment; d unassigned
    pd.DataFrame({'read_id': ['a', 'b', 'c', 'd'],
                  'locus': ['L1', 'L1', 'L2', None]}).to_csv(
        tmp_path / 'a.tsv', sep='\t', index=False)
    reads = kinetics.annotate_reads(
        preds, kinetics.read_assignments(tmp_path / 'a.tsv'))
    assert reads['assigned'].tolist() == [True, True, True, False]
    counts = kinetics.count_reads(reads, 'locus', calibrated=False)
    assert counts.values.tolist() == [['L1', 2, 2, 1, 0.5],
                                      ['L2', 1, 1, 1, 0.8]]
    pd.DataFrame({'read_id': ['a', 'a'], 'gene': ['G1', 'G2']}).to_csv(
        tmp_path / 'dup.tsv', sep='\t', index=False)
    with pytest.raises(ValueError, match='more than once'):
        kinetics.read_assignments(tmp_path / 'dup.tsv')


def test_old_predictions(tmp_path):
    """Tables of rnakinet < 3.0 (old score column, or no signal_len) lack
    the reads that were not scored: refused."""
    pd.DataFrame({'read_id': ['a'], '5eu_mod_score': [0.7],
                  '5eu_modified_prediction': [True]}).to_csv(
        tmp_path / 'old.csv', index=False)
    pd.DataFrame({'read_id': ['a'], 'mod_score': [0.7]}).to_csv(
        tmp_path / 'nolen.csv', index=False)
    for name in ('old.csv', 'nolen.csv'):
        with pytest.raises(ValueError, match='rnakinet < 3.0'):
            kinetics.read_predictions(tmp_path / name)


def test_bad_table(sample):
    pd.DataFrame({'tx': ['a'], 'gene': ['b']}).to_csv(
        sample / 'bad.tsv', sep='\t', index=False)
    with pytest.raises(ValueError, match='transcript'):
        kinetics.read_transcript_gene_table(sample / 'bad.tsv')
    with pytest.raises(ValueError, match='read_id'):
        kinetics.read_assignments(sample / 'bad.tsv')


def test_commands(sample, capsys):
    annotate_reads.main([
        '--reads', str(sample / 'p.csv'),
        '--transcriptome-bam', str(sample / 's.bam'),
        '--transcript-gene-table', str(sample / 't.tsv'),
        '--output', str(sample / 'reads.tsv')])
    err = capsys.readouterr().err
    assert '4 of 7 reads assigned (57.1%); 6 scored' in err
    assert 'only' not in err                     # above 50% assigned
    for feature in ('transcript', 'gene'):
        sample_kinetics.main([
            '--reads', str(sample / 'reads.tsv'), '--feature', feature,
            '--tl', '2', '--use-uncalibrated',
            '--output', str(sample / f'{feature}.tsv')])
    assert len(pd.read_csv(sample / 'gene.tsv', sep='\t')) == 1
    assert len(pd.read_csv(sample / 'transcript.tsv', sep='\t')) == 2
    record = json.load(open(sample / 'gene.tsv.json'))
    assert set(record) == {'annotate_reads', 'sample_kinetics'}
    assert record['sample_kinetics']['calibrated'] is False
    for extra in (['--feature', 'exon', '--use-uncalibrated'],
                  ['--feature', 'gene']):           # no llr
        with pytest.raises(SystemExit):
            sample_kinetics.main([
                '--reads', str(sample / 'reads.tsv'), '--tl', '2',
                '--output', str(sample / 'x.tsv')] + extra)


def test_gtf(tmp_path):
    gtf = tmp_path / 'a.gtf.gz'
    with gzip.open(gtf, 'wt') as f:
        f.write('#!genome-build x\n')
        f.write('1\tE\tgene\t1\t9\t.\t+\t.\tgene_id "G1"; gene_name "A";\n')
        f.write('1\tE\ttranscript\t1\t9\t.\t+\t.\tgene_id "G1"; '
                'transcript_id "T1"; transcript_version "3"; '
                'gene_name "A";\n')
        f.write('1\tE\texon\t1\t9\t.\t+\t.\tgene_id "G1"; '
                'transcript_id "T1"; transcript_version "3";\n')
        f.write('1\tG\texon\t1\t9\t.\t+\t.\tgene_id "G2.1"; '
                'transcript_id "T2.5"; gene_name "B";\n')
    t = kinetics.read_gtf(gtf)
    assert t.values.tolist() == [['T1.3', 'G1', 'A'], ['T2.5', 'G2.1', 'B']]


def simulate(tmp_path, tl_in_sheet):
    rng = np.random.default_rng(0)
    n_ids, rows = 200, []
    hl = rng.lognormal(np.log(3), 0.5, n_ids)
    mu = rng.lognormal(4, 0.8, n_ids)
    for sample, condition in [('B1', 'b'), ('B2', 'b'), ('B3', 'b'),
                              ('T1', 't'), ('T2', 't'), ('T3', 't')]:
        h = hl * (2 if condition == 't' else 1)
        n = rng.poisson(mu) + 5
        k = rng.binomial(n, 1 - 2 ** (-3 / h))
        pd.DataFrame({'gene': [f'G{i}' for i in range(n_ids)],
                      'reads': n, 'reads_scored': n,
                      'reads_labeled': k}).to_csv(
            tmp_path / f'{sample}.tsv', sep='\t', index=False)
        rows.append({'sample': sample, 'condition': condition,
                     'path': str(tmp_path / f'{sample}.tsv')})
    sheet = pd.DataFrame(rows)
    if tl_in_sheet:
        sheet['tl'] = 3.0
    sheet.to_csv(tmp_path / 'sheet.tsv', sep='\t', index=False)
    return tmp_path / 'sheet.tsv'


def test_differential(tmp_path):
    sheet = kinetics.read_sample_sheet(simulate(tmp_path, True))
    comparison = kinetics.differential_kinetics(sheet, 'b', 't', n_cpus=1)
    # half-lives doubled in t: decay rate log2 fold change about -1
    assert comparison['log2fc_decay_rate'].median() == pytest.approx(
        -1, abs=0.1)
    assert list(comparison.columns[:2]) == ['gene', 'comparison']
    for quantity in ('expression', 'decay_rate', 'synthesis_rate'):
        for stat in ('log2fc', 'var_log2fc', 'p', 'padj'):
            assert f'{stat}_{quantity}' in comparison.columns
        if quantity != 'expression':
            assert f'{quantity}_baseline' in comparison.columns
    # model rates per condition match the fold change; half-lives too
    ratio = (comparison['decay_rate_treatment']
             / comparison['decay_rate_baseline'])
    assert np.log2(ratio).to_numpy() == pytest.approx(
        comparison['log2fc_decay_rate'].to_numpy(), nan_ok=True)
    assert comparison['half_life_treatment'].to_numpy() == pytest.approx(
        (np.log(2) / comparison['decay_rate_treatment']).to_numpy(),
        nan_ok=True)



def test_differential_needs_tl(tmp_path):
    sheet = kinetics.read_sample_sheet(simulate(tmp_path, False))
    with pytest.raises(ValueError, match='labeling time'):
        kinetics.load_samples(sheet)
    assert (kinetics.load_samples(sheet, tl=3)['tl'] == 3).all()


def test_differential_command(tmp_path):
    differential_kinetics.main([
        '--samples', str(simulate(tmp_path, False)), '--tl', '3',
        '--baseline', 'b', '--treatment', 't', '--n-cpus', '1',
        '--output-comparison', str(tmp_path / 'c.tsv')])
    assert len(pd.read_csv(tmp_path / 'c.tsv', sep='\t')) == 200


def test_bh():
    p = pd.Series([0.01, np.nan, 0.04, 0.03])
    adj = kinetics.bh(p)
    assert np.isnan(adj[1])
    assert adj[[0, 2, 3]].tolist() == pytest.approx([0.03, 0.04, 0.04])


def test_norm_scales_size_factors(tmp_path):
    """Doubling a condition's norm adds 1 to the log2 fold changes of
    expression and synthesis, not decay."""
    sheet = kinetics.read_sample_sheet(simulate(tmp_path, True))
    plain = kinetics.differential_kinetics(sheet, 'b', 't', n_cpus=1)
    sheet['norm'] = np.where(sheet['condition'] == 't', 2.0, 1.0)
    scaled = kinetics.differential_kinetics(sheet, 'b', 't', n_cpus=1)
    shift = lambda c: (scaled[c] - plain[c]).median()
    assert shift('log2fc_synthesis_rate') == pytest.approx(1, abs=0.02)
    assert shift('log2fc_expression') == pytest.approx(1, abs=0.02)
    assert shift('log2fc_decay_rate') == pytest.approx(0, abs=1e-12)


def test_fit_decay_rate():
    """Exact expected counts, mixed labeling times: the rate, a perfect
    fit, and the variance of log k = 1 / its Fisher information."""
    k = np.array([[0.2], [0.05]])                     # per hour, 2 ids
    tl = np.array([1.0, 2.0, 4.0])
    n = np.full((2, 3), 1e6)
    mu = -np.expm1(-k * tl)
    rate, var, deviance, chi2 = kinetics.fit_decay_rate(n * mu, n, tl)
    assert rate == pytest.approx(k[:, 0], rel=1e-8)
    assert deviance == pytest.approx([0, 0], abs=1e-8)
    assert chi2 == pytest.approx([0, 0], abs=1e-8)
    info = (n * (k * tl) ** 2 * (1 - mu) / mu).sum(1)
    assert var == pytest.approx(1 / info, rel=1e-8)


def test_fit_decay_rate_boundary():
    """All labeled: rate inf; none (or 4e-16 of the reads, an old
    calibrated 0): rate 0; both fit exactly, without variance or numpy
    warnings."""
    n = np.full((4, 3), 50.0)
    y = np.array([[50, 50, 50], [0, 0, 0], [4e-16 * 50] * 3,
                  [10, 12, 9]], dtype=float)
    with np.errstate(all='raise'):
        rate, var, deviance, chi2 = kinetics.fit_decay_rate(y, n, 2.0)
    assert rate[0] == np.inf and rate[1] == 0 and rate[2] == 0
    assert np.isnan(var[:3]).all() and (deviance[:3] == 0).all()
    assert (chi2[:3] == 0).all()
    assert np.isfinite([rate[3], var[3], deviance[3], chi2[3]]).all()


def test_decay_test_boundary():
    """A condition whose reads are all labeled or all unlabeled is
    tested by the drop in deviance, whatever the read depths: all
    labeled in both is no change (p 1), none against some labeled is.
    That condition's rate and the fold change are empty. Elsewhere the
    F statistic is close to the Wald statistic."""
    from scipy.stats import chi2 as chi2_dist
    from scipy.stats import f as f_dist

    rng = np.random.default_rng(0)
    samples = [('b', 1), ('b', 2), ('b', 3), ('t', 1), ('t', 2), ('t', 3)]
    genes = {f'bg{g}': None for g in range(50)}
    genes.update({'zero': (10, 0), 'zero_old': (10, 4e-16),
                  'saturated': (1, 1), 'one_sample_zero': (10, 10)})
    rows = []
    for i, (cond, rep) in enumerate(samples):
        for gene, spec in genes.items():
            n = 200.0 if cond == 'b' else 50.0
            if spec is None:
                k = float(rng.binomial(int(n), 0.3))
            elif gene == 'saturated':
                k = n
            elif gene == 'one_sample_zero' and (cond, rep) == ('t', 1):
                k = 0.0
            else:
                k = n * (spec[0] / 40 if cond == 'b' else spec[1] / 40)
            rows.append({'sample': f'{cond}{rep}', 'condition': cond,
                         'gene': gene, 'reads': int(n),
                         'reads_scored': int(n), 'reads_labeled': int(k),
                         'reads_effective': n,
                         'reads_labeled_effective': k,
                         'tl': 2.0, 'norm': 1.0})
    long = pd.DataFrame(rows)
    with np.errstate(all='raise'):
        d = kinetics.decay_test(long, 'b', 't')
    for gene in ('zero', 'zero_old'):
        assert d.loc[gene, 'p_decay_rate'] < 1e-6
        assert np.isnan(d.loc[gene, ['log2fc_decay_rate',
                                     'var_log2fc_decay_rate',
                                     'decay_rate_treatment']]).all()
        assert d.loc[gene, 'decay_rate_baseline'] == pytest.approx(
            -np.log1p(-0.25) / 2)
        assert d.loc[gene, 'fraction_labeled_treatment'] == 0
        assert d.loc[gene, 'df_decay_rate'] == pytest.approx(
            d.loc['bg0', 'df_decay_rate'] - 2)
    assert d.loc['saturated', 'p_decay_rate'] == 1
    assert (d.loc['saturated', ['fraction_labeled_baseline',
                                'fraction_labeled_treatment']] == 1).all()
    assert np.isnan(d.loc['saturated', 'log2fc_decay_rate'])
    tested = d.drop(['zero', 'zero_old', 'saturated'])
    assert np.isfinite(tested[['log2fc_decay_rate', 'p_decay_rate',
                               'dispersion_decay_rate']]).all().all()
    assert d.loc['one_sample_zero', 'fraction_labeled_treatment'] == \
        pytest.approx(10 / 40 * 2 / 3)
    bg = d.loc[d.index.str.startswith('bg')]
    wald = bg['log2fc_decay_rate'] ** 2 / bg['var_log2fc_decay_rate']
    df = bg['df_decay_rate'].to_numpy()
    f = np.where(np.isfinite(df),
                 f_dist.isf(bg['p_decay_rate'], 1,
                            np.where(np.isfinite(df), df, 1)),
                 chi2_dist.isf(bg['p_decay_rate'], 1))
    # the same to first order; at 50-200 reads they differ by up to ~10%
    big = (wald > 1).to_numpy()
    assert f[big] == pytest.approx(wald.to_numpy()[big], rel=0.15)


def test_squeeze_var():
    rng = np.random.default_rng(0)
    df = 4
    var = rng.chisquare(df, 5000) / df * 2.0          # sampling only
    post, d0, s0 = kinetics.squeeze_var(var, df)
    assert s0 == pytest.approx(2.0, rel=0.1)
    assert d0 > 50 or np.isinf(d0)
    spread = rng.lognormal(0, 1, 5000) * rng.chisquare(df, 5000) / df
    post, d0, _ = kinetics.squeeze_var(spread, df)
    assert np.isfinite(d0) and post.std() < spread.std()


def test_squeeze_var_trend():
    """A prior level that rises with a covariate is recovered by the
    trend; without it, high-covariate variances are pulled down."""
    rng = np.random.default_rng(1)
    df = 4
    x = rng.uniform(0, 3, 5000)
    level = 1 + np.exp(x)                       # e.g. 1 + v n g(mu)
    var = level * rng.chisquare(df, 5000) / df
    post, d0, s0 = kinetics.squeeze_var(var, df, covariate=x)
    assert d0 > 50 or np.isinf(d0)
    assert s0 == pytest.approx(level, rel=0.15)
    # ids without a variance get the prior at their covariate
    _, _, s0_missing = kinetics.squeeze_var(
        np.where(x > 2.9, np.nan, var), df, covariate=x)
    assert s0_missing[x > 2.9] == pytest.approx(level[x > 2.9], rel=0.2)
    _, _, flat = kinetics.squeeze_var(var, df)
    assert flat < level[x > 2.5].min()

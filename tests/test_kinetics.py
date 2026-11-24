"""Tests of rnakinet.kinetics and the kinetics commands on small
synthetic inputs."""
import gzip

import numpy as np
import pandas as pd
import pysam
import pytest

from rnakinet import kinetics
from rnakinet.scripts import differential_kinetics, sample_kinetics
from rnakinet.scripts import transcript_gene_table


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
    pd.DataFrame({
        'read_id': ['r1', 'r2', 'r3', 'r4', 'r5', 'r6'],
        'mod_score': [.9, .2, .7, .9, .9, .9],
        'mod_prediction': [True, False, True, True, True, True],
    }).to_csv(tmp_path / 'p.csv', index=False)
    # unversioned ids: matched without the BAM's versions
    pd.DataFrame({'transcript': ['ENST01', 'ENST02'],
                  'gene': ['G1', 'G1'], 'gene_name': ['A', 'A'],
                  'other': [1, 2]}).to_csv(tmp_path / 't.tsv', sep='\t',
                                           index=False)
    return tmp_path


def test_rate_functions():
    p = np.array([0, 0.5, 1])
    assert np.allclose(kinetics.decay_rate(p, 2)[:2], [0, np.log(2) / 2])
    assert np.isnan(kinetics.decay_rate(p, 2)[2])
    hl = kinetics.half_life(p, 2)
    assert np.isnan(hl[0]) and hl[1] == pytest.approx(2) and np.isnan(hl[2])
    assert kinetics.decay_rate_variance(0.5, 10, 2) == pytest.approx(
        0.5 / (10 * 4 * 0.5))
    assert kinetics.synthesis_rate(0.5, 100, 2) == pytest.approx(
        100 * np.log(2) / 2)
    assert np.isnan(kinetics.fraction_labeled([1], [0])[0])


def test_counts(sample):
    reads = kinetics.assign_reads(
        kinetics.read_predictions(sample / 'p.csv'),
        kinetics.read_alignments(sample / 's.bam'),
        kinetics.read_transcript_gene_table(sample / 't.tsv'))
    # r3's secondary, r4 supplementary only, r5 unmapped, r6 not aligned,
    # r7 not predicted
    assert sorted(reads['read_id']) == ['r1', 'r2', 'r3']
    assert (reads['gene'] == 'G1').all()
    tx = kinetics.add_rates(kinetics.count_reads(reads), 2)
    assert list(tx.columns) == ['transcript', 'gene', 'gene_name', 'reads',
                                'reads_labeled', 'mean_score',
                                'fraction_labeled', 'decay_rate',
                                'half_life']
    assert tx['decay_rate'].iloc[0] == pytest.approx(np.log(2) / 2)
    assert tx['reads'].tolist() == [2, 1]
    assert tx['half_life'].iloc[0] == pytest.approx(2)
    assert np.isnan(tx['half_life'].iloc[1])
    gene = kinetics.add_rates(kinetics.count_reads(reads, 'gene'), 2)
    assert gene[['gene', 'gene_name', 'reads', 'reads_labeled']].values \
        .tolist() == [['G1', 'A', 3, 2]]


def test_threshold(sample):
    preds = kinetics.read_predictions(sample / 'p.csv', threshold=0.8)
    assert preds['mod_prediction'].tolist() == [True, False, False, True,
                                                True, True]


def test_bad_table(sample):
    pd.DataFrame({'tx': ['a'], 'gene': ['b']}).to_csv(
        sample / 'bad.tsv', sep='\t', index=False)
    with pytest.raises(ValueError, match='transcript'):
        kinetics.read_transcript_gene_table(sample / 'bad.tsv')


def test_sample_kinetics_command(sample, capsys):
    sample_kinetics.main([
        '--predictions', str(sample / 'p.csv'),
        '--transcriptome-bam', str(sample / 's.bam'), '--tl', '2',
        '--transcript-gene-table', str(sample / 't.tsv'),
        '--output-transcript', str(sample / 'tx.tsv'),
        '--output-gene', str(sample / 'g.tsv')])
    err = capsys.readouterr().err
    assert '3 reads used' in err and 'aligned reads have no' in err
    assert 'over 5%' in err          # r7: 1 of 4 aligned reads
    assert len(pd.read_csv(sample / 'g.tsv', sep='\t')) == 1
    with pytest.raises(SystemExit):
        sample_kinetics.main([
            '--predictions', str(sample / 'p.csv'),
            '--transcriptome-bam', str(sample / 's.bam'), '--tl', '2',
            '--output-transcript', str(sample / 'x.tsv'),
            '--output-gene', str(sample / 'y.tsv')])


def test_gtf_table(tmp_path):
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
    transcript_gene_table.main(['--gtf', str(gtf), '--output',
                                str(tmp_path / 't.tsv')])
    t = pd.read_csv(tmp_path / 't.tsv', sep='\t')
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
                      'reads': n, 'reads_labeled': k}).to_csv(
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
    rates, comparison = kinetics.differential_kinetics(sheet, 'b', 't',
                                                       n_cpus=1)
    # half-lives doubled in t: decay rate log2 fold change about -1
    assert comparison['log2fc_decay_rate'].median() == pytest.approx(
        -1, abs=0.1)
    assert list(rates.columns) == ['gene', 'condition', 'decay_rate',
                                   'sd_decay_rate', 'half_life',
                                   'synthesis_rate', 'sd_synthesis_rate']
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
    assert len(rates) == 2 * len(comparison)


def test_differential_needs_tl(tmp_path):
    sheet = kinetics.read_sample_sheet(simulate(tmp_path, False))
    with pytest.raises(ValueError, match='labeling time'):
        kinetics.load_samples(sheet)
    assert (kinetics.load_samples(sheet, tl=3)['tl'] == 3).all()


def test_differential_command(tmp_path):
    differential_kinetics.main([
        '--samples', str(simulate(tmp_path, False)), '--tl', '3',
        '--baseline', 'b', '--treatment', 't', '--n-cpus', '1',
        '--output-rates', str(tmp_path / 'r.tsv'),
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
    _, plain = kinetics.differential_kinetics(sheet, 'b', 't', n_cpus=1)
    sheet['norm'] = np.where(sheet['condition'] == 't', 2.0, 1.0)
    _, scaled = kinetics.differential_kinetics(sheet, 'b', 't', n_cpus=1)
    shift = lambda c: (scaled[c] - plain[c]).median()
    assert shift('log2fc_synthesis_rate') == pytest.approx(1, abs=0.02)
    assert shift('log2fc_expression') == pytest.approx(1, abs=0.02)
    assert shift('log2fc_decay_rate') == pytest.approx(0, abs=1e-12)


def test_decay_glm_recovers_fold_change():
    """Exact expected counts, mixed labeling times: b1 = ln 2."""
    k = np.array([[0.2], [0.05]])                     # per hour, 2 ids
    tl = np.array([1.0, 2.0, 4.0, 1.0, 2.0, 4.0])
    treated = np.array([0, 0, 0, 1, 1, 1])
    rate = k * np.where(treated == 1, 2.0, 1.0)
    n = np.full((2, 6), 1e6)
    y = n * -np.expm1(-rate * tl)
    b0, b1, var, dispersion, ok = kinetics.fit_decay_glm(y, n, tl,
                                                         treated)
    assert np.exp(b0) == pytest.approx(k[:, 0], rel=1e-6)
    assert ok.all()
    assert b1 == pytest.approx([np.log(2)] * 2, rel=1e-6)
    assert dispersion == pytest.approx([0, 0], abs=1e-6)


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

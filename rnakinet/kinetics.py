"""Synthesis and decay rates per sample, and their differences between
two conditions.

Input: rnakinet-predict-halflives tables (one per sample, transcript or
gene level) and a sample sheet. For each transcript or gene and sample,
with p the fraction of reads labeled during tl hours, n its reads and
N its DESeq2-normalized reads (times the sample's `norm` factor, e.g. a
cell count, if given):
    decay rate      k = -ln(1 - p) / tl
    synthesis rate  s = N k
    half-life       ln(2) / k
with binomial variances by the delta method,
    var(k) = p / (n tl^2 (1 - p)),  var(s) = N^2 var(k).
Between conditions: log2 ratio of the mean rates, its variance by the
delta method from the per-sample variances, a two-sided Wald test and
Benjamini-Hochberg adjustment; and the DESeq2 test of the read counts.
The variances are within-sample (binomial) only: differences between
replicates do not enter the test.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm as normal


def read_sample_sheet(path):
    """Tab-separated, columns sample, condition, path (a
    rnakinet-predict-halflives table) and optionally norm (a per-sample
    factor the normalized counts are multiplied by, e.g. cell counts)."""
    sheet = pd.read_csv(path, sep='\t', dtype={'sample': str,
                                               'condition': str})
    missing = {'sample', 'condition', 'path'} - set(sheet.columns)
    if missing:
        raise ValueError(f'{path}: missing column(s) {sorted(missing)}')
    if sheet['sample'].duplicated().any():
        raise ValueError(f'{path}: duplicated sample names')
    return sheet


def id_column(table):
    """'transcript' for transcript tables, 'gene' for gene tables."""
    for column in ('transcript', 'gene'):
        if column in table.columns:
            return column
    raise ValueError('table has neither a transcript nor a gene column')


def read_tables(sheet, min_reads):
    """Long table: id, sample, reads, reads_labeled; rows with fewer than
    min_reads reads are dropped. Returns it and the id column name."""
    tables = []
    level = None
    for row in sheet.itertuples():
        t = pd.read_csv(row.path, sep='\t', dtype={'transcript': str,
                                                   'gene': str})
        column = id_column(t)
        if level is None:
            level = column
        elif column != level:
            raise ValueError(f'{row.path}: {column} table, expected '
                             f'{level} tables for all samples')
        t = t[[level, 'reads', 'reads_labeled']].copy()
        t['sample'] = row.sample
        tables.append(t[t['reads'] >= min_reads])
    return pd.concat(tables, ignore_index=True), level


def deseq(counts, metadata, baseline, treatment, n_cpus=None):
    """DESeq2 (pydeseq2) on a samples x ids count matrix with design
    ~condition: normalized counts (same shape) and the results of
    treatment vs baseline (one row per id)."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    dds = DeseqDataSet(counts=counts, metadata=metadata,
                       design='~condition', quiet=True, n_cpus=n_cpus)
    dds.deseq2()
    stats = DeseqStats(dds, contrast=['condition', treatment, baseline],
                       quiet=True, n_cpus=n_cpus)
    stats.summary()
    normed = pd.DataFrame(dds.layers['normed_counts'], index=counts.index,
                          columns=counts.columns)
    return normed, stats.results_df


def sample_rates(df, tl):
    """Adds p, decay and synthesis rates, half-life and variances. Rates
    are NaN where p = 1 (all reads labeled)."""
    df = df.copy()
    p = df['reads_labeled'] / df['reads']
    p = p.where(p < 1)
    df['fraction_labeled'] = p
    df['decayrate'] = -np.log1p(-p) / tl
    df['synth'] = df['total_reads'] * df['decayrate']
    with np.errstate(divide='ignore'):
        df['half_life'] = np.log(2) / df['decayrate']
    df['half_life'] = df['half_life'].replace(np.inf, np.nan)
    df['var_decayrate'] = p / (df['reads'] * tl ** 2 * (1 - p))
    df['var_synth'] = df['total_reads'] ** 2 * df['var_decayrate']
    return df


def log2_ratio_test(df, value, variance, is_treatment):
    """Per id (df's index level 0 groups): log2(mean over treatment /
    mean over baseline) of `value`, its delta-method variance from the
    per-sample `variance`, and the two-sided Wald p-value."""
    g = df.assign(
        t_value=df[value].where(is_treatment),
        b_value=df[value].where(~is_treatment),
    ).groupby(level=0)
    sum_t, sum_b = g['t_value'].sum(min_count=1), g['b_value'].sum(
        min_count=1)
    mean_t, mean_b = g['t_value'].mean(), g['b_value'].mean()
    # d log2(mean_T / mean_B) / d x_i = +-1 / (sum over the condition ln 2)
    weight = np.where(is_treatment,
                      1 / sum_t.reindex(df.index.get_level_values(0)),
                      -1 / sum_b.reindex(df.index.get_level_values(0)))
    weight = weight / np.log(2)
    var = (pd.Series(weight ** 2 * df[variance].values, index=df.index)
           .groupby(level=0).sum(min_count=1))
    with np.errstate(divide='ignore', invalid='ignore'):
        log2fc = np.log2(mean_t / mean_b)
    log2fc = log2fc.replace([np.inf, -np.inf], np.nan)
    # undefined where a sample has all its reads labeled: that condition's
    # mean, and the comparison
    missing = df[value].isna()
    undefined_t = (missing & is_treatment).groupby(level=0).any()
    undefined_b = (missing & ~is_treatment).groupby(level=0).any()
    mean_t, mean_b = mean_t.mask(undefined_t), mean_b.mask(undefined_b)
    log2fc = log2fc.mask(undefined_t | undefined_b)
    var = var.mask(log2fc.isna())
    p = 2 * normal.sf(np.abs(log2fc / np.sqrt(var)))
    return log2fc, var, pd.Series(p, index=log2fc.index), mean_t, mean_b


def bh(p):
    """Benjamini-Hochberg adjusted p-values; NaN stays NaN and is not
    counted."""
    p = pd.Series(p, dtype=float)
    ok = p.dropna()
    n = len(ok)
    if n == 0:
        return p
    order = ok.sort_values(ascending=False)
    ranks = np.arange(n, 0, -1)
    adjusted = np.minimum.accumulate(order.values * n / ranks)
    out = pd.Series(np.minimum(adjusted, 1), index=order.index)
    return out.reindex(p.index)


def differential_kinetics(sheet, tl, baseline, treatment, min_reads=1,
                          n_cpus=None):
    """Rates table (mean and SD per id and condition, baseline and
    treatment) and comparison table (treatment vs baseline, one row per
    id). DESeq2 uses all samples in the sheet."""
    for condition in (baseline, treatment):
        if condition not in set(sheet['condition']):
            raise ValueError(f'no sample of condition {condition!r}')
    long, level = read_tables(sheet, min_reads)

    # ids with reads (>= min_reads) in every sample
    counts = long.pivot(index='sample', columns=level, values='reads')
    counts = counts.loc[sheet['sample']].dropna(axis=1).astype(int)
    if counts.shape[1] == 0:
        raise ValueError(f'no {level} has >= {min_reads} reads in every '
                         'sample')
    metadata = sheet.set_index('sample')[['condition']]
    normed, de = deseq(counts, metadata, baseline, treatment, n_cpus)

    df = long[long[level].isin(counts.columns)]
    df = df.merge(sheet[['sample', 'condition']
                        + (['norm'] if 'norm' in sheet else [])],
                  on='sample')
    df = df[df['condition'].isin([baseline, treatment])]
    n_norm = normed.stack().rename('n_norm').reset_index()
    n_norm.columns = ['sample', level, 'n_norm']
    df = df.merge(n_norm, on=['sample', level])
    df['total_reads'] = df['n_norm'] * (df['norm'] if 'norm' in df else 1)
    df = sample_rates(df, tl)

    groups = df.groupby([level, 'condition'])
    rates = groups.agg(synthrate=('synth', 'mean'),
                       decayrate=('decayrate', 'mean'),
                       sd_synth=('synth', 'std'),
                       sd_decayrate=('decayrate', 'std'))
    # undefined where a sample has all its reads labeled
    undefined = df['decayrate'].isna().groupby(
        [df[level], df['condition']]).any()
    rates = rates.mask(undefined, axis=0).reset_index()

    df = df.set_index([level, 'sample'])
    is_t = (df['condition'] == treatment).values
    z, vz, pz, s_t, s_b = log2_ratio_test(df, 'synth', 'var_synth', is_t)
    zh, vzh, ph, d_t, d_b = log2_ratio_test(df, 'decayrate',
                                            'var_decayrate', is_t)
    comparison = pd.DataFrame({
        'log2fc_synth': z, 'varlog2fc_synth': vz, 'p_synth': pz,
        'log2fc_decayrate': zh, 'varlog2fc_decayrate': vzh,
        'p_decayrate': ph,
        'synth_treatment': s_t, 'synth_baseline': s_b,
        'decay_rate_treatment': d_t, 'decay_rate_baseline': d_b,
    })
    comparison.index.name = level
    comparison = comparison.join(de, how='inner').reset_index()
    comparison['comparison'] = f'{treatment}_vs_{baseline}'
    comparison['padj_synth'] = bh(comparison['p_synth']).values
    comparison['padj_decayrate'] = bh(comparison['p_decayrate']).values
    return rates, comparison

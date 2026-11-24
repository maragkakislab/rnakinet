"""RNA kinetics from RNAkinet read predictions.

Three layers, each usable on its own:

1. Per sample: assign scored reads to transcripts (and genes) and count
   them.
       read_predictions, read_alignments, read_transcript_gene_table,
       assign_reads, count_reads, add_half_lives
2. Rates: plain functions of the fraction of reads labeled p, the
   labeling time tl (hours), the read count n and the abundance N.
       decay rate      k = -ln(1 - p) / tl,  var = p / (n tl^2 (1 - p))
       half-life       ln(2) / k
       synthesis rate  s = N k,              var = N^2 var(k)
   Variances are binomial (delta method), within one sample.
3. Several samples and two conditions: a long table of counts (one row
   per sample and transcript or gene), DESeq2 normalization (size factors
   divided by each sample's norm, e.g. total RNA per cell) and test of
   the read counts (pydeseq2), rates per sample and per condition, and
   the log2 ratio of the rates between two conditions (delta-method
   variance, Wald test, Benjamini-Hochberg adjustment). Replicate
   spread does not enter the rate tests.
       read_sample_sheet, load_samples, expression_test, sample_rates,
       condition_rates, compare, differential_kinetics

Rates are undefined (NaN) where all reads of a sample are labeled
(p = 1); half-lives also where none are (p = 0).
"""
import re

import numpy as np
import pandas as pd
from scipy.stats import norm as _normal

# Prediction columns of rnakinet < 3
_OLD_COLUMNS = {'5eu_mod_score': 'mod_score',
                '5eu_modified_prediction': 'mod_prediction'}
_VERSION = re.compile(r'\.\d+$')


# ---------------------------------------------------------------------------
# 1. Per sample

def read_predictions(path, threshold=None):
    """Read ids, scores and calls from rnakinet-inference output
    (columns read_id, mod_score, mod_prediction). With a threshold, a
    read is called labeled if its score is above it; otherwise the calls
    of the model that scored it are used."""
    preds = pd.read_csv(path).rename(columns=_OLD_COLUMNS)
    if threshold is not None:
        preds['mod_prediction'] = preds['mod_score'] > threshold
    preds['mod_prediction'] = preds['mod_prediction'].astype(bool)
    return preds[['read_id', 'mod_score', 'mod_prediction']]


def read_alignments(bam_path):
    """Transcript of each read (columns read_id, transcript) from its
    primary alignment to the transcriptome; unmapped, secondary and
    supplementary alignments are skipped."""
    import pysam

    with pysam.AlignmentFile(bam_path, 'rb') as bam:
        rows = [(r.query_name, r.reference_name) for r in bam
                if not (r.is_unmapped or r.is_secondary
                        or r.is_supplementary)]
    return pd.DataFrame(rows, columns=['read_id', 'transcript'])


def read_transcript_gene_table(path):
    """Transcript-to-gene table: tab-separated with a header, columns
    transcript and gene, optionally gene_name; other columns ignored."""
    table = pd.read_csv(path, sep='\t', dtype=str)
    missing = {'transcript', 'gene'} - set(table.columns)
    if missing:
        raise ValueError(f'{path}: missing column(s) {sorted(missing)}; '
                         'need transcript and gene')
    columns = [c for c in ('transcript', 'gene', 'gene_name')
               if c in table.columns]
    return table[columns].drop_duplicates('transcript')


def _base_id(identifier):
    """Transcript id without GENCODE '|' fields and version suffix."""
    return _VERSION.sub('', identifier.split('|', 1)[0])


def assign_reads(predictions, alignments, transcript_gene_table=None):
    """One row per read with a prediction and a primary alignment:
    read_id, mod_score, mod_prediction, transcript and, with a
    transcript-to-gene table, gene (and gene_name; NaN if not found).
    Transcripts are looked up in the table as they are and, failing that,
    without version suffix and GENCODE '|' fields, so a table from a GTF
    matches versioned or unversioned ids."""
    reads = predictions.merge(alignments, on='read_id', how='inner')
    if transcript_gene_table is None:
        return reads
    table = transcript_gene_table
    genes = table.set_index('transcript')
    exact = reads['transcript'].map(genes['gene'])
    by_base = (table.assign(base=table['transcript'].map(_base_id))
               .drop_duplicates('base').set_index('base'))
    base = reads['transcript'].map(_base_id)
    reads['gene'] = exact.fillna(base.map(by_base['gene']))
    if 'gene_name' in table.columns:
        reads['gene_name'] = (reads['transcript'].map(genes['gene_name'])
                              .fillna(base.map(by_base['gene_name'])))
    return reads


def count_reads(reads, level='transcript'):
    """Per transcript or gene (level): reads, reads_labeled and
    mean_score (and gene, gene_name where known), from assign_reads."""
    if level not in ('transcript', 'gene'):
        raise ValueError("level must be 'transcript' or 'gene'")
    if level == 'gene':
        if 'gene' not in reads.columns:
            raise ValueError('gene level needs reads with a gene column '
                             '(assign_reads with a transcript-gene table)')
        reads = reads.dropna(subset=['gene'])
    # descriptive columns, constant within a transcript (gene)
    extra = [c for c in (('gene', 'gene_name') if level == 'transcript'
                         else ('gene_name',)) if c in reads.columns]
    groups = reads.groupby(level, sort=True)
    out = groups.agg(reads=('mod_prediction', 'size'),
                     reads_labeled=('mod_prediction', 'sum'),
                     mean_score=('mod_score', 'mean'))
    for column in extra:
        out[column] = groups[column].first()
    columns = extra + ['reads', 'reads_labeled', 'mean_score']
    return out[columns].reset_index()


def add_half_lives(counts, tl):
    """Adds fraction_labeled and half_life (hours) to a count table, for
    a sample labeled for tl hours."""
    out = counts.copy()
    out['fraction_labeled'] = fraction_labeled(out['reads_labeled'],
                                               out['reads'])
    out['half_life'] = half_life(out['fraction_labeled'], tl)
    columns = [c for c in out.columns
               if c not in ('mean_score', 'fraction_labeled', 'half_life')]
    return out[columns + ['fraction_labeled', 'mean_score', 'half_life']]


# ---------------------------------------------------------------------------
# 2. Rates

def fraction_labeled(reads_labeled, reads):
    """reads_labeled / reads; NaN where there are no reads."""
    reads_labeled = np.asarray(reads_labeled, dtype=float)
    reads = np.asarray(reads, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(reads > 0, reads_labeled / reads, np.nan)


def decay_rate(p, tl):
    """-ln(1 - p) / tl (per hour); NaN where p = 1."""
    p = np.asarray(p, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        k = -np.log1p(-p) / tl
    return np.where(p < 1, k, np.nan)


def decay_rate_variance(p, reads, tl):
    """Binomial variance of the decay rate: p / (n tl^2 (1 - p)), with n
    the reads the fraction was measured on."""
    p = np.asarray(p, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        v = p / (np.asarray(reads, dtype=float) * tl ** 2 * (1 - p))
    return np.where(p < 1, v, np.nan)


def half_life(p, tl):
    """ln(2) / decay rate (hours); NaN where p is 0 or 1."""
    p = np.asarray(p, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = -tl * np.log(2) / np.log1p(-p)
    return np.where((p > 0) & (p < 1), t, np.nan)


def synthesis_rate(p, abundance, tl):
    """abundance x decay rate (abundance per hour), e.g. abundance =
    normalized read count."""
    return np.asarray(abundance, dtype=float) * decay_rate(p, tl)


def synthesis_rate_variance(p, reads, abundance, tl):
    """abundance^2 x the decay rate's binomial variance."""
    return (np.asarray(abundance, dtype=float) ** 2
            * decay_rate_variance(p, reads, tl))


# ---------------------------------------------------------------------------
# 3. Several samples

def id_column(table):
    """'transcript' for transcript tables, 'gene' for gene tables."""
    for column in ('transcript', 'gene'):
        if column in table.columns:
            return column
    raise ValueError('table has neither a transcript nor a gene column')


def read_sample_sheet(path):
    """Tab-separated sample sheet: columns sample, condition, path (the
    sample's rnakinet-predict-halflives table), optionally tl (labeling
    time, hours) and norm (relative scaling of the sample's library to
    restore global differences, e.g. total RNA per cell; DESeq2 size
    factors are divided by it). Relative paths are relative to the
    working directory."""
    sheet = pd.read_csv(path, sep='\t', dtype={'sample': str,
                                               'condition': str,
                                               'path': str})
    missing = {'sample', 'condition', 'path'} - set(sheet.columns)
    if missing:
        raise ValueError(f'{path}: missing column(s) {sorted(missing)}')
    if sheet['sample'].duplicated().any():
        raise ValueError(f'{path}: duplicated sample names')
    return sheet


def load_samples(sheet, tl=None, min_reads=1):
    """Long table of the sheet's samples: sample, condition, the id
    column (transcript or gene; the same for all tables), reads,
    reads_labeled, tl and norm (1 if not in the sheet). tl comes from the
    sheet's tl column, else from the argument. Rows with fewer than
    min_reads reads are dropped."""
    if 'tl' not in sheet.columns and tl is None:
        raise ValueError('labeling time needed: a tl column in the sample '
                         'sheet or the tl argument')
    tables, level = [], None
    for row in sheet.itertuples(index=False):
        t = pd.read_csv(row.path, sep='\t',
                        dtype={'transcript': str, 'gene': str})
        column = id_column(t)
        if level is None:
            level = column
        elif column != level:
            raise ValueError(f'{row.path}: a {column} table; the first '
                             f'table is a {level} table')
        t = t.loc[t['reads'] >= min_reads, [level, 'reads',
                                             'reads_labeled']]
        tables.append(t.assign(sample=row.sample))
    long = pd.concat(tables, ignore_index=True)
    meta = sheet[['sample', 'condition']].copy()
    if 'tl' in sheet.columns:
        meta['tl'] = sheet['tl'] if tl is None else sheet['tl'].fillna(tl)
    else:
        meta['tl'] = tl
    if meta['tl'].isna().any() or (meta['tl'] <= 0).any():
        raise ValueError('every sample needs a positive labeling time')
    meta['norm'] = sheet['norm'] if 'norm' in sheet.columns else 1.0
    long = long.merge(meta, on='sample')
    return long[['sample', 'condition', level, 'reads', 'reads_labeled',
                 'tl', 'norm']]


def expression_test(long, baseline, treatment, n_cpus=None):
    """DESeq2 (pydeseq2, design ~condition, all samples in `long`) on the
    read counts of the ids present in every sample. Each sample's
    median-of-ratios size factor is divided by its `norm`, so the
    normalized counts (and the test) keep the global differences that
    `norm` describes (e.g. total RNA per cell). Returns `long`
    restricted to those ids with a reads_normalized column, and the
    results of treatment vs baseline (baseMean, log2FoldChange, lfcSE,
    stat, pvalue, padj; indexed by id)."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    level = id_column(long)
    samples = long['sample'].unique()
    counts = long.pivot(index='sample', columns=level, values='reads')
    counts = counts.loc[samples].dropna(axis=1).astype(int)
    if counts.shape[1] == 0:
        raise ValueError(f'no {level} has reads in every sample')
    metadata = (long[['sample', 'condition']].drop_duplicates()
                .set_index('sample').loc[samples])
    norm = (long[['sample', 'norm']].drop_duplicates('sample')
            .set_index('sample')['norm'].loc[samples].to_numpy(float))
    if (norm <= 0).any() or np.isnan(norm).any():
        raise ValueError('norm must be positive')
    dds = DeseqDataSet(counts=counts, metadata=metadata,
                       design='~condition', quiet=True, n_cpus=n_cpus)
    _scale_size_factors(dds, norm)
    dds.deseq2()
    stats = DeseqStats(dds, contrast=['condition', treatment, baseline],
                       quiet=True, n_cpus=n_cpus)
    stats.summary()
    normed = pd.DataFrame(dds.layers['normed_counts'], index=counts.index,
                          columns=counts.columns)
    normed = normed.stack().rename('reads_normalized').reset_index()
    normed.columns = ['sample', level, 'reads_normalized']
    results = stats.results_df
    results.index.name = level
    return long.merge(normed, on=['sample', level]), results


def _scale_size_factors(dds, norm):
    """Makes dds divide its fitted size factors by norm (one value per
    sample), wherever pydeseq2 fits them."""
    fit = dds.fit_size_factors

    def fit_scaled(*args, **kwargs):
        fit(*args, **kwargs)
        size_factors = dds.obs['size_factors'].to_numpy() / norm
        dds.obs['size_factors'] = size_factors
        dds.layers['normed_counts'] = dds.X / size_factors[:, None]

    dds.fit_size_factors = fit_scaled


def sample_rates(long):
    """Adds per-sample fraction_labeled, decay_rate, var_decay_rate and
    half_life; with a reads_normalized column (expression_test) also
    abundance (= reads_normalized, which includes norm), synthesis_rate
    and var_synthesis_rate."""
    out = long.copy()
    p = fraction_labeled(out['reads_labeled'], out['reads'])
    out['fraction_labeled'] = p
    out['decay_rate'] = decay_rate(p, out['tl'])
    out['var_decay_rate'] = decay_rate_variance(p, out['reads'], out['tl'])
    out['half_life'] = half_life(p, out['tl'])
    if 'reads_normalized' in out.columns:
        out['abundance'] = out['reads_normalized']
        out['synthesis_rate'] = synthesis_rate(p, out['abundance'],
                                               out['tl'])
        out['var_synthesis_rate'] = synthesis_rate_variance(
            p, out['reads'], out['abundance'], out['tl'])
    return out


def condition_rates(rates, conditions=None):
    """Mean and SD over the samples of each condition (all, or those
    listed) of the synthesis (synthrate, sd_synth) and decay rates
    (decayrate, sd_decayrate), per id. NaN where a sample's rate is
    undefined."""
    level = id_column(rates)
    if conditions is not None:
        rates = rates[rates['condition'].isin(conditions)]
    keys = [rates[level], rates['condition']]
    columns = {'decay_rate': ('decayrate', 'sd_decayrate')}
    if 'synthesis_rate' in rates.columns:
        columns = {'synthesis_rate': ('synthrate', 'sd_synth'), **columns}
    out = []
    for value, (mean_name, sd_name) in columns.items():
        g = rates[value].groupby(keys)
        undefined = rates[value].isna().groupby(keys).any()
        out.append(g.mean().mask(undefined).rename(mean_name))
        out.append(g.std().mask(undefined).rename(sd_name))
    return pd.concat(out, axis=1).reset_index()


def _log2_ratio(rates, value, variance, level, treatment, baseline):
    """Per id: mean of `value` in each condition, log2(treatment mean /
    baseline mean), its delta-method variance and two-sided Wald
    p-value. Undefined where a sample's value is."""
    r = rates[rates['condition'].isin([treatment, baseline])]
    is_t = (r['condition'] == treatment).to_numpy()
    ids = r[level].to_numpy()
    x = r[value]
    by_id = lambda s: s.groupby(ids)
    sum_t = by_id(x.where(is_t)).sum(min_count=1)
    sum_b = by_id(x.where(~is_t)).sum(min_count=1)
    mean_t = by_id(x.where(is_t)).mean()
    mean_b = by_id(x.where(~is_t)).mean()
    missing = x.isna().to_numpy()
    undefined_t = by_id(pd.Series(missing & is_t, index=r.index)).any()
    undefined_b = by_id(pd.Series(missing & ~is_t, index=r.index)).any()
    # d log2(mean_T / mean_B) / d x_i = +-1 / (sum over its condition ln 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        weight = np.where(is_t, 1 / sum_t.reindex(ids).to_numpy(),
                          -1 / sum_b.reindex(ids).to_numpy()) / np.log(2)
        var = by_id(pd.Series(weight ** 2 * r[variance].to_numpy(),
                              index=r.index)).sum(min_count=1)
        log2fc = np.log2(mean_t / mean_b)
    log2fc = log2fc.replace([np.inf, -np.inf], np.nan)
    log2fc = log2fc.mask(undefined_t | undefined_b)
    var = var.mask(log2fc.isna())
    p = pd.Series(2 * _normal.sf(np.abs(log2fc / np.sqrt(var))),
                  index=log2fc.index)
    return (mean_t.mask(undefined_t), mean_b.mask(undefined_b), log2fc,
            var, p)


def bh(p):
    """Benjamini-Hochberg adjusted p-values; NaN stays NaN and is not
    counted."""
    p = pd.Series(p, dtype=float)
    ok = p.dropna()
    if ok.empty:
        return p
    order = ok.sort_values(ascending=False)
    n = len(ok)
    adjusted = np.minimum.accumulate(order.to_numpy() * n
                                     / np.arange(n, 0, -1))
    return pd.Series(np.minimum(adjusted, 1),
                     index=order.index).reindex(p.index)


def compare(rates, baseline, treatment):
    """Treatment vs baseline per id, from sample_rates: mean rates per
    condition, log2 fold change of each rate, its variance, Wald p-value
    and BH-adjusted p-value (synthesis only with synthesis rates)."""
    level = id_column(rates)
    out = {}
    names = [('decay_rate', 'var_decay_rate', 'decayrate', 'decay_rate')]
    if 'synthesis_rate' in rates.columns:
        names.insert(0, ('synthesis_rate', 'var_synthesis_rate', 'synth',
                         'synth'))
    for value, variance, fc_name, mean_name in names:
        mean_t, mean_b, log2fc, var, p = _log2_ratio(
            rates, value, variance, level, treatment, baseline)
        out[f'log2fc_{fc_name}'] = log2fc
        out[f'varlog2fc_{fc_name}'] = var
        out[f'p_{fc_name}'] = p
        out[f'padj_{fc_name}'] = bh(p)
        out[f'{mean_name}_treatment'] = mean_t
        out[f'{mean_name}_baseline'] = mean_b
    comparison = pd.DataFrame(out)
    comparison.index.name = level
    return comparison


def differential_kinetics(sheet, baseline, treatment, tl=None,
                          min_reads=1, n_cpus=None):
    """Sample sheet (read_sample_sheet) to a rates table (mean and SD of
    the rates per id, baseline and treatment) and a comparison table
    (compare, with the DESeq2 results of the read counts and a
    comparison column). DESeq2 uses all samples in the sheet; ids need
    min_reads reads in every sample."""
    for condition in (baseline, treatment):
        if condition not in set(sheet['condition']):
            raise ValueError(f'no sample of condition {condition!r}')
    long = load_samples(sheet, tl=tl, min_reads=min_reads)
    long, expression = expression_test(long, baseline, treatment, n_cpus)
    rates = sample_rates(long)
    table = condition_rates(rates, [baseline, treatment])
    comparison = compare(rates, baseline, treatment).join(expression,
                                                          how='inner')
    comparison['comparison'] = f'{treatment}_vs_{baseline}'
    return table, comparison.reset_index()

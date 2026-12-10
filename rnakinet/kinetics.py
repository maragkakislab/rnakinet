"""RNA kinetics from RNAkinet read scores.

Three layers, each usable on its own:

1. Per sample: the read table (scores joined with a read assignment
   table: read_id plus feature columns such as transcript or gene),
   calibrated per read by rnakinet.calibration (llr), and counted per
   feature, with each feature's labeled fraction estimated from its
   reads' llr (effective counts for the tests), or from the reads
   called labeled without calibration.
       read_predictions, read_assignments, annotate_reads, read_reads,
       count_reads, add_rates
   Assignments from a transcriptome alignment and an annotation:
       read_alignments, read_transcript_gene_table, read_gtf,
       assign_genes
2. Rates: plain functions of the fraction of reads labeled p, the
   labeling time tl (hours), the read count n and the abundance N.
       decay rate      k = -ln(1 - p) / tl,  var = p / (n tl^2 (1 - p))
       half-life       ln(2) / k
       synthesis rate  s = N k,              var = N^2 var(k)
   Variances are binomial (delta method), within one sample.
3. Several samples and two conditions: a long table of counts (one row
   per sample and feature), DESeq2 normalization (size factors
   divided by each sample's norm, e.g. total RNA per cell) and test of
   the read counts (pydeseq2), rates per sample and per condition, and
   tests between two conditions:
   - decay: binomial model of reads labeled out of reads (the effective
     counts of calibrated tables), fraction 1 - exp(-k tl) per
     condition; quasi-likelihood F-test of one rate against one per
     condition, with the dispersion from the replicates moderated
     across ids (empirical Bayes, trending with depth and fraction).
     Valid when a condition's reads are all labeled or all unlabeled.
   - synthesis (= abundance x decay rate): DESeq2 log2 fold change plus
     the decay log2 fold change, variances added.
   Benjamini-Hochberg adjusted. fit_decay_rate and decay_test can also
   be used without DESeq2.
       read_sample_sheet, load_samples, expression_test, sample_rates,
       fit_decay_rate, squeeze_var, decay_test, compare,
       differential_kinetics

Rates and half-lives are undefined (NaN) where all reads of a sample
are labeled (p = 1) or none are (p = 0): the labeling time only bounds
them there.
"""
import re

import numpy as np
import pandas as pd

_VERSION = re.compile(r'\.\d+$')
# A read is called labeled above this score (fraction_called and
# uncalibrated fractions)
THRESHOLD = 0.5
# Columns of the read and kinetics tables (not feature names)
_READ_COLUMNS = ['mod_score', 'signal_len', 'assigned', 'llr']
_RESERVED = {'read_id', 'mod_score', 'mod_prediction', 'signal_len',
             'assigned', 'llr', 'reads', 'reads_scored', 'reads_labeled',
             'mean_score',
             'fraction_called', 'reads_effective',
             'reads_labeled_effective', 'var_fraction_labeled',
             'fraction_labeled', 'decay_rate', 'half_life', 'sample',
             'condition'}
_EFFECTIVE = ['reads_effective', 'reads_labeled_effective']
# a pooled labeled fraction this close to 0 or 1 is at the boundary
# (calibrated tables made before 3.0.0 could have 2^-50 for 0)
BOUNDARY = 1e-9


# ---------------------------------------------------------------------------
# 1. Per sample

def read_predictions(path):
    """Read ids, scores (empty for reads outside the length limits) and
    signal lengths from rnakinet-score-reads output (columns read_id,
    mod_score, signal_len). Tables of rnakinet < 3.0 (5eu_mod_score, no
    signal_len) are refused: they lack the reads that were not scored."""
    preds = pd.read_csv(path)
    if '5eu_mod_score' in preds.columns or 'signal_len' not in preds:
        raise ValueError(f'{path}: scored by rnakinet < 3.0 (no '
                         'signal_len, and no rows for the reads it did not '
                         'score): rescore with rnakinet-score-reads')
    missing = {'read_id', 'mod_score'} - set(preds.columns)
    if missing:
        raise ValueError(f'{path}: missing column(s) {sorted(missing)}')
    return preds[['read_id', 'mod_score', 'signal_len']]


def read_assignments(path):
    """Read assignment table: tab-separated with a header, column read_id
    and one or more feature columns (e.g. transcript, gene, gene_name),
    one row per read. Empty cells are reads without that feature."""
    table = pd.read_csv(path, sep='\t', dtype=str)
    if 'read_id' not in table.columns or len(table.columns) < 2:
        raise ValueError(f'{path}: need a read_id column and at least one '
                         'feature column')
    duplicated = table['read_id'].duplicated()
    if duplicated.any():
        raise ValueError(f'{path}: {duplicated.sum()} read ids appear more '
                         'than once; assign each read to one feature')
    reserved = _RESERVED.intersection(table.columns) - {'read_id'}
    if reserved:
        raise ValueError(f'{path}: column(s) {sorted(reserved)} are used '
                         'by rnakinet; rename them')
    return table


def annotate_reads(predictions, assignments):
    """The read table: every read of the predictions (scored or not) with
    the assignment columns (empty for reads not in the assignments),
    mod_score, signal_len and assigned (True if any assignment column is
    non-empty)."""
    features = [c for c in assignments.columns if c != 'read_id']
    reads = predictions.merge(assignments, on='read_id', how='left')
    reads['assigned'] = reads[features].notna().any(axis=1)
    return reads[['read_id'] + features
                 + ['mod_score', 'signal_len', 'assigned']]


def read_reads(path):
    """A read table (rnakinet-annotate-reads or -calibrate-reads output):
    feature columns as text, mod_score, signal_len, assigned and llr
    typed."""
    reads = pd.read_csv(path, sep='\t', dtype=str)
    missing = ({'read_id', 'mod_score', 'signal_len', 'assigned'}
               - set(reads.columns))
    if missing:
        raise ValueError(f'{path}: missing column(s) {sorted(missing)}; '
                         'make it with rnakinet-annotate-reads')
    for column in ('mod_score', 'llr'):
        if column in reads:
            reads[column] = reads[column].astype(float)
    reads['signal_len'] = reads['signal_len'].astype(float)
    for column in reads.columns:
        values = set(reads[column].dropna().unique())
        if column == 'assigned' or (values and values <= {'True',
                                                          'False'}):
            if not values <= {'True', 'False'}:
                raise ValueError(f'{path}: column {column} must be True '
                                 'or False')
            reads[column] = reads[column] == 'True'
    return reads


def count_reads(reads, feature, calibrated=True):
    """Per value of a feature column of a read table (e.g. transcript or
    gene): reads (all its reads, scored or not: expression),
    reads_scored, and from the scored reads reads_labeled (score above
    THRESHOLD) and mean_score. Reads without the feature are left out.
    Other columns with one value per feature (e.g. gene_name per gene)
    are kept. Calibrated (needs the llr column, rnakinet-calibrate-reads):
    also each feature's maximum likelihood labeled fraction from its
    scored reads' llr, as reads_effective and reads_labeled_effective
    (binomial counts with the estimate's variance) and
    var_fraction_labeled (empty without scored reads)."""
    if feature not in reads.columns or feature in _RESERVED:
        raise ValueError(f'no feature column {feature!r} in the reads')
    if calibrated and 'llr' not in reads.columns:
        raise ValueError('the reads have no llr column: calibrate them '
                         'with rnakinet-calibrate-reads')
    reads = reads.dropna(subset=[feature]).assign(
        _scored=lambda x: x['mod_score'].notna(),
        _called=lambda x: x['mod_score'] > THRESHOLD)
    others = [c for c in reads.columns if c not in _RESERVED
              and c not in (feature, '_scored', '_called')]
    groups = reads.groupby(feature, sort=True)
    out = groups.agg(reads=('_called', 'size'),
                     reads_scored=('_scored', 'sum'),
                     reads_labeled=('_called', 'sum'),
                     mean_score=('mod_score', 'mean'))
    extra = [c for c in others if (groups[c].nunique() <= 1).all()]
    for column in extra:
        out[column] = groups[column].first()
    out = out[extra + ['reads', 'reads_scored', 'reads_labeled',
                       'mean_score']].reset_index()
    if calibrated:
        from rnakinet import calibration

        scored = reads[reads['_scored']]
        if scored['llr'].isna().any():
            raise ValueError('scored reads without llr: calibrate the read '
                             'table with rnakinet-calibrate-reads')
        codes = pd.Categorical(scored[feature],
                               categories=out[feature]).codes
        pi, var, n_eff, k_eff = calibration.fractions_from_llr(
            scored['llr'].to_numpy(), codes, len(out))
        out['reads_effective'] = n_eff
        out['reads_labeled_effective'] = k_eff
        out['var_fraction_labeled'] = np.where(
            out['reads_scored'].to_numpy() > 0, var, np.nan)
    return out


def add_rates(counts, tl):
    """Adds fraction_called (reads called labeled / scored reads),
    fraction_labeled (the calibrated estimate if the table has effective
    counts, else fraction_called), decay_rate (per hour) and half_life
    (hours) to a count table, for a sample labeled for tl hours."""
    out = counts.copy()
    out['fraction_called'] = fraction_labeled(out['reads_labeled'],
                                              out['reads_scored'])
    if 'reads_effective' in out.columns:
        p = fraction_labeled(out['reads_labeled_effective'],
                             out['reads_effective'])
    else:
        p = out['fraction_called'].to_numpy()
    out['fraction_labeled'] = p
    out['decay_rate'] = decay_rate(p, tl)
    out['half_life'] = half_life(p, tl)
    return out


# Assignments from a transcriptome alignment (rnakinet-annotate-reads)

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


def read_gtf(path):
    """Transcript-to-gene table (transcript, gene, gene_name) from a GTF
    (Ensembl, GENCODE or similar; optionally gzipped), from its transcript
    and exon lines. Transcript ids get their version appended when the
    GTF gives it separately (Ensembl transcript_version), as in Ensembl
    cDNA FASTA headers."""
    import gzip

    attribute = re.compile(r'(\S+) "([^"]*)"')
    opener = gzip.open if str(path).endswith('.gz') else open
    rows, seen = [], set()
    with opener(path, 'rt') as gtf:
        for line in gtf:
            if line.startswith('#'):
                continue
            fields = line.rstrip('\n').split('\t')
            if len(fields) < 9 or fields[2] not in ('transcript', 'exon'):
                continue
            attrs = dict(attribute.findall(fields[8]))
            transcript = attrs.get('transcript_id')
            if not transcript or transcript in seen:
                continue
            seen.add(transcript)
            version = attrs.get('transcript_version')
            if version and not transcript.endswith(f'.{version}'):
                transcript = f'{transcript}.{version}'
            rows.append((transcript, attrs.get('gene_id', ''),
                         attrs.get('gene_name', '')))
    if not rows:
        raise ValueError(f'{path}: no transcript_id attributes found')
    return pd.DataFrame(rows, columns=['transcript', 'gene', 'gene_name'])


def _base_id(identifier):
    """Transcript id without GENCODE '|' fields and version suffix."""
    return _VERSION.sub('', identifier.split('|', 1)[0])


def assign_genes(alignments, transcript_gene_table):
    """Adds gene (and gene_name) to read_alignments output; NaN for
    transcripts not in the table. Transcripts are looked up as they are
    and, failing that, without version suffix and GENCODE '|' fields, so
    a table from a GTF matches versioned or unversioned ids."""
    out = alignments.copy()
    table = transcript_gene_table
    exact = table.set_index('transcript')
    by_base = (table.assign(base=table['transcript'].map(_base_id))
               .drop_duplicates('base').set_index('base'))
    base = out['transcript'].map(_base_id)
    for column in ('gene', 'gene_name'):
        if column in table.columns:
            out[column] = (out['transcript'].map(exact[column])
                           .fillna(base.map(by_base[column])))
    return out


# ---------------------------------------------------------------------------
# 2. Rates

def fraction_labeled(reads_labeled, reads):
    """reads_labeled / reads; NaN where there are no reads."""
    reads_labeled = np.asarray(reads_labeled, dtype=float)
    reads = np.asarray(reads, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(reads > 0, reads_labeled / reads, np.nan)


def decay_rate(p, tl):
    """-ln(1 - p) / tl (per hour); NaN where p is 0 or 1 (only bounded
    by tl)."""
    p = np.asarray(p, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        k = -np.log1p(-p) / tl
    return np.where((p > 0) & (p < 1), k, np.nan)


def decay_rate_variance(p, reads, tl):
    """Binomial variance of the decay rate: p / (n tl^2 (1 - p)), with n
    the reads the fraction was measured on; NaN where p is 0 or 1."""
    p = np.asarray(p, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        v = p / (np.asarray(reads, dtype=float) * tl ** 2 * (1 - p))
    return np.where((p > 0) & (p < 1), v, np.nan)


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
    """The feature column (e.g. transcript or gene): the first column
    other than sample and condition."""
    for column in table.columns:
        if column not in ('sample', 'condition'):
            return column
    raise ValueError('table has no feature column')


def read_sample_sheet(path):
    """Tab-separated sample sheet: columns sample, condition, path (the
    sample's rnakinet-sample-kinetics table), optionally tl (labeling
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
    """Long table of the sheet's samples: sample, condition, the feature
    column (first column of the tables; the same for all), reads (all
    reads: expression), reads_scored, reads_labeled, reads_effective and
    reads_labeled_effective (the calibrated tables' effective counts,
    else reads_scored and reads_labeled), tl and norm (1 if not in the
    sheet). tl comes from the sheet's tl column, else from the argument.
    Rows with fewer than min_reads scored reads are dropped. Calibrated
    and uncalibrated tables cannot be mixed; tables without reads_scored
    (rnakinet < 3.0) are refused."""
    if 'tl' not in sheet.columns and tl is None:
        raise ValueError('labeling time needed: a tl column in the sample '
                         'sheet or the tl argument')
    tables, level, calibrated = [], None, set()
    for row in sheet.itertuples(index=False):
        column = pd.read_csv(row.path, sep='\t', nrows=0).columns[0]
        t = pd.read_csv(row.path, sep='\t', dtype={column: str})
        if level is None:
            level = column
        elif column != level:
            raise ValueError(f'{row.path}: a {column} table; the first '
                             f'table is a {level} table')
        if 'reads_scored' not in t.columns:
            raise ValueError(f'{row.path}: no reads_scored column (made '
                             'by rnakinet < 3.0): rerun '
                             'rnakinet-sample-kinetics')
        calibrated.add('reads_effective' in t.columns)
        if 'reads_effective' not in t.columns:
            t['reads_effective'] = t['reads_scored']
            t['reads_labeled_effective'] = t['reads_labeled']
        t = t.loc[t['reads_scored'] >= min_reads,
                  [level, 'reads', 'reads_scored', 'reads_labeled']
                  + _EFFECTIVE]
        tables.append(t.assign(sample=row.sample))
    if len(calibrated) > 1:
        raise ValueError('some tables are calibrated (reads_effective) '
                         'and some are not: make all with or all without '
                         'a score reference')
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
    return long[['sample', 'condition', level, 'reads', 'reads_scored',
                 'reads_labeled']
                + _EFFECTIVE + ['tl', 'norm']]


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
    half_life, from the effective counts (load_samples); with a
    reads_normalized column (expression_test) also abundance (=
    reads_normalized, which includes norm), synthesis_rate and
    var_synthesis_rate."""
    out = long.copy()
    n = out['reads_effective']
    p = fraction_labeled(out['reads_labeled_effective'], n)
    out['fraction_labeled'] = p
    out['decay_rate'] = decay_rate(p, out['tl'])
    out['var_decay_rate'] = decay_rate_variance(p, n, out['tl'])
    out['half_life'] = half_life(p, out['tl'])
    if 'reads_normalized' in out.columns:
        out['abundance'] = out['reads_normalized']
        out['synthesis_rate'] = synthesis_rate(p, out['abundance'],
                                               out['tl'])
        out['var_synthesis_rate'] = synthesis_rate_variance(
            p, n, out['abundance'], out['tl'])
    return out


def fit_decay_rate(reads_labeled, reads, tl, max_iter=50, tol=1e-10):
    """One decay rate per row (id) over its samples (columns): binomial
    maximum likelihood of reads_labeled out of reads with fraction
    1 - exp(-k tl) (complementary log-log link, log(tl) offset), by
    Fisher scoring on log k. Returns the rate k, the binomial variance
    of log k, the deviance and the Pearson chi-square. A row whose
    pooled fraction is 0 or 1 (within BOUNDARY) has rate 0 or inf, fits
    exactly (deviance and chi-square 0) and no variance."""
    from scipy.special import xlogy

    y = np.asarray(reads_labeled, dtype=float)
    n = np.asarray(reads, dtype=float)
    t = np.broadcast_to(np.asarray(tl, dtype=float), y.shape)
    with np.errstate(divide='ignore', invalid='ignore'):
        f = y.sum(1) / n.sum(1)
        low, high = f <= BOUNDARY, f >= 1 - BOUNDARY
        inside = np.isfinite(f) & ~low & ~high
        # start: the pooled fraction at the read-weighted labeling time
        tm = (n * t).sum(1) / n.sum(1)
        log_k = np.log(-np.log1p(-np.clip(f, BOUNDARY, 1 - BOUNDARY))
                       / tm)
        log_k = np.where(inside, log_k, 0.0)
    with np.errstate(all='ignore'):
        for _ in range(max_iter):
            kt = np.exp(log_k)[:, None] * t
            mu, q = -np.expm1(-kt), np.exp(-kt)
            score = ((y - n * mu) * kt / mu).sum(1)
            info = (n * kt ** 2 * q / mu).sum(1)
            step = np.where(inside, np.clip(score / info, -5, 5), 0.0)
            log_k = log_k + step
            if not np.abs(step).max(initial=0) > tol:
                break
        kt = np.exp(log_k)[:, None] * t
        mu, q = -np.expm1(-kt), np.exp(-kt)
        info = (n * kt ** 2 * q / mu).sum(1)
        used = n > 0
        deviance = 2 * np.where(used, xlogy(y, y / (n * mu))
                                + xlogy(n - y, (n - y) / (n * q)),
                                0.0).sum(1)
        chi2 = np.where(used, (y - n * mu) ** 2 / (n * mu * q), 0.0).sum(1)
    ok = inside & np.isfinite(log_k) & np.isfinite(info) & (info > 0)
    edge = low | high
    rate = np.where(ok, np.exp(log_k),
                    np.where(low, 0.0, np.where(high, np.inf, np.nan)))
    var = np.where(ok, 1 / info, np.nan)
    deviance = np.where(ok, np.maximum(deviance, 0),
                        np.where(edge, 0.0, np.nan))
    chi2 = np.where(ok, chi2, np.where(edge, 0.0, np.nan))
    return rate, var, deviance, chi2


def squeeze_var(var, df, covariate=None):
    """Empirical Bayes moderation of variances (limma's squeezeVar): fits
    a scaled inverse chi-squared prior (s0^2, d0) to the variances (each
    with df degrees of freedom) and returns the posterior variances, d0
    and s0^2. With a covariate (one value per variance), log s0^2 is a
    natural cubic spline of it (limma's trend; up to 4 degrees of
    freedom, knots at quantiles) and s0^2 is returned per variance,
    including those without a finite variance (evaluated at their
    covariate, clamped to the fitted range; the median where missing).
    d0 is inf when the variances vary around the prior no more than
    sampling alone explains."""
    from scipy.special import digamma, polygamma

    var = np.asarray(var, dtype=float)
    good = np.isfinite(var) & (var > 0)
    if covariate is not None:
        x = np.asarray(covariate, dtype=float)
        good &= np.isfinite(x)
    e = np.log(var[good]) - digamma(df / 2) + np.log(df / 2)
    n = len(e)
    if covariate is None or n < 3:
        design = np.ones((n, 1))
        trend = None
    else:
        x_fit = x[good]
        knots = np.unique(np.quantile(
            x_fit, np.linspace(0, 1, 2 + (n >= 6) + (n >= 30) + 1)))
        trend = (knots, np.median(x_fit))
        design = _natural_spline(x_fit, knots)
        if n - design.shape[1] < 2:          # too few to fit a trend
            design, trend = np.ones((n, 1)), None
    coef = np.linalg.lstsq(design, e, rcond=None)[0]
    fitted = design @ coef
    excess = (((e - fitted) ** 2).sum() / (n - design.shape[1])
              - polygamma(1, df / 2))
    if trend is None:
        level = np.full(var.shape, fitted[0])
    else:
        knots, middle = trend
        at = np.clip(np.where(np.isfinite(x), x, middle), knots[0],
                     knots[-1])
        level = _natural_spline(at, knots) @ coef
    if excess > 0:
        d0 = 2 * _trigamma_inverse(excess)
        s0 = np.exp(level + digamma(d0 / 2) - np.log(d0 / 2))
        post = (d0 * s0 + df * var) / (d0 + df)
    else:
        d0, s0 = np.inf, np.exp(level)
        post = s0
    post = np.where(np.isfinite(var), post, np.nan)
    return post, d0, (s0 if covariate is not None else float(s0[0]))


def _natural_spline(x, knots):
    """Natural cubic spline basis (intercept, x and len(knots) - 2
    truncated-power terms; Hastie et al., Elements of Statistical
    Learning, eq. 5.4-5.5), x scaled to the knots' range."""
    lo, hi = knots[0], knots[-1]
    scale = hi - lo if hi > lo else 1.0
    u, k = (x - lo) / scale, (knots - lo) / scale
    cols = [np.ones_like(u), u]
    if len(k) > 2:
        def d(j):
            return ((np.maximum(u - k[j], 0) ** 3
                     - np.maximum(u - k[-1], 0) ** 3) / (k[-1] - k[j]))
        last = d(len(k) - 2)
        cols += [d(j) - last for j in range(len(k) - 2)]
    return np.column_stack(cols)


def _trigamma_inverse(x):
    """y with trigamma(y) = x (Newton's method, as in limma)."""
    from scipy.special import polygamma

    y = 0.5 + 1 / x
    for _ in range(50):
        tri = polygamma(1, y)
        step = tri * (1 - tri / x) / polygamma(2, y)
        y += step
        if -step / y < 1e-8:
            break
    return y


def _dispersion_covariate(fits, n, tl, treated):
    """Per id: log of the mean over its samples (in conditions not at
    the boundary) of n g(mu), with n the sample's effective reads, mu its
    fitted fraction and g(p) = (1 - p) ln(1 - p)^2 / p. Replicate
    variation of the log decay rate with variance v gives a Pearson
    dispersion of about 1 + v n g(mu), so the dispersion rises with this
    covariate, through both depth and fraction."""
    total = np.zeros(len(n))
    count = np.zeros(len(n))
    for name, g in (('baseline', ~treated), ('treatment', treated)):
        rate = fits[name][0]
        inside = np.isfinite(fits[name][1])
        with np.errstate(all='ignore'):
            kt = np.where(inside, rate, np.nan)[:, None] * tl[g]
            mu = -np.expm1(-kt)
            shape = np.exp(-kt) * kt ** 2 / mu
        total += np.where(inside, (n[:, g] * shape).sum(1), 0)
        count += np.where(inside, g.sum(), 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.log(total / count)


def decay_test(long, baseline, treatment):
    """Per id: quasi-likelihood F-test of the decay rate, treatment vs
    baseline, on the effective counts (load_samples) of the samples of
    the two conditions (ids with reads in all of them). Each condition's
    rate and one shared rate are fit (fit_decay_rate); F is the drop in
    deviance from the shared rate to the two rates, over the Pearson
    dispersion of the two-rate fit moderated across ids (squeeze_var,
    prior from the ids without a condition at the boundary, trending
    with read depth and fraction: _dispersion_covariate), on 1 and
    d0 + residual degrees of freedom. With one sample per condition the
    dispersion is 1 (binomial) and F a chi-square.

    The deviance stays finite when a condition's reads are all labeled
    or all unlabeled (pooled fraction 1 or 0, within BOUNDARY), so such
    ids are tested: e.g. half labeled against all labeled is a change,
    all labeled in both is not (p 1), whatever the read depths. That
    condition's rate is only bounded by the labeling time, so it, the
    fold change and its variance are empty, and its samples leave the
    residual degrees of freedom (they fit exactly).

    Columns log2fc_decay_rate, var_log2fc_decay_rate (binomial, times
    the dispersion), p_decay_rate, decay_rate_baseline and
    decay_rate_treatment (each condition's fit, read-weighted),
    fraction_labeled_baseline and fraction_labeled_treatment (pooled
    effective counts; 0 or 1 at the boundary), dispersion_decay_rate,
    df_decay_rate (denominator degrees of freedom)."""
    from scipy.stats import chi2 as chi2_dist
    from scipy.stats import f as f_dist

    level = id_column(long)
    r = long[long['condition'].isin([baseline, treatment])]
    wide = r.pivot(index=level, columns='sample',
                   values=_EFFECTIVE).dropna()
    samples = wide['reads_effective'].columns
    meta = (r[['sample', 'condition', 'tl']].drop_duplicates('sample')
            .set_index('sample').loc[samples])
    treated = (meta['condition'] == treatment).to_numpy()
    tl = meta['tl'].to_numpy()
    n = wide['reads_effective'][samples].to_numpy()
    k = np.minimum(wide['reads_labeled_effective'][samples].to_numpy(), n)
    fits, fractions = {}, {}
    residual_df = np.zeros(len(k))
    for name, g in (('baseline', ~treated), ('treatment', treated)):
        fits[name] = fit_decay_rate(k[:, g], n[:, g], tl[g])
        with np.errstate(divide='ignore', invalid='ignore'):
            f = k[:, g].sum(1) / n[:, g].sum(1)
        fractions[name] = np.where(f <= BOUNDARY, 0.0,
                                   np.where(f >= 1 - BOUNDARY, 1.0, f))
        inside = (fractions[name] > 0) & (fractions[name] < 1)
        residual_df += np.where(inside, g.sum() - 1, 0)
    shared = fit_decay_rate(k, n, tl)
    deviance = sum(fits[c][2] for c in fits)
    chi2 = sum(fits[c][3] for c in fits)
    full_df = len(samples) - 2
    if full_df > 0:
        with np.errstate(divide='ignore', invalid='ignore'):
            raw = np.where(residual_df > 0, chi2 / residual_df, np.nan)
        _, d0, s0 = squeeze_var(
            np.where(residual_df == full_df, raw, np.nan), full_df,
            covariate=_dispersion_covariate(fits, n, tl, treated))
        if np.isinf(d0):
            dispersion = s0
        else:
            dispersion = ((d0 * s0 + residual_df * np.nan_to_num(raw))
                          / (d0 + residual_df))
        df_total = d0 + residual_df
    else:
        import warnings
        warnings.warn('one sample per condition: decay test assumes '
                      'binomial variation only (no replicates)')
        dispersion, df_total = np.ones(len(k)), np.full(len(k), np.inf)
    with np.errstate(invalid='ignore'):
        stat = np.maximum(shared[2] - deviance, 0) / dispersion
    finite_df = np.isfinite(df_total)
    p = np.where(finite_df,
                 f_dist.sf(stat, 1, np.where(finite_df, df_total, 1)),
                 chi2_dist.sf(stat, 1))
    rate = {c: np.where(np.isfinite(fits[c][1]), fits[c][0], np.nan)
            for c in fits}
    with np.errstate(divide='ignore', invalid='ignore'):
        log2fc = np.log2(rate['treatment'] / rate['baseline'])
    var = ((fits['baseline'][1] + fits['treatment'][1]) * dispersion
           / np.log(2) ** 2)
    out = pd.DataFrame({'log2fc_decay_rate': log2fc,
                        'var_log2fc_decay_rate': var,
                        'p_decay_rate': p,
                        'decay_rate_baseline': rate['baseline'],
                        'decay_rate_treatment': rate['treatment'],
                        'fraction_labeled_baseline': fractions['baseline'],
                        'fraction_labeled_treatment':
                            fractions['treatment'],
                        'dispersion_decay_rate': dispersion,
                        'df_decay_rate': df_total}, index=wide.index)
    return out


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


def _expression(expression, long, level, baseline, treatment):
    """DESeq2 results in this module's names, and the mean normalized
    reads per condition."""
    e = pd.DataFrame({
        'log2fc_expression': expression['log2FoldChange'],
        'var_log2fc_expression': expression['lfcSE'] ** 2,
        'p_expression': expression['pvalue'],
        'padj_expression': expression['padj'],
        'expression_mean': expression['baseMean'],
    })
    for condition, name in ((baseline, 'baseline'),
                            (treatment, 'treatment')):
        c = long[long['condition'] == condition]
        e[f'expression_{name}'] = c.groupby(level)['reads_normalized'] \
            .mean()
    return e


def compare(rates, baseline, treatment, expression=None):
    """Treatment vs baseline per id.

    Decay (decay_test on the read counts in `rates`, from sample_rates):
    log2fc_decay_rate, var_log2fc_decay_rate, p_decay_rate,
    padj_decay_rate, the model's decay rates and half-lives per
    condition, the pooled labeled fractions per condition,
    dispersion_decay_rate, df_decay_rate. A condition whose reads are
    all labeled or all unlabeled has no rate, half-life or fold change
    (only bounded), but is tested; its synthesis is empty.

    With the DESeq2 results of expression_test (and synthesis rates in
    `rates`), also expression (log2fc_expression, var_log2fc_expression,
    p_expression, padj_expression, expression_mean and the mean
    normalized reads per condition) and synthesis: log2fc_synthesis_rate
    = log2fc_expression + log2fc_decay_rate, variances added, t-test with
    Welch-Satterthwaite degrees of freedom; synthesis rate per condition
    = mean normalized reads x the model's decay rate."""
    from scipy.stats import t as student_t

    level = id_column(rates)
    decay = decay_test(rates, baseline, treatment)
    decay.insert(3, 'padj_decay_rate', bh(decay['p_decay_rate']).to_numpy())
    for name in ('baseline', 'treatment'):
        decay[f'half_life_{name}'] = np.log(2) / decay[f'decay_rate_{name}']
    if expression is None or 'synthesis_rate' not in rates.columns:
        decay.index.name = level
        return decay

    e = _expression(expression, rates, level, baseline, treatment) \
        .reindex(decay.index)
    var = e['var_log2fc_expression'] + decay['var_log2fc_decay_rate']
    with np.errstate(divide='ignore', invalid='ignore'):
        df = var ** 2 / (decay['var_log2fc_decay_rate'] ** 2
                         / decay['df_decay_rate'])
    synthesis = pd.DataFrame(
        {'log2fc_synthesis_rate': e['log2fc_expression']
         + decay['log2fc_decay_rate'],
         'var_log2fc_synthesis_rate': var}, index=decay.index)
    synthesis['p_synthesis_rate'] = 2 * student_t.sf(
        np.abs(synthesis['log2fc_synthesis_rate'] / np.sqrt(var)), df)
    synthesis['padj_synthesis_rate'] = bh(
        synthesis['p_synthesis_rate']).to_numpy()
    for name in ('baseline', 'treatment'):
        synthesis[f'synthesis_rate_{name}'] = (
            e[f'expression_{name}'] * decay[f'decay_rate_{name}'])
    out = e.join(decay).join(synthesis)
    out.index.name = level
    return out


def differential_kinetics(sheet, baseline, treatment, tl=None,
                          min_reads=1, n_cpus=None):
    """Sample sheet (read_sample_sheet) to a comparison table (compare,
    with a comparison column). DESeq2 uses all samples in the sheet and
    all reads; ids need min_reads scored reads in every sample."""
    for condition in (baseline, treatment):
        if condition not in set(sheet['condition']):
            raise ValueError(f'no sample of condition {condition!r}')
    long = load_samples(sheet, tl=tl, min_reads=min_reads)
    long, expression = expression_test(long, baseline, treatment, n_cpus)
    comparison = compare(sample_rates(long), baseline, treatment,
                         expression).reset_index()
    comparison.insert(1, 'comparison', f'{treatment}_vs_{baseline}')
    return comparison

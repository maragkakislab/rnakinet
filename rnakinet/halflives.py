"""Aggregate read predictions to transcripts and genes, and compute
half-lives from the fraction of reads called labeled.

The half-life of a transcript or gene labeled for tl hours is
    -tl * ln(2) / ln(1 - fraction_labeled)
(steady state, all reads made during the labeling called labeled, no
false calls). It is undefined (empty) when the fraction is 0 or 1.
"""
import numpy as np
import pandas as pd
import pysam

# Prediction columns of older versions
OLD_COLUMNS = {'5eu_mod_score': 'mod_score',
               '5eu_modified_prediction': 'mod_prediction'}


def read_predictions(path, threshold=None):
    """Read ids, scores and calls (bool) from rnakinet-inference output.
    With a threshold, a read is called labeled if its score is above it;
    otherwise the calls of the model that scored it are used."""
    preds = pd.read_csv(path).rename(columns=OLD_COLUMNS)
    if threshold is not None:
        preds['mod_prediction'] = preds['mod_score'] > threshold
    preds['mod_prediction'] = preds['mod_prediction'].astype(bool)
    return preds[['read_id', 'mod_score', 'mod_prediction']]


def read_transcripts(bam_path):
    """Transcript of each read: its primary alignment (unmapped,
    secondary and supplementary alignments are skipped)."""
    with pysam.AlignmentFile(bam_path, 'rb') as bam:
        rows = [(r.query_name, r.reference_name) for r in bam
                if not (r.is_unmapped or r.is_secondary
                        or r.is_supplementary)]
    return pd.DataFrame(rows, columns=['read_id', 'transcript'])


def read_transcript_gene_table(path):
    """Transcript-to-gene table: tab-separated with a header, columns
    'transcript' (ids as in the BAM) and 'gene', optionally 'gene_name';
    other columns are ignored."""
    table = pd.read_csv(path, sep='\t', dtype=str)
    missing = {'transcript', 'gene'} - set(table.columns)
    if missing:
        raise ValueError(f'{path}: missing column(s) {sorted(missing)}; '
                         f'need transcript and gene')
    columns = [c for c in ('transcript', 'gene', 'gene_name')
               if c in table.columns]
    return table[columns].drop_duplicates('transcript')


def half_life(fraction, tl):
    """Half-life (hours) from the fraction of reads labeled during tl
    hours; NaN where the fraction is 0 or 1."""
    fraction = np.asarray(fraction, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = -tl * np.log(2) / np.log1p(-fraction)
    return np.where((fraction > 0) & (fraction < 1), t, np.nan)


def aggregate(reads, by, tl, extra=()):
    """Per value of `by`: reads, reads called labeled, fraction labeled,
    mean score and half-life. `extra`: columns constant within a group,
    kept in the output."""
    groups = reads.groupby(by, sort=True)
    out = groups.agg(
        reads=('mod_prediction', 'size'),
        reads_labeled=('mod_prediction', 'sum'),
        mean_score=('mod_score', 'mean'),
    )
    for column in extra:
        out[column] = groups[column].first()
    out['fraction_labeled'] = out['reads_labeled'] / out['reads']
    out['half_life'] = half_life(out['fraction_labeled'], tl)
    columns = list(extra) + ['reads', 'reads_labeled', 'fraction_labeled',
                             'mean_score', 'half_life']
    return out[columns].reset_index()


def predict_halflives(predictions, transcriptome_bam, tl,
                      transcript_gene_table=None, threshold=None):
    """Transcript-level table and, with a transcript-to-gene table, a
    gene-level table (None otherwise). Also returns counts of the reads
    used and of the predicted reads without an alignment."""
    preds = read_predictions(predictions, threshold)
    aligned = read_transcripts(transcriptome_bam)
    reads = preds.merge(aligned, on='read_id', how='inner')
    counts = {'predicted': len(preds), 'used': len(reads),
              'unaligned': len(preds) - len(reads)}
    if reads.empty:
        raise ValueError('no predicted read has a primary alignment in '
                         f'{transcriptome_bam}: check that the read ids '
                         'match')

    if transcript_gene_table is None:
        return aggregate(reads, 'transcript', tl), None, counts

    table = read_transcript_gene_table(transcript_gene_table)
    reads = reads.merge(table, on='transcript', how='left')
    counts['no_gene'] = int(reads['gene'].isna().sum())
    gene_extra = ['gene_name'] if 'gene_name' in table.columns else []
    transcripts = aggregate(reads, 'transcript', tl,
                            extra=['gene'] + gene_extra)
    genes = aggregate(reads.dropna(subset=['gene']), 'gene', tl,
                      extra=gene_extra)
    return transcripts, genes, counts

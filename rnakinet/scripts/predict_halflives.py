"""Per-sample transcript- and gene-level read counts, fractions labeled
and half-lives from rnakinet-inference predictions and a transcriptome
alignment. The tables are also the input of
rnakinet-differential-kinetics."""
import argparse
import sys

from rnakinet import kinetics


def warn(message):
    print(f'rnakinet-predict-halflives: {message}', file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', required=True,
                        help='rnakinet-inference output (csv)')
    parser.add_argument('--transcriptome-bam', required=True,
                        help='reads aligned to the transcriptome; each '
                             "read's primary alignment is used")
    parser.add_argument('--tl', type=float, required=True,
                        help='labeling time: hours the cells were exposed '
                             'to the analog (5EU or 4SU)')
    parser.add_argument('--transcript-gene-table',
                        help='tab-separated table with columns transcript '
                             'and gene, optionally gene_name (e.g. from '
                             'rnakinet-transcript-gene-table); needed for '
                             '--output-gene')
    parser.add_argument('--threshold', type=float,
                        help='call a read labeled if its score is above '
                             'this (default: the calls of the model, '
                             'column mod_prediction)')
    parser.add_argument('--output-transcript', required=True,
                        help='transcript-level table (tsv)')
    parser.add_argument('--output-gene',
                        help='gene-level table (tsv); needs '
                             '--transcript-gene-table')
    args = parser.parse_args(argv)
    if args.output_gene and not args.transcript_gene_table:
        parser.error('--output-gene needs --transcript-gene-table')
    if args.tl <= 0:
        parser.error('--tl must be positive')

    predictions = kinetics.read_predictions(args.predictions,
                                            args.threshold)
    alignments = kinetics.read_alignments(args.transcriptome_bam)
    table = (kinetics.read_transcript_gene_table(args.transcript_gene_table)
             if args.transcript_gene_table else None)
    reads = kinetics.assign_reads(predictions, alignments, table)
    if reads.empty:
        sys.exit('no predicted read has a primary alignment in '
                 f'{args.transcriptome_bam}: check that the read ids match')

    n_aligned = alignments['read_id'].nunique()
    without_prediction = n_aligned - len(reads)
    print(f'{len(reads)} reads used: {len(predictions) - len(reads)} of '
          f'{len(predictions)} predicted reads have no primary alignment, '
          f'{without_prediction} of {n_aligned} aligned reads have no '
          'prediction', file=sys.stderr)
    if without_prediction > 0.05 * n_aligned:
        warn('over 5% of the aligned reads have no prediction: read counts '
             'cover only the predicted reads, so they understate '
             'expression (rnakinet-differential-kinetics tests read '
             'counts)')
    if table is not None and reads['gene'].isna().any():
        warn(f"{reads['gene'].isna().sum()} reads align to transcripts not "
             'in the transcript-gene table (left out of the gene table)')

    kinetics.add_half_lives(kinetics.count_reads(reads, 'transcript'),
                            args.tl).to_csv(args.output_transcript,
                                            sep='\t', index=False)
    if args.output_gene:
        kinetics.add_half_lives(kinetics.count_reads(reads, 'gene'),
                                args.tl).to_csv(args.output_gene,
                                                sep='\t', index=False)


if __name__ == '__main__':
    main()

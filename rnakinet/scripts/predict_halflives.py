"""Transcript- and gene-level labeled fractions and half-lives from
rnakinet-inference predictions and a transcriptome alignment."""
import argparse
import sys

from rnakinet.halflives import predict_halflives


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
                             '(ids as in the BAM) and gene, optionally '
                             'gene_name; needed for --output-gene')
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

    transcripts, genes, counts = predict_halflives(
        args.predictions, args.transcriptome_bam, args.tl,
        transcript_gene_table=args.transcript_gene_table,
        threshold=args.threshold)

    print(f"{counts['used']} of {counts['predicted']} predicted reads "
          f"used; {counts['unaligned']} have no primary alignment",
          file=sys.stderr)
    if counts.get('no_gene'):
        print(f"{counts['no_gene']} reads align to transcripts missing "
              'from the transcript-gene table (left out of the gene '
              'table)', file=sys.stderr)

    transcripts.to_csv(args.output_transcript, sep='\t', index=False)
    if args.output_gene:
        genes.to_csv(args.output_gene, sep='\t', index=False)


if __name__ == '__main__':
    main()

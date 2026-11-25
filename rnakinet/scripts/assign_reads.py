"""Read assignment table for rnakinet-sample-kinetics from a
transcriptome alignment: each read's transcript from its primary
alignment and, with an annotation, its gene. Columns read_id,
transcript and, with --gtf or --transcript-gene-table, gene and
gene_name."""
import argparse
import sys

from rnakinet import kinetics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transcriptome-bam', required=True,
                        help='reads aligned to the transcriptome')
    genes = parser.add_mutually_exclusive_group()
    genes.add_argument('--gtf',
                       help='annotation GTF matching the transcriptome '
                            '(optionally gzipped), for gene ids')
    genes.add_argument('--transcript-gene-table',
                       help='tab-separated table with columns transcript '
                            'and gene, optionally gene_name')
    parser.add_argument('--output', required=True,
                        help='read assignment table (tsv)')
    args = parser.parse_args(argv)

    reads = kinetics.read_alignments(args.transcriptome_bam)
    if reads.empty:
        sys.exit(f'no primary alignments in {args.transcriptome_bam}')
    print(f'{len(reads)} reads with a primary alignment', file=sys.stderr)
    table = None
    if args.gtf:
        table = kinetics.read_gtf(args.gtf)
    elif args.transcript_gene_table:
        table = kinetics.read_transcript_gene_table(
            args.transcript_gene_table)
    if table is not None:
        reads = kinetics.assign_genes(reads, table)
        missing = reads['gene'].isna().sum()
        if missing:
            print(f'rnakinet-assign-reads: {missing} reads align to '
                  'transcripts not in the annotation (no gene)',
                  file=sys.stderr)
    reads.to_csv(args.output, sep='\t', index=False)


if __name__ == '__main__':
    main()

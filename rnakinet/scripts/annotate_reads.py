"""The read table: every read of rnakinet-score-reads (scored or not), with
its features (e.g. transcript, gene) from a read assignment table (any
tool) or from a transcriptome alignment, and whether it is assigned.
Input of rnakinet-calibrate-reads and rnakinet-sample-kinetics."""
import argparse
import sys

from rnakinet import kinetics, provenance

# warn when a smaller share of the reads is assigned
MIN_ASSIGNED = 0.5


def warn(message):
    print(f'rnakinet-annotate-reads: {message}', file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reads', required=True,
                        help='rnakinet-score-reads output (csv)')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--assignments',
                        help='read assignment table (tsv with a header): '
                             'read_id and one or more feature columns '
                             '(e.g. transcript, gene, gene_name), one row '
                             'per read, from any tool')
    source.add_argument('--transcriptome-bam',
                        help='or reads aligned to the transcriptome: each '
                             "read's transcript from its primary alignment")
    genes = parser.add_mutually_exclusive_group()
    genes.add_argument('--gtf',
                       help='with --transcriptome-bam: annotation GTF '
                            'matching the transcriptome (optionally '
                            'gzipped), for gene ids')
    genes.add_argument('--transcript-gene-table',
                       help='with --transcriptome-bam: tab-separated table '
                            'with columns transcript and gene, optionally '
                            'gene_name')
    parser.add_argument('--output', required=True,
                        help='read table (tsv); its record is written next '
                             'to it (<output>.json)')
    args = parser.parse_args(argv)
    if (args.gtf or args.transcript_gene_table) and args.assignments:
        parser.error('--gtf and --transcript-gene-table go with '
                     '--transcriptome-bam')

    try:
        predictions = kinetics.read_predictions(args.reads)
        if args.assignments:
            assignments = kinetics.read_assignments(args.assignments)
        else:
            assignments = kinetics.read_alignments(args.transcriptome_bam)
            if assignments.empty:
                sys.exit(f'no primary alignments in '
                         f'{args.transcriptome_bam}')
            table = None
            if args.gtf:
                table = kinetics.read_gtf(args.gtf)
            elif args.transcript_gene_table:
                table = kinetics.read_transcript_gene_table(
                    args.transcript_gene_table)
            if table is not None:
                assignments = kinetics.assign_genes(assignments, table)
                missing = assignments['gene'].isna().sum()
                if missing:
                    warn(f'{missing} reads align to transcripts not in '
                         'the annotation (no gene)')
    except ValueError as error:
        sys.exit(f'rnakinet-annotate-reads: {error}')

    reads = kinetics.annotate_reads(predictions, assignments)
    assigned = int(reads['assigned'].sum())
    share = assigned / len(reads) if len(reads) else 0.0
    print(f'{assigned} of {len(reads)} reads assigned ({share:.1%}); '
          f'{int(reads["mod_score"].notna().sum())} scored',
          file=sys.stderr)
    if assigned == 0:
        sys.exit('rnakinet-annotate-reads: no read is assigned: check '
                 'that the read ids match')
    if share < MIN_ASSIGNED:
        warn(f'only {share:.1%} of the reads are assigned: check that the '
             'assignments are of these reads (same run and basecalling)')
    reads.to_csv(args.output, sep='\t', index=False)
    provenance.write_record(
        args.output, provenance.read_record(args.reads), 'annotate_reads',
        {'reads': args.reads,
         'assignments': args.assignments or args.transcriptome_bam,
         'annotation': args.gtf or args.transcript_gene_table,
         'reads_total': len(reads), 'reads_assigned': assigned,
         'share_assigned': share})


if __name__ == '__main__':
    main()

"""Per-sample kinetics: read counts, fraction labeled, decay rate and
half-life per feature (e.g. transcript or gene), from a calibrated read
table (rnakinet-calibrate-reads): each feature's labeled fraction is
estimated from its reads' llr. The tables are the input of
rnakinet-differential-kinetics."""
import argparse
import sys

from rnakinet import kinetics, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reads', required=True,
                        help='read table from rnakinet-calibrate-reads '
                             '(tsv)')
    parser.add_argument('--feature', required=True,
                        help='read table column to count reads by (e.g. '
                             'transcript or gene)')
    parser.add_argument('--tl', type=float, required=True,
                        help='labeling time: hours the cells were exposed '
                             'to the analog (5EU or 4SU)')
    parser.add_argument('--use-uncalibrated', action='store_true',
                        help='count scored reads with a score above '
                             f'{kinetics.THRESHOLD} as labeled instead of '
                             'estimating fractions from the llr (for '
                             'read tables without llr, e.g. from models '
                             'without a score reference). These fractions '
                             'are biased: they shrink differences between '
                             'conditions, most for genes with short reads')
    parser.add_argument('--output', required=True,
                        help='kinetics table (tsv); its record is written '
                             'next to it (<output>.json)')
    args = parser.parse_args(argv)
    if args.tl <= 0:
        parser.error('--tl must be positive')

    try:
        reads = kinetics.read_reads(args.reads)
        counts = kinetics.count_reads(
            reads, args.feature, calibrated=not args.use_uncalibrated)
    except ValueError as error:
        hint = ('' if args.use_uncalibrated or 'llr' not in str(error)
                else ', or use --use-uncalibrated')
        sys.exit(f'rnakinet-sample-kinetics: {error}{hint}')
    if counts.empty:
        sys.exit(f'rnakinet-sample-kinetics: no read has a {args.feature}')
    kinetics.add_rates(counts, args.tl).to_csv(args.output, sep='\t',
                                               index=False)
    provenance.write_record(
        args.output, provenance.read_record(args.reads), 'sample_kinetics',
        {'reads': args.reads, 'feature': args.feature, 'tl': args.tl,
         'calibrated': not args.use_uncalibrated,
         'features': len(counts),
         'reads_counted': int(counts['reads'].sum()),
         'reads_scored': int(counts['reads_scored'].sum())})


if __name__ == '__main__':
    main()

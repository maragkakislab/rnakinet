"""Synthesis and decay rates per condition and their differences between
two conditions, from the rnakinet-sample-kinetics tables of several
samples."""
import argparse

from rnakinet import kinetics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', required=True,
                        help='tab-separated sample sheet: columns sample, '
                             "condition, path (the sample's "
                             'rnakinet-sample-kinetics table; all '
                             'transcript or all gene level), optionally tl '
                             '(labeling time, hours) and norm (relative '
                             'library scaling that restores global '
                             'differences, e.g. total RNA per cell)')
    parser.add_argument('--baseline', required=True,
                        help='baseline condition')
    parser.add_argument('--treatment', required=True,
                        help='treatment condition')
    parser.add_argument('--tl', type=float,
                        help='labeling time in hours, for samples without '
                             'a tl in the sheet')
    parser.add_argument('--min-reads', type=int, default=1,
                        help='keep transcripts/genes with at least this '
                             'many scored reads in every sample (default '
                             '1); expression is tested on all their reads')
    parser.add_argument('--n-cpus', type=int,
                        help='CPUs for DESeq2 (default: all)')
    parser.add_argument('--output-rates', required=True,
                        help='rates per transcript/gene and condition '
                             '(tsv)')
    parser.add_argument('--output-comparison', required=True,
                        help='treatment vs baseline per transcript/gene '
                             '(tsv)')
    args = parser.parse_args(argv)
    if args.tl is not None and args.tl <= 0:
        parser.error('--tl must be positive')

    rates, comparison = kinetics.differential_kinetics(
        kinetics.read_sample_sheet(args.samples), args.baseline,
        args.treatment, tl=args.tl, min_reads=args.min_reads,
        n_cpus=args.n_cpus)
    rates.to_csv(args.output_rates, sep='\t', index=False)
    comparison.to_csv(args.output_comparison, sep='\t', index=False)


if __name__ == '__main__':
    main()

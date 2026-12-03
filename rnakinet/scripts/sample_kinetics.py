"""Per-sample kinetics: read counts, fraction labeled, decay rate and
half-life per feature (e.g. transcript or gene), from rnakinet-call-reads
predictions and a table assigning reads to features. With --reference,
the labeled fraction is estimated from the read scores, calibrated for
the run and for read length, instead of counting called reads. The
tables are the input of rnakinet-differential-kinetics."""
import argparse
import json
import sys

from rnakinet import kinetics


def warn(message):
    print(f'rnakinet-sample-kinetics: {message}', file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', required=True,
                        help='rnakinet-call-reads output (csv)')
    parser.add_argument('--assignments', required=True,
                        help='tab-separated table with a header: read_id '
                             'and one or more feature columns (e.g. '
                             'transcript, gene), one row per read; e.g. '
                             'from rnakinet-assign-reads')
    parser.add_argument('--feature', required=True,
                        help='assignments column to count reads by (e.g. '
                             'transcript or gene)')
    parser.add_argument('--tl', type=float, required=True,
                        help='labeling time: hours the cells were exposed '
                             'to the analog (5EU or 4SU)')
    parser.add_argument('--threshold', type=float,
                        help='call a read labeled if its score is above '
                             'this (default: the calls of the model, '
                             'column mod_prediction)')
    parser.add_argument('--reference',
                        help="the scoring model's score reference (.npz, "
                             'rnakinet-build-reference): estimate each '
                             "feature's labeled fraction from its reads' "
                             'scores, calibrated for this run and read '
                             'length (needs signal_len in the predictions)')
    parser.add_argument('--calibration-log',
                        help='with --reference: write the run\'s fit '
                             '(alpha, beta, labeled share per length bin) '
                             'here (json)')
    parser.add_argument('--output', required=True,
                        help='kinetics table (tsv)')
    args = parser.parse_args(argv)
    if args.tl <= 0:
        parser.error('--tl must be positive')
    if args.calibration_log and not args.reference:
        parser.error('--calibration-log needs --reference')

    predictions = kinetics.read_predictions(args.predictions,
                                            args.threshold)
    assignments = kinetics.read_assignments(args.assignments)
    if args.feature not in assignments.columns:
        parser.error(f'no column {args.feature!r} in {args.assignments}')
    assigned = set(assignments.loc[assignments[args.feature].notna(),
                                   'read_id'])
    predicted = set(predictions['read_id'])
    used = len(assigned & predicted)
    if used == 0:
        sys.exit(f'no predicted read has a {args.feature} in '
                 f'{args.assignments}: check that the read ids match')
    print(f'{used} reads used: {len(predicted) - used} of {len(predicted)} '
          f'predicted reads have no {args.feature}, '
          f'{len(assigned) - used} of {len(assigned)} assigned reads have '
          'no prediction', file=sys.stderr)
    if len(assigned) - used > 0.05 * len(assigned):
        warn('over 5% of the assigned reads have no prediction: read '
             'counts cover only the predicted reads, so they understate '
             'expression (rnakinet-differential-kinetics tests read '
             'counts)')

    if args.reference:
        from rnakinet import calibration

        reference = calibration.Reference.load(args.reference)
        try:
            counts, fit = kinetics.calibrated_counts(
                predictions, assignments, args.feature, reference)
        except ValueError as error:
            sys.exit(f'rnakinet-sample-kinetics: {error}')
        print(f'calibration on {fit.reads} reads: alpha {fit.alpha:.3f}, '
              f'beta {fit.beta:.3f}', file=sys.stderr)
        if args.calibration_log:
            with open(args.calibration_log, 'w') as handle:
                json.dump({'reads': fit.reads, 'alpha': fit.alpha,
                           'beta': fit.beta,
                           'labeled_share': fit.omega.tolist(),
                           'length_bin_edges':
                               reference.edges[1:-1].tolist()},
                          handle, indent=1)
    else:
        counts = kinetics.count_reads(predictions, assignments,
                                      args.feature)
    kinetics.add_rates(counts, args.tl).to_csv(args.output, sep='\t',
                                               index=False)


if __name__ == '__main__':
    main()

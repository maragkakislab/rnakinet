"""Calibrate a run's read scores: fit the run's score distribution
against the score reference of the model that scored the reads (a shift
and scale of the scores and a labeled share per read-length bin), then
add each read's log-likelihood ratio of labeled vs unlabeled (llr).
rnakinet-sample-kinetics estimates labeled fractions from it."""
import argparse
import sys

import numpy as np

from rnakinet import calibration, kinetics, provenance
from rnakinet.models.model_loader import (
    checkpoint_path, checkpoint_reference, default_models, load_checkpoint)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reads', required=True,
                        help='read table from rnakinet-annotate-reads '
                             '(tsv)')
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument('--model-name', choices=list(default_models),
                       help='the packaged model that scored the reads')
    model.add_argument('--model-path',
                       help='the checkpoint that scored the reads, with '
                            'its score reference (rnakinet-build-reference)')
    parser.add_argument('--fit-column', default='assigned',
                        help='True/False column of the read table: the '
                             'run is fitted on the reads where it is True '
                             '(default: %(default)s)')
    parser.add_argument('--skip-model-check', action='store_true',
                        help='proceed when the read table has no record of '
                             'the model that scored it, or a different one')
    parser.add_argument('--output', required=True,
                        help='read table with an llr column (tsv); the '
                             "run's fit is recorded next to it "
                             '(<output>.json)')
    args = parser.parse_args(argv)

    path = checkpoint_path(args.model_name, args.model_path)
    try:
        reads = kinetics.read_reads(args.reads)
        record = provenance.read_record(args.reads)
        checkpoint = load_checkpoint(path)
        check = provenance.check_model(
            record, provenance.weights_sha256(checkpoint['state_dict']),
            args.reads, args.skip_model_check)
        reference = checkpoint_reference(checkpoint)
        del checkpoint
        if reference is None:
            raise ValueError(f'{path} has no score reference; make one '
                             'with rnakinet-build-reference, or use '
                             'rnakinet-sample-kinetics --use-uncalibrated')
        if reads['signal_len'].isna().any():
            raise ValueError('reads without signal_len: score them with '
                             'rnakinet-score-reads >= 3.0')
        if args.fit_column not in reads or \
                reads[args.fit_column].dtype != bool:
            raise ValueError(f'--fit-column {args.fit_column!r} must be a '
                             'True/False column of the read table')
        # reads outside the model's length limits have no score: they
        # are neither fitted nor given an llr
        scored = reads['mod_score'].notna().to_numpy()
        fit_rows = reads[args.fit_column].to_numpy() & scored
        if fit_rows.sum() < 1000:
            raise ValueError(f'only {fit_rows.sum()} scored reads to fit '
                             'the run on (need 1000)')
    except ValueError as error:
        sys.exit(f'rnakinet-calibrate-reads: {error}')

    scores = reads['mod_score'].to_numpy()
    lengths = reads['signal_len'].to_numpy()
    fit = calibration.fit_run(reference, scores[fit_rows],
                              lengths[fit_rows])
    llr = np.full(len(reads), np.nan)
    llr[scored] = calibration.log_likelihood_ratio(
        reference, fit, scores[scored], lengths[scored])
    reads['llr'] = llr
    print(f'run fitted on {fit.reads} reads: alpha {fit.alpha:.3f}, '
          f'beta {fit.beta:.3f}', file=sys.stderr)
    reads.to_csv(args.output, sep='\t', index=False, float_format='%.6g')
    thresholds = fit.thresholds(reference)[reference.bins(lengths)]
    above = calibration.logit(scores[fit_rows]) > thresholds[fit_rows]
    provenance.write_record(args.output, record, 'calibrate_reads', {
        'reads': args.reads,
        'model_name': args.model_name,
        'model_path': args.model_path,
        'model_check': check,
        'fit_column': args.fit_column,
        'reads_fitted': fit.reads,
        'alpha': fit.alpha,
        'beta': fit.beta,
        'labeled_share': fit.omega.tolist(),
        'length_bin_edges': reference.edges[1:-1].tolist(),
        'fraction_above_fitted_thresholds': float(above.mean()),
    })


if __name__ == '__main__':
    main()

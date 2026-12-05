"""Add a score reference to a model checkpoint, for
rnakinet-calibrate-reads: the score densities of unlabeled and labeled
reads by read length, from runs the model was trained on, scored on
reads it did not train on (e.g. a held-out split). Writes a copy of the
checkpoint with the reference; the weights are unchanged."""
import argparse
import sys

import pandas as pd

from rnakinet import calibration, kinetics, provenance
from rnakinet.models.model_loader import (
    load_checkpoint, save_with_reference)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True,
                        help='the checkpoint that scored the runs')
    parser.add_argument('--runs', required=True,
                        help='tab-separated table: run (name), kind '
                             '(labeled or unlabeled), control (for labeled '
                             'runs: the unlabeled run of the same batch), '
                             'reads (the run\'s rnakinet-annotate-reads '
                             'table)')
    parser.add_argument('--fit-column', default='assigned',
                        help='True/False column of the read tables: only '
                             'reads where it is True are used, as in '
                             'rnakinet-calibrate-reads (default: '
                             '%(default)s)')
    parser.add_argument('--skip-model-check', action='store_true',
                        help='proceed when a read table has no record of '
                             'the model that scored it, or a different one')
    parser.add_argument('--output', required=True,
                        help='checkpoint with the reference (.ckpt)')
    args = parser.parse_args(argv)

    runs = pd.read_csv(args.runs, sep='\t', dtype=str)
    missing = {'run', 'kind', 'control', 'reads'} - set(runs.columns)
    if missing:
        parser.error(f'{args.runs}: missing column(s) {sorted(missing)}')
    bad = set(runs['kind']) - {'labeled', 'unlabeled'}
    if bad:
        parser.error(f'{args.runs}: kind must be labeled or unlabeled, '
                     f'not {sorted(bad)}')
    if runs['run'].duplicated().any():
        parser.error(f'{args.runs}: duplicated run names')

    checkpoint = load_checkpoint(args.model_path)
    sha256 = provenance.weights_sha256(checkpoint['state_dict'])
    unlabeled, labeled = {}, {}
    try:
        for row in runs.itertuples(index=False):
            provenance.check_model(provenance.read_record(row.reads),
                                   sha256, row.reads, args.skip_model_check)
            reads = kinetics.read_reads(row.reads)
            if reads['signal_len'].isna().any():
                raise ValueError(f'{row.reads}: reads without signal_len')
            if args.fit_column not in reads or \
                    reads[args.fit_column].dtype != bool:
                raise ValueError(f'{row.reads}: no True/False column '
                                 f'{args.fit_column!r}')
            # scored reads only (none outside the length limits)
            reads = reads[reads[args.fit_column]
                          & reads['mod_score'].notna()]
            print(f'{row.run}: {len(reads)} scored reads', file=sys.stderr)
            values = (reads['mod_score'].to_numpy(),
                      reads['signal_len'].to_numpy())
            if row.kind == 'unlabeled':
                unlabeled[row.run] = values
            elif not isinstance(row.control, str) or not row.control:
                raise ValueError(f'labeled run {row.run} needs a control')
            else:
                labeled[row.run] = (*values, row.control)
        reference = calibration.build_reference(unlabeled, labeled)
    except ValueError as error:
        sys.exit(f'rnakinet-build-reference: {error}')
    save_with_reference(checkpoint, reference, args.output)
    print(f'reference from {len(unlabeled)} unlabeled and {len(labeled)} '
          f'labeled runs: {args.output}', file=sys.stderr)


if __name__ == '__main__':
    main()

"""Build a model's score reference for rnakinet-sample-kinetics
--reference: the score densities of unlabeled and labeled reads by read
length, from runs the model was trained on (scored on reads it did not
train on, such as a held-out split)."""
import argparse
import sys

import pandas as pd

from rnakinet import calibration, kinetics


def read_run(row, feature):
    reads = kinetics.read_predictions(row['predictions'])
    lengths = row.get('lengths')
    if isinstance(lengths, str) and lengths:
        table = pd.read_csv(lengths, sep='\t',
                            usecols=['read_id', 'signal_len'])
        reads = reads.drop(columns='signal_len', errors='ignore') \
            .merge(table.drop_duplicates('read_id'), on='read_id')
    if 'signal_len' not in reads.columns:
        raise ValueError(f"{row['run']}: no signal_len in the predictions "
                         "and no lengths table")
    assignments = row.get('assignments')
    if isinstance(assignments, str) and assignments:
        table = kinetics.read_assignments(assignments)
        if feature not in table.columns:
            raise ValueError(f'{assignments}: no column {feature!r}')
        keep = table.loc[table[feature].notna(), 'read_id']
        reads = reads[reads['read_id'].isin(keep)]
    if reads.empty:
        raise ValueError(f"{row['run']}: no reads")
    return (reads['mod_score'].to_numpy(),
            reads['signal_len'].to_numpy())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', required=True,
                        help='tab-separated table: run (name), kind '
                             '(labeled or unlabeled), control (for '
                             'labeled runs: the unlabeled run of the same '
                             'batch), predictions (rnakinet-call-reads '
                             'output), optionally assignments (read '
                             'assignment table: only reads with a '
                             '--feature are used, as in '
                             'rnakinet-sample-kinetics) and lengths '
                             '(read_id, signal_len; for predictions '
                             'without signal_len)')
    parser.add_argument('--feature', default='gene',
                        help='assignments column whose reads are used '
                             '(default: %(default)s)')
    parser.add_argument('--output', required=True,
                        help='reference (.npz)')
    args = parser.parse_args(argv)

    runs = pd.read_csv(args.runs, sep='\t', dtype=str)
    missing = {'run', 'kind', 'predictions'} - set(runs.columns)
    if missing:
        parser.error(f'{args.runs}: missing column(s) {sorted(missing)}')
    bad = set(runs['kind']) - {'labeled', 'unlabeled'}
    if bad:
        parser.error(f'{args.runs}: kind must be labeled or unlabeled, '
                     f'not {sorted(bad)}')
    if runs['run'].duplicated().any():
        parser.error(f'{args.runs}: duplicated run names')

    unlabeled, labeled = {}, {}
    try:
        for _, row in runs.iterrows():
            scores, lengths = read_run(row, args.feature)
            print(f"{row['run']}: {len(scores)} reads", file=sys.stderr)
            if row['kind'] == 'unlabeled':
                unlabeled[row['run']] = (scores, lengths)
            else:
                control = row.get('control')
                if not isinstance(control, str) or not control:
                    parser.error(f"labeled run {row['run']} needs a "
                                 'control')
                labeled[row['run']] = (scores, lengths, control)
        reference = calibration.build_reference(unlabeled, labeled)
    except ValueError as error:
        sys.exit(f'rnakinet-build-reference: {error}')
    reference.save(args.output)
    print(f'reference from {len(unlabeled)} unlabeled and {len(labeled)} '
          f'labeled runs: {args.output}', file=sys.stderr)


if __name__ == '__main__':
    main()

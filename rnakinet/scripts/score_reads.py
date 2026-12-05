import argparse
import json
import os
import sys
import warnings
from importlib.metadata import version

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from rnakinet.data_utils.dataloading_pod5_batched import (
    InferenceDataset, collate_variable, read_id_set)
from rnakinet.data_utils.workers import worker_init_fn_inference
from rnakinet import provenance
from rnakinet.models.model_loader import (
    arch_map, checkpoint_path, default_models, get_arch, inference_lengths,
    input_mode, load_checkpoint)


def fail(message):
    sys.exit(f'rnakinet-score-reads: {message}')


def pod5_files(paths):
    """The POD5 files of the given files and directories (searched
    recursively). A file reached twice (by real path) is an error: the
    inputs overlap."""
    reached = {}
    for input_path in paths:
        if os.path.isdir(input_path):
            found = [os.path.join(root, name)
                     for root, _, names in os.walk(input_path)
                     for name in names if name.lower().endswith('.pod5')]
        elif os.path.isfile(input_path):
            found = ([input_path] if input_path.lower().endswith('.pod5')
                     else [])
        else:
            fail(f'{input_path} is not a file or directory')
        for path in sorted(found):
            reached.setdefault(os.path.realpath(path), []).append(
                (input_path, path))
    for real, via in reached.items():
        if len(via) > 1:
            fail(f'{real} is reached more than once (from '
                 + ', '.join(i for i, _ in via) + '): give each POD5 '
                 'file once')
    return [via[0][1] for via in reached.values()]


def read_inventory(files):
    """Every read of the POD5 files: read_id, signal_len (its samples)
    and file, from the files' read tables (no signal is loaded). An
    unreadable file or a read id in more than one file is an error."""
    import uuid

    from pod5 import Reader

    parts = []
    for path in files:
        try:
            with Reader(path) as reader:
                table = reader.read_table.read_all().select(
                    ['read_id', 'num_samples'])
        except Exception as error:
            fail(f'cannot read POD5 file {path}: {error}')
        parts.append(pd.DataFrame({
            'read_id': [str(uuid.UUID(bytes=b))
                        for b in table.column('read_id').to_pylist()],
            'signal_len': table.column('num_samples').to_numpy()
            .astype('int64'),
            'file': path}))
    reads = pd.concat(parts, ignore_index=True)
    repeated = reads[reads['read_id'].duplicated(keep=False)]
    if len(repeated):
        first = repeated['read_id'].iloc[0]
        where = repeated.loc[repeated['read_id'] == first, 'file']
        fail(f'{repeated["read_id"].nunique()} read ids are in the POD5 '
             f'files more than once, e.g. {first} in '
             + ', '.join(where) + ': give each read once')
    return reads


def run(args):
    print('CUDA', torch.cuda.is_available(), file=sys.stderr)

    files = pod5_files(args.path)
    print(f'Number of pod5 files found: {len(files)}', file=sys.stderr)
    if len(files) == 0:
        fail('no POD5 files found')
    inventory = read_inventory(files)
    reads_in_files = len(inventory)

    # Load model path and architecture based on param choice.
    if args.model_name:
        model_path = checkpoint_path(model_name=args.model_name)
        arch = default_models[args.model_name]['arch']
        print('Using pretrained model', args.model_name, 'with checkpoint', model_path, file=sys.stderr)
        arch_class = get_arch(arch)

    if args.model_path:
        model_path = args.model_path
        print('Using checkpoint', model_path, file=sys.stderr)
        arch_class = get_arch(args.arch)
    # the architecture's hyperparameters as trained (e.g. layer sizes)
    model = arch_class(**json.loads(args.arch_hyperparams))

    # the architecture sets the preprocessing the model was trained with
    mode = input_mode(arch_class)
    pad_reads = mode == 'padded'
    # length limits not given: the architecture's defaults
    default_max_len, default_crop = inference_lengths(arch_class)
    if args.max_len is None:
        args.max_len = default_max_len
    if args.crop is None:
        args.crop = default_crop
    if pad_reads and not args.max_len:
        raise ValueError(f'{arch_class.__name__} pads reads to --max-len: '
                         f'it cannot be 0')

    checkpoint = load_checkpoint(model_path)
    model.load_state_dict(checkpoint['state_dict'])
    weights_sha256 = provenance.weights_sha256(checkpoint['state_dict'])
    del checkpoint
    model.eval()

    # unpadded reads keep their own lengths and cannot be stacked into
    # batches larger than one
    if mode == 'unpadded' and args.batch_size > 1:
        warnings.warn(f'reads are not padded; using --batch-size 1 '
                      f'instead of {args.batch_size}')
        args.batch_size = 1

    if torch.cuda.is_available() and not args.use_cpu:
        model.cuda()
    else:
        model.cpu()
        
    read_ids = None
    if args.read_ids:
        read_ids = read_id_set(args.read_ids)
        inventory = inventory[inventory['read_id'].isin(read_ids)]
        # report missing reads: a wrong --path or ids file would otherwise
        # silently give fewer predictions
        found = len(inventory)
        print(f'Found {found} of {len(read_ids)} listed reads in the POD5 '
              f'files', file=sys.stderr)
        if found == 0:
            fail(f'none of the reads in {args.read_ids} are in the POD5 '
                 'files')
    # reads outside the length limits are written unscored
    kept = (inventory['signal_len'] - args.skip).clip(lower=0)
    too_short = kept < args.min_len
    too_long = (kept > args.max_len) if args.max_len \
        else pd.Series(False, index=inventory.index)
    dset = InferenceDataset(files=files, max_len=args.max_len,
                            min_len=args.min_len, skip=args.skip,
                            crop=args.crop,
                            pad_reads=pad_reads, read_ids=read_ids)
    
    dataloader = DataLoader(
        dset,
        batch_size=args.batch_size,
        num_workers=min([args.max_workers, len(dset.files)]),
        pin_memory=False,
        worker_init_fn=worker_init_fn_inference,
        collate_fn=collate_variable if mode == 'variable' else None,
    )

    id_to_pred = {}
    with torch.no_grad():
        for batch in tqdm(dataloader):
            device = ('cuda' if torch.cuda.is_available()
                      and not args.use_cpu else 'cpu')
            if mode == 'variable':
                inputs, lengths, ids = batch
                outputs = model(inputs.to(device), lengths)
            else:
                inputs, ids = batch
                outputs = model(inputs.to(device))

            for readid, probab in zip(ids['readid'],
                                      outputs.cpu().numpy()):
                assert len(probab) == 1
                id_to_pred[readid] = probab[0]

    # every read, scored or not (mod_score empty outside the length
    # limits); signal_len: the read's length in signal samples, for the
    # length-aware calibration (rnakinet-calibrate-reads)
    df = pd.DataFrame({'read_id': inventory['read_id'].to_numpy(),
                       'mod_score': inventory['read_id'].map(id_to_pred)
                       .to_numpy(dtype=float),
                       'signal_len': inventory['signal_len'].to_numpy()})
    scored = int(df['mod_score'].notna().sum())
    short, long = int(too_short.sum()), int(too_long.sum())
    missed = len(df) - scored - short - long
    print(f'{len(df)} reads: {scored} scored, {short} too short, {long} too '
          f'long', file=sys.stderr)
    if missed:
        warnings.warn(f'{missed} reads within the length limits were not '
                      'scored')
    if len(df) - scored > 0.2 * len(df):
        limits = f'at least {args.skip + args.min_len}'
        if args.max_len:
            limits += f' and at most {args.skip + args.max_len}'
        warnings.warn(
            f'{len(df) - scored} of {len(df)} reads are outside the length '
            f'limits ({limits} signal samples: --skip, --min-len, '
            '--max-len) and are written unscored: check that the data '
            'suit the model')
    df.to_csv(args.output, index=False)
    provenance.write_record(args.output, None, 'score_reads', {
        'model_name': args.model_name,
        'model_path': None if args.model_name else model_path,
        'weights_sha256': weights_sha256,
        'arch': args.arch or default_models[args.model_name]['arch'],
        'arch_hyperparams': json.loads(args.arch_hyperparams),
        'modification': (default_models[args.model_name]['modification']
                         if args.model_name else 'unknown'),
        'pod5_files': len(files),
        'read_ids': args.read_ids,
        'listed_reads_found': found if args.read_ids else None,
        'max_len': args.max_len,
        'min_len': args.min_len,
        'skip': args.skip,
        'crop': args.crop,
        'batch_size': args.batch_size,
        'reads_in_pod5_files': reads_in_files,
        'reads_written': len(df),
        'reads_scored': scored,
        'reads_too_short': short,
        'reads_too_long': long,
    })


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Score the reads in POD5 files: the evidence that each '
                    'read is labeled',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument('--version', action='version', version=f'%(prog)s {version("rnakinet")}')
    
    # input
    parser.add_argument('--pod5-files', type=str, required=False, nargs='+', help=argparse.SUPPRESS)
    parser.add_argument('--path', type=str, required=False, nargs='+', help='Paths to POD5 files or directories containing POD5 files') # TODO change from pod5 files to something that can include fast5 (and add fast5 support)
    parser.add_argument('--read-ids', type=str,
                        help='File with one read id per line: the table '
                             'has only these reads')
   
    # model options
    model_group = parser.add_mutually_exclusive_group(required=True)
    helpstring = 'Name of a pretrained model to use. Choices:\n' + '\n'.join(
        f"  {model_name}: {model_info['tip']}" for model_name, model_info in default_models.items())
    model_group.add_argument('--model-name', type=str, choices=list(default_models.keys()), help=helpstring)
    model_group.add_argument('--model-path', type=str, help='Path to model weights. Must be used in conjunction with --arch')
    parser.add_argument('--arch-hyperparams', type=str, default='{}',
                        help='Hyperparameters the model was built with, as '
                             'a JSON object (default: the architecture\'s '
                             'defaults)')
    parser.add_argument('--arch', type=str, help=f'Architecture of the model: one of {list(arch_map)}, or <file.py>:<class> for one outside the package. Must be used in conjunction with --model-path')
    model_group.add_argument('--kit', type=str, choices=['r9', 'r10'], help=argparse.SUPPRESS) # deprecated, use --model-name instead
    
    # output
    parser.add_argument('--output', type=str, required=True,
                        help='output csv (read_id, mod_score, signal_len): '
                             'every read, mod_score empty for reads outside '
                             'the length limits; a record of the model and '
                             'options is written next to it (<output>.json)')

    # inference params
    parser.add_argument('--max-workers', type=int, default=16, help='Maximum number of workers for data loading (default: %(default)s)')
    parser.add_argument('--batch-size', type=int, default=1, help='Batch size for data loading (default: %(default)s)')
    parser.add_argument('--max-len', type=int, default=None,
                        help='Skip reads longer than this many signal '
                             'samples after --skip; 0: no limit (default: '
                             "the architecture's: 0 for v3.0, 400000 for "
                             'v2.0)')
    parser.add_argument('--min-len', type=int, default=5000, help='Minimum length of the signal sequence to process (default: %(default)s)')
    parser.add_argument('--skip', type=int, default=5000, help='How many signal steps to skip at the beginning of each sequence (trimming) (default: %(default)s)')
    parser.add_argument('--crop', type=int, default=None,
                        help='Score only the first CROP samples of longer '
                             "reads; 0: whole reads (default: the "
                             "architecture's: 200000 for v3.0, 0 for "
                             'v2.0)')
    parser.add_argument('--use-cpu', action='store_true', help='Use CPU for computation instead of GPU')
    
    args = parser.parse_args(argv)

    # warnings and checks
    if args.pod5_files:
        warnings.warn("--pod5-files is deprecated and will be removed in a future release. Use --path instead.", FutureWarning, stacklevel=2)
        if not args.path:
            args.path = args.pod5_files
        else:
            args.path.extend(args.pod5_files)

    if not (args.path or args.pod5_files):
        parser.error('--path is required')

    if args.kit:
        warnings.warn("--kit is deprecated and will be removed in a future release. Use --model-name instead.", FutureWarning, stacklevel=2)
        if args.kit == 'r9':
            parser.error('the R9 model (r9_5EU_v1.0) was removed in '
                         'rnakinet 3.0; use rnakinet 2.0.1 for R9 data')
        elif args.kit == 'r10':
            args.model_name = 'r10_5EU_v2.0'
            
    if args.model_path and not args.arch:
        parser.error('--arch must be explicitly specified when using --model-path')
    if args.arch and not args.model_path:
        parser.error('--model-path is required when using --arch')

    run(args)


def inference_main():
    """rnakinet-inference, the name of rnakinet-score-reads before 3.0."""
    warnings.warn('rnakinet-inference is deprecated and will be removed in '
                  'a future release; use rnakinet-score-reads', FutureWarning,
                  stacklevel=2)
    main()


if __name__ == '__main__':
    main()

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
    InferenceDataset, collate_variable, pod5_read_ids, read_id_set)
from rnakinet.data_utils.workers import worker_init_fn_inference
from rnakinet import provenance
from rnakinet.models.model_loader import (
    arch_map, checkpoint_path, default_models, get_arch, inference_lengths,
    input_mode, load_checkpoint)


def run(args):
    print('CUDA', torch.cuda.is_available(), file=sys.stderr)

    files = []
    for input_path in args.path:
        if os.path.isdir(input_path):
            # If the input path is a directory, search recursively for POD5 files.
            for root, _, filenames in os.walk(input_path):
                for fname in filenames:
                    if fname.lower().endswith('.pod5'):
                        files.append(os.path.join(root, fname))
        elif os.path.isfile(input_path):
            if input_path.lower().endswith('.pod5'):
                files.append(input_path)
        else:
            raise Exception(f'Path {input_path} is not a valid file or directory')

    print(f'Number of pod5 files found: {len(files)}', file=sys.stderr)
    if len(files) == 0:
        raise Exception(f'No pod5 files found')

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
        # report missing reads: a wrong --path or ids file would otherwise
        # silently give fewer predictions
        found = sum(r in read_ids for f in files for r in pod5_read_ids(f))
        print(f'Found {found} of {len(read_ids)} listed reads in the POD5 '
              f'files', file=sys.stderr)
        if found == 0:
            raise Exception(f'None of the reads in {args.read_ids} are in '
                            f'the POD5 files')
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

    id_to_pred, id_to_len = {}, {}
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

            readid_probs = zip(ids['readid'], outputs.cpu().numpy(),
                               ids['signal_len'])
            for readid, probab, length in readid_probs:
                assert len(probab) == 1
                id_to_pred[readid] = probab[0]
                id_to_len[readid] = int(length)

    if not id_to_pred:
        upper = (f'--skip + --max-len = {args.skip + args.max_len}'
                 if args.max_len else 'no upper limit')
        warnings.warn(
            'no reads passed the length filter (between --skip + --min-len '
            f'= {args.skip + args.min_len} and {upper} signal samples); '
            'writing an empty table')
    # signal_len: the read's length in signal samples, for the
    # length-aware calibration (rnakinet-calibrate-reads)
    df = pd.DataFrame({'read_id': list(id_to_pred),
                       'mod_score': list(id_to_pred.values()),
                       'signal_len': [id_to_len[r] for r in id_to_pred]})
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
        'reads_scored': len(df),
    })


def main():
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
                        help='File with one read id per line: predict only '
                             'these reads')
   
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
                        help='output csv (read_id, mod_score, signal_len); '
                             'a record of the model and options is written '
                             'next to it (<output>.json)')

    # inference params
    parser.add_argument('--max-workers', type=int, default=16, help='Maximum number of workers for data loading (default: %(default)s)')
    parser.add_argument('--batch-size', type=int, default=1, help='Batch size for data loading (default: %(default)s)')
    parser.add_argument('--max-len', type=int, default=None,
                        help='Skip reads longer than this many signal '
                             'samples after --skip; 0: no limit (default: '
                             "the architecture's: 0 for v3.0, 400000 for "
                             'v1.0 and v2.0)')
    parser.add_argument('--min-len', type=int, default=5000, help='Minimum length of the signal sequence to process (default: %(default)s)')
    parser.add_argument('--skip', type=int, default=5000, help='How many signal steps to skip at the beginning of each sequence (trimming) (default: %(default)s)')
    parser.add_argument('--crop', type=int, default=None,
                        help='Score only the first CROP samples of longer '
                             "reads; 0: whole reads (default: the "
                             "architecture's: 200000 for v3.0, 0 for v1.0 "
                             'and v2.0)')
    parser.add_argument('--use-cpu', action='store_true', help='Use CPU for computation instead of GPU')
    
    args = parser.parse_args(sys.argv[1:])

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
            args.model_name = 'r9_5EU_v1.0'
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

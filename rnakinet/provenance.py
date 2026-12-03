"""Records that travel with the per-read and kinetics tables.

Each command writes <output>.json next to its table: the record of its
input table (if any) with an entry of its own, keyed by the command
(score_reads, annotate_reads, calibrate_reads, sample_kinetics). The
score_reads entry names the model and the SHA-256 of its weights, so
later steps can refuse a different model than the one that scored the
reads."""
import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version


def rnakinet_version():
    try:
        return version('rnakinet')
    except PackageNotFoundError:
        return 'unknown'


def record_path(table_path):
    return f'{table_path}.json'


def read_record(table_path):
    """The record next to a table, or None if there is none."""
    path = record_path(table_path)
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        return json.load(handle)


def write_record(table_path, upstream, step, entry):
    """Writes upstream (a record or None) plus {step: entry} next to the
    table; returns the record."""
    record = dict(upstream or {})
    record[step] = {'rnakinet_version': rnakinet_version(), **entry}
    with open(record_path(table_path), 'w') as handle:
        json.dump(record, handle, indent=1, default=str)
    return record


def weights_sha256(state_dict):
    """SHA-256 of a model's weights: tensor names, dtypes, shapes and
    values, in name order. Other checkpoint content (e.g. the score
    reference) does not enter it."""
    import torch

    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name]
        if not isinstance(tensor, torch.Tensor):
            continue
        t = tensor.detach().cpu().contiguous()
        digest.update(f'{name}|{t.dtype}|{tuple(t.shape)}|'.encode())
        digest.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def check_model(record, sha256, source, skip=False):
    """Raises ValueError unless the record's score_reads model has these
    weights. Without a score_reads record, raises unless skip; returns
    a short description of the outcome."""
    scored = (record or {}).get('score_reads')
    if scored is None or 'weights_sha256' not in scored:
        if skip:
            return 'skipped: no rnakinet-score-reads record'
        raise ValueError(f'{source}: no rnakinet-score-reads record '
                         f'({record_path(source)}), so the model that '
                         'scored the reads is unknown; use '
                         '--skip-model-check to proceed anyway')
    if scored['weights_sha256'] != sha256:
        if skip:
            return 'skipped: weights differ'
        model = scored.get('model_name') or scored.get('model_path')
        raise ValueError(f'{source}: the reads were scored by a different '
                         f'model ({model}); use the same model')
    return 'same weights'

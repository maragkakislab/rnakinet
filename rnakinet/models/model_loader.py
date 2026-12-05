import hashlib
import importlib.util
import os
import sys

from rnakinet.models.model import RNAkinet
from rnakinet.models.model_legacy import RNAkinet as RNAkinet_legacy
from rnakinet.models.model_v3 import RNAkinetV3

arch_map = {
    'v3.0': RNAkinetV3,
    'v2.0': RNAkinet,
    'v1.0': RNAkinet_legacy,
}


def get_arch(arch):
    """Model class of a packaged architecture name (arch_map), or of
    '<file.py>:<class>' for an architecture outside the package (e.g. an
    experimental one)."""
    if arch in arch_map:
        return arch_map[arch]
    path, sep, name = arch.rpartition(':')
    if not sep or not path.endswith('.py') or not os.path.isfile(path):
        raise ValueError(f"unknown architecture {arch!r}: use one of "
                         f"{list(arch_map)} or '<file.py>:<class>'")
    spec = importlib.util.spec_from_file_location(
        os.path.splitext(os.path.basename(path))[0], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def input_mode(arch_class):
    """How an architecture takes reads, set by its class (input_mode):
    'padded' (zero-padded to --max-len; v2.0), 'unpadded' (one read at a
    time; v1.0) or 'variable' (padded to the longest read of each batch,
    with the reads' lengths passed to the model; v3.0)."""
    return getattr(arch_class, 'input_mode', 'padded')


def inference_lengths(arch_class):
    """An architecture's default inference --max-len (0: no limit) and
    --crop (0: whole reads): v3.0 scores reads of any length, cut to their
    first 200k samples; the others drop reads longer than 400k samples."""
    return (getattr(arch_class, 'inference_max_len', 400000),
            getattr(arch_class, 'inference_crop', 0))

RELEASES = 'https://github.com/maragkakislab/rnakinet/releases/download'

# modification: the nucleoside analog the model detects (5EU or 4SU; 4SU
# models also apply to 4TU). url, sha256: the checkpoint is a release file
# (models-vX.Y releases), not in git; wheels include it, other installs
# download it on first use (checkpoint_path).
default_models = {
    'r9_5EU_v1.0': {
        'tip': '5EU, ONT R9 kit, RNAkinet v1 architecture',
        'modification': '5EU',
        'path': 'models/rnakinet_r9_5EU_unpad@v1.0.ckpt',
        'arch': 'v1.0',
    },
    'r10_5EU_v2.0': {
        'tip': '5EU, ONT R10 kit, RNAkinet v2 architecture',
        'modification': '5EU',
        'path': 'models/rnakinet_r10_5EU@v2.0.ckpt',
        'arch': 'v2.0',
    },
    'r10_5EU_v3.0': {
        'tip': '5EU, ONT R10 kit, RNAkinet v3 architecture',
        'modification': '5EU',
        'path': 'models/rnakinet_r10_5EU@v3.0.ckpt',
        'arch': 'v3.0',
        'url': f'{RELEASES}/models-v3.0/rnakinet_r10_5EU@v3.0.ckpt',
        'sha256': ('0c4f7ce64291648d47e2df66a8e51349'
                   'af73f6c0374e405e6578aa8ffa362059'),
    },
    'r10_4SU_v3.0': {
        'tip': '4SU or 4TU, ONT R10 kit, RNAkinet v3 architecture',
        'modification': '4SU',
        'path': 'models/rnakinet_r10_4SU@v3.0.ckpt',
        'arch': 'v3.0',
        'url': f'{RELEASES}/models-v3.0/rnakinet_r10_4SU@v3.0.ckpt',
        'sha256': ('ae427b5ce569bb67cd57cdd0f0cf1451'
                   'daed1b6595c0e8a46d8e6c416debc62d'),
    },
}

# checkpoint key of the score reference (rnakinet-build-reference)
REFERENCE_KEY = 'rnakinet_reference'

# directory of the package (the packaged models' 'path' is relative to it)
PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# environment variable naming the directory of downloaded checkpoints
MODEL_DIR_VARIABLE = 'RNAKINET_MODEL_DIR'


def checkpoint_path(model_name=None, model_path=None):
    """The checkpoint file of a packaged model (by name) or a custom one
    (by path). A packaged model's checkpoint missing from the package is
    taken from model_dir(), downloaded there on first use."""
    if not model_name:
        return model_path
    path = local_checkpoint(model_name)
    if path:
        return path
    if 'url' not in default_models[model_name]:
        # in git: a missing file is an incomplete install
        return os.path.join(PACKAGE_DIR, default_models[model_name]['path'])
    return download_checkpoint(model_name)


def model_dir():
    """Directory of downloaded checkpoints: $RNAKINET_MODEL_DIR, or
    rnakinet/ in the user's cache directory ($XDG_CACHE_HOME, default
    ~/.cache)."""
    if os.environ.get(MODEL_DIR_VARIABLE):
        return os.environ[MODEL_DIR_VARIABLE]
    cache = (os.environ.get('XDG_CACHE_HOME')
             or os.path.join(os.path.expanduser('~'), '.cache'))
    return os.path.join(cache, 'rnakinet')


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def local_checkpoint(model_name):
    """A packaged model's checkpoint already on disk, or None: the
    package's copy (in git, or included in the wheel), else the one in
    model_dir() if its checksum is the registered one."""
    info = default_models[model_name]
    path = os.path.join(PACKAGE_DIR, info['path'])
    if os.path.isfile(path):
        return path
    if 'url' not in info:
        return None
    path = os.path.join(model_dir(), os.path.basename(info['path']))
    if os.path.isfile(path) and file_sha256(path) == info['sha256']:
        return path
    return None


def download_checkpoint(model_name):
    """Downloads a packaged model's checkpoint from its release into
    model_dir() and returns its path. The file is written under a
    temporary name and renamed once its checksum is checked, so parallel
    downloads of one model are safe."""
    import urllib.request

    info = default_models[model_name]
    directory = model_dir()
    path = os.path.join(directory, os.path.basename(info['path']))
    partial = os.path.join(
        directory, f'.{os.path.basename(path)}.{os.getpid()}.part')
    print(f'Downloading model {model_name} from {info["url"]} to {path}',
          file=sys.stderr, flush=True)
    try:
        os.makedirs(directory, exist_ok=True)
        digest = hashlib.sha256()
        with urllib.request.urlopen(info['url'], timeout=60) as response, \
                open(partial, 'wb') as out:
            for chunk in iter(lambda: response.read(1 << 20), b''):
                digest.update(chunk)
                out.write(chunk)
    except OSError as error:
        if os.path.exists(partial):
            os.remove(partial)
        raise RuntimeError(
            f'model {model_name}: download from {info["url"]} failed '
            f'({error}). Without internet access, download the file '
            f'elsewhere and put it in {directory} (or set '
            f'{MODEL_DIR_VARIABLE} to its directory).') from error
    if digest.hexdigest() != info['sha256']:
        os.remove(partial)
        raise RuntimeError(
            f'model {model_name}: the file at {info["url"]} has sha256 '
            f'{digest.hexdigest()}, not the registered {info["sha256"]}')
    os.replace(partial, path)
    return path


def load_checkpoint(path):
    import torch

    return torch.load(path, map_location='cpu')


def checkpoint_reference(checkpoint):
    """The score reference stored in a loaded checkpoint, or None."""
    from rnakinet.calibration import Reference

    data = checkpoint.get(REFERENCE_KEY)
    if data is None:
        return None
    return Reference.from_arrays({k: (v.numpy() if hasattr(v, 'numpy')
                                      else v) for k, v in data.items()})


def save_with_reference(checkpoint, reference, path):
    """Writes a copy of a loaded checkpoint with the score reference
    added (as tensors); the weights are unchanged."""
    import torch

    out = dict(checkpoint)
    out[REFERENCE_KEY] = {
        k: (int(v) if k == 'version' else torch.as_tensor(v))
        for k, v in reference.to_arrays().items()}
    torch.save(out, path)

"""Full B reproduction settings, run isolation, and checkpoint metadata."""

import hashlib
import os
import random
import re
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

B_COMPONENTS = ('lovasz', 'multiscale', 'spatial_bahg', 'image_adapter', 'projection')
# Keep the successful run's configuration keys for checkpoint compatibility.
B_FULL_RS_DEFAULTS = {
    'model': 'mvctnet_part_seg',
    'experiment': 'b',
    'b_components': B_COMPONENTS,
    'aligned_gucl': True,
    'explicit_experiment': True,
    'enable_gucl': False,
    'enable_multimodal': True,
    'enable_BAHG': True,
    'enable_ALFE': True,
    'cache_image_features': True,
    'train_resample': True,
    'npoint': 2048,
    'normal': True,
    'image_feature_dim': 256,
    'boundary_threshold': 0.3,
    'ALFE_competition_strength': 0.3,
    'optimizer': 'Adam',
    'learning_rate': 0.001,
    'decay_rate': 1e-4,
    'step_size': 20,
    'lr_decay': 0.5,
    'gucl_geometric_weight': 0.55,
    'gucl_uncertainty_weight': 0.45,
    'gucl_adaptive_factor': 0.3,
    'gucl_neighbors': 16,
    'gucl_mc_samples': 4,
    'gucl_geometry_scale': 0.5,
    'gucl_beta_epi': 0.35,
    'gucl_beta_alea': 0.1,
    'gucl_stage_midpoint': 100,
    'gucl_stage_slope': 0.05,
    'gucl_ema': 0.9,
    'gucl_warmup': 10,
    'lovasz_weight': 0.15,
    'trunk_ce_weight': 1.,
    'image_encoder_checkpoint': None,
    'test_2d_only': False,
}


def validate_options(parser, args):
    if not 0 <= args.seed < 2 ** 32:
        parser.error('--seed must be in [0, 2**32)')
    if args.batch_size < 1 or args.epoch < 1 or args.num_workers < 0 or args.smoke_batches < 0:
        parser.error('require positive batch_size and epoch, and nonnegative worker/smoke counts')
    for name in ('log_dir', 'run_name'):
        value = getattr(args, name)
        if value and (value in ('.', '..') or not re.fullmatch(r'[\w.-]+', value)):
            parser.error(f'--{name} must be a short name without path separators')
    if args.resume and (not args.log_dir or args.eval_checkpoint):
        parser.error('--resume requires --log_dir and cannot be used with --eval_checkpoint')
    return args


def seed_experiment(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_configuration(args):
    runtime = {'gpu', 'log_dir', 'run_name', 'resume', 'eval_checkpoint', 'verbose_level', 'epoch', 'num_workers'}
    config = {key: value for key, value in vars(args).items() if key not in runtime}
    split_dir = Path(args.pointcloud_root) / 'train_test_split'
    config['split_sha256'] = {
        split: hashlib.sha256((split_dir / f'shuffled_{split}_file_list.json').read_bytes()).hexdigest()
        for split in ('train', 'val', 'test')
    }
    return config


def saved_configuration(checkpoint):
    config = checkpoint.get('configuration')
    if config is None:
        raise ValueError('Expected a checkpoint with a saved full B + epoch resampling configuration')
    mismatches = [key for key, value in B_FULL_RS_DEFAULTS.items() if key not in config or config[key] != value]
    if mismatches:
        raise ValueError(f'Checkpoint does not match full B + epoch resampling: {", ".join(mismatches)}')
    return config


class EpochRandomSampler(torch.utils.data.RandomSampler):
    """Send the epoch with each index so persistent workers use the correct seed."""

    epoch = 0

    def __iter__(self):
        epoch = self.epoch
        return ((index, epoch) for index in super().__iter__())


@contextmanager
def lock_run(directory, resume):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.run.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            if lock.tell() == 0:
                lock.write(b'\0')
                lock.flush()
            lock.seek(0)
            acquire = lambda: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            acquire = lambda: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            acquire()
        except OSError as exc:
            raise RuntimeError(f'Experiment directory is already in use: {directory}') from exc
        if resume and not (directory / 'checkpoints' / 'last_model.pth').is_file():
            raise FileNotFoundError(f'No last_model.pth to resume in {directory}')
        if not resume and any(path.name != '.run.lock' for path in directory.iterdir()):
            raise FileExistsError(f'Experiment directory already has output: {directory}; choose a new --log_dir')
        yield


def rng_state(loader_generator):
    numpy_state = list(np.random.get_state())
    numpy_state[1] = numpy_state[1].tolist()
    return {'python': random.getstate(), 'numpy': numpy_state, 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all(), 'loader': loader_generator.get_state()}


def restore_rng(state, loader_generator):
    random.setstate(state['python'])
    numpy_state = list(state['numpy'])
    numpy_state[1] = np.asarray(numpy_state[1], dtype=np.uint32)
    np.random.set_state(tuple(numpy_state))
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])
    loader_generator.set_state(state['loader'])


def save_checkpoint(state, path):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)

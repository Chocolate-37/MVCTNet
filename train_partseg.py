"""MVCTNet training script"""
import time
import argparse
import os
import torch
import datetime
import logging
import sys
import shutil
import json
from itertools import islice
import provider
import numpy as np
from pathlib import Path
from tqdm import tqdm
from utils.path_config import get_data_paths
from utils.experiment import (
    B_FULL_RS_DEFAULTS, EpochRandomSampler, lock_run, restore_rng, rng_state,
    run_configuration, save_checkpoint, saved_configuration, seed_experiment, validate_options,
)
from utils.segmentation_metrics import PART_NAMES, segmentation_metrics

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, 'models'))

#  rubber tree segmentation class definitions
seg_classes = {'complex_tree': [0, 1, 2]}
def inplace_relu(m):
    """set ReLU to inplace mode to save memory"""
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace = True

def to_categorical(y, num_classes):
    """convert integer class label to one-hot encoding
    Args: y: [B] class label integer, num_classes: number of classes
    Returns: [B, num_classes] one-hot tensor
    """
    new_y = torch.eye(num_classes)[y.cpu().data.numpy(), ]
    if y.is_cuda:
        return new_y.cuda()
    return new_y

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='MVCTNet')
    parser.add_argument('--batch_size', type=int, default=10, help='training or evaluation batch size')
    parser.add_argument('--epoch', type=int, default=200, help='total number of training epochs')
    parser.add_argument('--gpu', default='0', help='GPU device index')
    parser.add_argument('--log_dir', help='experiment directory name for a resumed run')
    parser.add_argument('--run_name', help='label in timestamped logs (default: B_full_rs)')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--resume', action='store_true', help='resume last_model.pth in --log_dir')
    parser.add_argument('--eval_checkpoint', help='evaluate a full B + resampling checkpoint')
    parser.add_argument('--pointcloud_root', help='override the point cloud directory')
    parser.add_argument('--image_root', help='override the four-view image directory')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--smoke_batches', type=int, default=0, help='limit train and test batches per epoch')
    parser.add_argument('--verbose_level', type=int, default=0, choices=(0, 1, 2, 3))

    # Accept the previously documented full B command without offering alternate modes.
    parser.add_argument('--experiment', choices=('b',), help=argparse.SUPPRESS)
    for flag in ('enable_multimodal', 'enable_BAHG', 'enable_ALFE', 'cache_image_features', 'train_resample'):
        parser.add_argument(f'--{flag}', action='store_true', help=argparse.SUPPRESS)
    parser.set_defaults(**B_FULL_RS_DEFAULTS)
    return validate_options(parser, parser.parse_args(argv))


def resolve_data_paths(args):
    pointcloud_root, image_root = get_data_paths()
    args.pointcloud_root = str(Path(args.pointcloud_root or pointcloud_root).resolve())
    args.image_root = str(Path(args.image_root or image_root).resolve())
    if not Path(args.pointcloud_root).is_dir():
        raise FileNotFoundError(f'Point cloud directory does not exist: {args.pointcloud_root}')
    if not Path(args.image_root).is_dir():
        raise FileNotFoundError(f'Image directory does not exist: {args.image_root}')


def shared_image_encoder(args):
    from models.color_segmentation_parser import HybridMultiViewFeatureExtractor

    # Keep the image encoder initialization independent of the classifier RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed)
        encoder = HybridMultiViewFeatureExtractor(feature_dim=args.image_feature_dim, use_transformer=True)
    return encoder.requires_grad_(False).eval()


def dataset_for_split(args, split, encoder):
    from data_utils.MultiModalDataLoader import MultiModalPartNormalDataset

    return MultiModalPartNormalDataset(
        root=args.pointcloud_root, npoints=args.npoint, normal_channel=True,
        split=split, enable_multimodal=True, image_root=args.image_root,
        image_feature_dim=args.image_feature_dim, cache_image_features=True,
        feature_extractor=encoder, use_projection=True, strict_images=True,
        resample_seed=args.seed if split == 'trainval' else None,
    )


def test_2d_features(args, encoder):
    """Validate the image features on the first three test samples."""
    try:
        test_dataset = dataset_for_split(args, 'test', encoder)

        print(f"Test dataset: {len(test_dataset)} samples")

        #  test first 3 samples
        success_count = 0
        for i in range(min(3, len(test_dataset))):
            try:
                point_set, cls, seg, image_features = test_dataset[i]

                # validate feature shapes and values
                local_feat = image_features['local']
                global_feat = image_features['global']

                assert local_feat.shape == (args.image_feature_dim, 16, 16), f"unexpected local feature shape: {local_feat.shape}"
                assert global_feat.shape == (args.image_feature_dim,), f"unexpected global feature shape: {global_feat.shape}"
                assert not torch.isnan(local_feat).any(), "local features contain NaN"
                assert not torch.isnan(global_feat).any(), "global features contain NaN"
                assert local_feat.abs().sum() > 0, "local features are all zeros"
                assert global_feat.abs().sum() > 0, "global features are all zeros"

                success_count += 1

            except Exception as e:
                print(f"Sample {i} test failed: {e}")

        tested = min(3, len(test_dataset))
        if tested and success_count == tested:
            print(f"Test pass rate: {success_count}/{tested}")
            return True
        else:
            print(f"Too many test failures: {success_count}/3")
            return False

    except Exception as e:
        print(f"2D feature test failed: {e}")
        return False


def gradient_norm(parameters, tensor):
    norms = [p.grad.detach().norm() for p in parameters if p.grad is not None]
    return torch.stack(norms).norm() if norms else tensor.new_zeros(())


def build_classifier(args):
    from models.mvctnet_part_seg import get_model

    return get_model(
        len(PART_NAMES), normal_channel=True, enable_multimodal=True,
        image_feature_dim=args.image_feature_dim, enable_BAHG=True,
        boundary_threshold=args.boundary_threshold, enable_ALFE=True,
        ALFE_competition_strength=args.ALFE_competition_strength,
        debug_mode=(args.verbose_level > 0), verbose_level=args.verbose_level,
        b_components=args.b_components, gucl_neighbors=args.gucl_neighbors,
    ).cuda()


@torch.no_grad()
def evaluate_model(classifier, loader, args):
    classifier.eval()
    predictions, labels = [], []
    boundary_correct = boundary_total = 0
    started = time.time()
    limit = min(args.smoke_batches or len(loader), len(loader))
    from models.aligned_gucl import gather_points, point_neighbors

    for points, category, target, image_features in tqdm(islice(loader, limit), total=limit, smoothing=0.9):
        points, category, target = points.float().cuda(), category.long().cuda(), target.long().cuda()
        logits, _ = classifier(points, to_categorical(category, len(seg_classes)), image_features)
        predicted = logits.argmax(dim=-1)
        neighbors, _, valid = point_neighbors(points[..., :3], 8)
        surrounding = gather_points(target, neighbors)
        boundary = ((target == 0) & ((surrounding == 2) & valid).any(-1)) | (
            (target == 2) & ((surrounding == 0) & valid).any(-1)
        )
        boundary_total += boundary.sum().item()
        boundary_correct += ((predicted == target) & boundary).sum().item()
        predictions.append(predicted.cpu().numpy())
        labels.append(target.cpu().numpy())
    if not labels:
        raise ValueError('The test set must contain at least one tree')
    truth = np.concatenate(labels)
    sample_ids = [Path(path).stem for _, path in loader.dataset.datapath[:len(truth)]]
    metrics = segmentation_metrics(np.concatenate(predictions), truth, sample_ids)
    metrics['boundary_points'] = boundary_total
    metrics['boundary_accuracy'] = boundary_correct / boundary_total if boundary_total else None
    metrics['inference_seconds'] = time.time() - started
    return metrics


def log_evaluation(metrics, epoch, log_string):
    log_string(f"Epoch {epoch} test Accuracy: {metrics['accuracy']:.6f}  "
               f"Class avg mIOU: {metrics['class_avg_iou']:.6f}   Instance avg IOU: {metrics['instance_avg_iou']:.6f}   "
               f"Precision: {metrics['precision']:.6f}   Recall: {metrics['recall']:.6f}   F1: {metrics['f1']:.6f}")
    parts = ' '.join(f'{name}={value:.5f}' for name, value in zip(PART_NAMES, metrics['part_iou']))
    log_string(f'Part IoU ({metrics["trees"]} trees): {parts}')
    if metrics['trunk_present_iou'] is not None:
        log_string(f"Trunk IoU (label present, {metrics['trunk_present_trees']} trees): {metrics['trunk_present_iou']:.5f} "
                   f"| precision={metrics['part_precision'][1]:.5f} recall={metrics['part_recall'][1]:.5f}")
    if metrics['boundary_points']:
        log_string(f"Crown/interference boundary accuracy ({metrics['boundary_points']} points): "
                   f"{metrics['boundary_accuracy']:.5f}")
    prefixes = ' '.join(f'{prefix}={values["miou"]:.5f} ({values["trees"]})'
                        for prefix, values in metrics['by_prefix'].items())
    log_string(f'mIoU by filename prefix: {prefixes}')


def evaluate_checkpoint(args, config, checkpoint, directory, log_string):
    encoder = shared_image_encoder(args)
    dataset = dataset_for_split(args, 'test', encoder)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)
    classifier = build_classifier(args)
    classifier.load_state_dict(checkpoint['model_state_dict'])
    epoch = checkpoint['epoch'] + 1
    log_string(f'Evaluating {args.eval_checkpoint} from epoch {epoch}. Group={args.experiment}, components={args.b_components}')
    metrics = evaluate_model(classifier, loader, args)
    log_evaluation(metrics, epoch, log_string)
    report = {
        'checkpoint': str(Path(args.eval_checkpoint).resolve()), 'epoch': epoch,
        'configuration': config, 'metrics': metrics, 'smoke_batches': args.smoke_batches,
    }
    output = directory / 'metrics.json'
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    log_string(f'Evaluation saved to {output}')


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    evaluation = None
    if args.eval_checkpoint:
        evaluation = torch.load(args.eval_checkpoint, map_location='cpu')
        saved = saved_configuration(evaluation)
        args.seed = saved['seed']
    resolve_data_paths(args)
    config = run_configuration(args)
    if evaluation is not None and config['split_sha256'] != saved['split_sha256']:
        raise ValueError('The dataset split differs from the checkpoint configuration')
    seed_experiment(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError('MVCTNet training requires a CUDA GPU and pointops_cuda')
    beijing = datetime.timezone(datetime.timedelta(hours=8))
    time_id = datetime.datetime.now(beijing).strftime('%Y%m%d-%H%M%S')
    tag = args.run_name or 'B_full_rs'
    if evaluation is not None:
        tag = f'{tag}_eval'
    log_name = f'{time_id}_{tag}_s{args.seed}'
    run_name = args.log_dir or log_name
    exp_dir = Path('./log') / 'Experiment Name' / run_name
    with lock_run(exp_dir, args.resume):
        checkpoint = None
        if args.resume:
            checkpoint = torch.load(exp_dir / 'checkpoints' / 'last_model.pth', map_location='cpu')
            saved = saved_configuration(checkpoint)
            if saved != config:
                mismatch = sorted(key for key in saved.keys() | config.keys() if saved.get(key) != config.get(key))
                raise ValueError(f'Checkpoint configuration is incompatible: {mismatch}')
            completed = checkpoint['epoch'] + 1
            if completed >= args.epoch:
                raise ValueError(f'Run already completed {completed} epochs; increase --epoch to continue')
        logger = logging.getLogger(f"MVCTNet.{exp_dir.resolve()}")
        logs = exp_dir / 'logs'
        logs.mkdir(exist_ok=True)
        handler = logging.FileHandler(logs / f'{log_name}.txt', encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

        def log_string(message):
            logger.info(message)
            print(message)

        try:
            if evaluation is not None:
                evaluate_checkpoint(args, saved, evaluation, exp_dir, log_string)
            else:
                train(args, exp_dir, config, checkpoint, log_string)
        finally:
            logger.removeHandler(handler)
            handler.close()


def train(args, exp_dir, effective_config, checkpoint, log_string):
    encoder = shared_image_encoder(args)
    print("Running 2D feature extraction test...")
    if not test_2d_features(args, encoder):
        raise RuntimeError("2D feature test failed. Check image data and feature extractor.")
    print("2D feature test passed")

    checkpoints_dir = exp_dir.joinpath('checkpoints/')  # checkpoint directory
    checkpoints_dir.mkdir(exist_ok=True)
    log_string('Starting MVCTNet training...')
    log_string(f'Run settings: {args}')
    log_string(f'Effective experiment: {json.dumps(effective_config, sort_keys=True)}')

    log_string(f"Data paths: pointcloud={args.pointcloud_root}, images={args.image_root}")
    TRAIN_DATASET = dataset_for_split(args, 'trainval', encoder)
    TEST_DATASET = dataset_for_split(args, 'test', encoder)

    if len(TRAIN_DATASET) < args.batch_size or not len(TEST_DATASET):
        raise ValueError('The current split must contain a complete training batch and a nonempty test set')
    loader_generator = torch.Generator().manual_seed(args.seed)
    loader_options = dict(batch_size=args.batch_size, num_workers=args.num_workers)
    if args.num_workers:
        loader_options['persistent_workers'] = True
    sampler = EpochRandomSampler(TRAIN_DATASET, generator=loader_generator)
    trainDataLoader = torch.utils.data.DataLoader(
        TRAIN_DATASET, sampler=sampler, drop_last=True,
        generator=torch.Generator().manual_seed(args.seed), **loader_options
    )
    testDataLoader = torch.utils.data.DataLoader(
        TEST_DATASET, generator=torch.Generator().manual_seed(args.seed), **loader_options
    )

    log_string("Number of training samples: %d" % len(TRAIN_DATASET))
    log_string("Number of test samples: %d" % len(TEST_DATASET))
    log_string("Training sampling: resample each epoch. Test sampling: fixed point indices.")
    log_string(f"Multimodal config: feature_dim={args.image_feature_dim}, cache=on")

    #  category configuration
    num_classes = 1    # number of tree species (complex tree = 1)
    num_part = len(PART_NAMES)

    # copy key source files to experiment directory
    files_to_copy = [
        ('models/%s.py' % args.model, 'model file'),
        ('models/%s_utils.py' % args.model.split('_')[0], 'model utilities'),
        ('models/aligned_gucl.py', 'aligned GUCL loss'),
        ('utils/experiment.py', 'experiment configuration'),
        ('utils/segmentation_metrics.py', 'evaluation metrics'),
        ('data_utils/ShapeNetDataLoader.py', 'base data loader'),
        ('./train_partseg.py', 'training script')
    ]

    files_to_copy.extend([
        ('models/color_segmentation_parser.py', 'colour segmentation parser'),
        ('data_utils/MultiModalDataLoader.py', 'multimodal data loader'),
        ('data_utils/view_projection.py', 'four-view projection'),
        ('utils/path_config.py', 'path configuration'),
    ])

    copied_count = 0
    for file_path, file_desc in files_to_copy:
        try:
            shutil.copy(Path(BASE_DIR) / file_path, str(exp_dir))
            copied_count += 1
        except Exception:
            pass

    log_string(f"Copied {copied_count}/{len(files_to_copy)} files to experiment directory")

    classifier = build_classifier(args)
    log_string(f"Experiment: {args.experiment}, components: {', '.join(args.b_components) or 'none'}")

    #  count network parameters
    def count_parameters(model):
        """model arguments"""
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return total_params, trainable_params

    total_params, trainable_params = count_parameters(classifier)
    total_params_m = total_params / 1e6  # in millions (M)
    trainable_params_m = trainable_params / 1e6  # in millions (M)

    #  count 2D extractor parameters (when multimodal enabled)
    params_2d = sum(p.numel() for p in TRAIN_DATASET.image_extractor.parameters())
    params_2d_m = params_2d / 1e6
    total_all = total_params + params_2d
    total_all_m = total_all / 1e6

    log_string("Network parameter statistics:")
    log_string(f"   3D branch (MVCTNet) : {total_params:,} ({total_params_m:.2f}M)")
    log_string(f"   2D branch           : {params_2d:,} ({params_2d_m:.2f}M)")
    log_string(f"   ----------------------------------------")
    log_string(f"   Total parameters    : {total_all:,} ({total_all_m:.2f}M)")
    log_string(f"   Trainable parameters: {trainable_params:,} ({trainable_params_m:.2f}M)")
    log_string(f"   Trainable ratio     : {trainable_params/total_params*100:.2f}%")

    from models.aligned_gucl import AlignedGUCLLoss

    criterion = AlignedGUCLLoss(args).cuda()
    log_string(f"Loss: {type(criterion).__name__} ({args.experiment})")
    classifier.apply(inplace_relu)  # optimise memory (inplace ReLU)

    # log network architecture summary
    arch_info = [
        f"Input [B, {args.npoint}, 6]",
        f"2D features [B, {args.image_feature_dim}, 16x16] + [B, {args.image_feature_dim}]",
        "ALFE (4 SA stages)",
        "BAHG fusion",
        f"Output [B, {args.npoint}, {num_part}]",
    ]
    log_string("Architecture: " + " -> ".join(arch_info))

    optimizer_groups = [
        {'params': classifier.parameters(), 'name': 'classifier'},
        {'params': criterion.parameters(), 'name': 'aligned_gucl'},
    ]
    optimizer = torch.optim.Adam(
        optimizer_groups, lr=args.learning_rate, betas=(0.9, 0.999), eps=1.e-8,
        weight_decay=args.decay_rate,
    )
    log_string("Optimizer: Adam, groups: " + ", ".join(
        f"{group['name']} ({sum(p.numel() for p in group['params']):,})"
        for group in optimizer.param_groups
    ))

    start_epoch = 0
    if checkpoint is not None:
        classifier.load_state_dict(checkpoint['model_state_dict'])
        criterion.load_state_dict(checkpoint['criterion_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        restore_rng(checkpoint['rng_state'], loader_generator)
        start_epoch = checkpoint['epoch'] + 1
        log_string(f"Resuming at epoch {start_epoch + 1}")
    else:
        log_string('Starting from the configured seed')

    def bn_momentum_adjust(m, momentum):
        """dynamically adjust BatchNorm momentum"""
        if isinstance(m, torch.nn.BatchNorm2d) or isinstance(m, torch.nn.BatchNorm1d):
            m.momentum = momentum

    #  training arguments
    LEARNING_RATE_CLIP = 1e-5      # minimum learning rate clip
    MOMENTUM_ORIGINAL = 0.1        # initial BatchNorm momentum
    MOMENTUM_DECCAY = 0.5          # BN momentum decay rate
    MOMENTUM_DECCAY_STEP = args.step_size

    # best-metric records
    best_acc = 0
    best_class_avg_iou = 0
    best_inctance_avg_iou = 0
    best_precision = 0
    best_recall = 0
    best_f1 = 0
    prev_epoch_miou = 0.
    if checkpoint:
        best_acc, best_class_avg_iou, best_inctance_avg_iou, best_precision, best_recall, best_f1 = checkpoint['best_metrics']
        prev_epoch_miou = checkpoint['instance_avg_iou']

    train_batches = min(args.smoke_batches or len(trainDataLoader), len(trainDataLoader))
    test_batches = min(args.smoke_batches or len(testDataLoader), len(testDataLoader))
    if args.smoke_batches:
        log_string(f"Smoke run: {train_batches} train and {test_batches} test batches per epoch")
    fusion = ('multimodal_fusion.', 'image_adapter.', 'global_image_adapter.', 'projected_features.')
    geometric_parameters = [p for name, p in classifier.named_parameters() if not name.startswith(fusion)]
    fusion_parameters = [p for name, p in classifier.named_parameters() if name.startswith(fusion)]

    #  main training loop
    for epoch in range(start_epoch, args.epoch):
        sampler.epoch = epoch
        mean_correct = []
        log_string(f'Epoch {epoch + 1}/{args.epoch}')
        gucl_totals = {}
        torch.cuda.reset_peak_memory_stats()

        #  update learning rate and BN momentum
        lr = max(args.learning_rate * (args.lr_decay ** (epoch // args.step_size)), LEARNING_RATE_CLIP)
        log_string('Current learning rate: %f' % lr)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        momentum = MOMENTUM_ORIGINAL * (MOMENTUM_DECCAY ** (epoch // MOMENTUM_DECCAY_STEP))
        if momentum < 0.01:
            momentum = 0.01
        log_string('BN momentum: %f' % momentum)
        classifier = classifier.apply(lambda x: bn_momentum_adjust(x, momentum))
        classifier = classifier.train()

        #  per-epoch statistics ()

        #  per-epoch training loop
        for i, batch_data in enumerate(tqdm(islice(trainDataLoader, train_batches), total=train_batches, smoothing=0.9)):

            points, label, target, image_features = batch_data
            optimizer.zero_grad()

            #  data preparation and augmentation
            points = points.data.numpy()
            #  augmentation: random scale + shift on xyz coordinates
            points[:, :, 0:3] = provider.random_scale_point_cloud(points[:, :, 0:3])
            points[:, :, 0:3] = provider.shift_point_cloud(points[:, :, 0:3])
            points = torch.Tensor(points)
            points, label, target = points.float().cuda(), label.long().cuda(), target.long().cuda()

            #  data shape notes:
            # points: [B, N, 6] = [batch_size, 2048, xyz+]
            # label:  [B, 1] = [batch_size, ]
            # target: [B, N] = [batch_size, 2048] 

            categories = to_categorical(label, num_classes)
            seg_pred, trans_feat, details = classifier(points, categories, image_features, return_gucl=True)
            loss, statistics = criterion(
                seg_pred, target, trans_feat, details, points, classifier.conv2, classifier.drop1.p, epoch
            )
            mean_correct.append((seg_pred.detach().argmax(dim=-1) == target).float().mean().item())

            loss_value = loss.item()
            if not np.isfinite(loss_value):
                raise FloatingPointError(f'Nonfinite full B loss at epoch {epoch + 1}, batch {i + 1}')
            if i % 100 == 0 and args.verbose_level >= 2:
                log_string(f"Epoch {epoch} Batch {i}: {args.experiment} loss = {loss_value:.6f}")
            loss.backward()
            statistics['geometric_grad_l2'] = gradient_norm(geometric_parameters, loss)
            statistics['fusion_grad_l2'] = gradient_norm(fusion_parameters, loss)
            for name, value in statistics.items():
                gucl_totals[name] = gucl_totals.get(name, 0.) + value.detach()
            if loss_value > 100.:
                torch.nn.utils.clip_grad_norm_(
                    [p for group in optimizer.param_groups for p in group['params']], max_norm=1.
                )
            optimizer.step()

        diagnostics = ', '.join(f'{name}={float(value / train_batches):.6f}' for name, value in gucl_totals.items())
        geom_norm = float(gucl_totals['geometric_grad_l2'])
        fusion_norm = float(gucl_totals['fusion_grad_l2'])
        ratio = f'{geom_norm / fusion_norm:.4f}' if fusion_norm > 0 else 'n/a'
        log_string(f"GUCL: {diagnostics}, geometric/fusion={ratio}, "
                   f"peak CUDA allocated={torch.cuda.max_memory_allocated() / 2 ** 20:.1f} MiB")
        criterion.finish_epoch()

        #  epoch training statistics
        train_instance_acc = np.mean(mean_correct)
        log_string('Train accuracy: %.5f' % train_instance_acc)

        test_metrics = evaluate_model(classifier, testDataLoader, args)
        log_evaluation(test_metrics, epoch + 1, log_string)
        is_new_best = test_metrics['instance_avg_iou'] >= best_inctance_avg_iou

        if test_metrics['accuracy'] > best_acc:
            best_acc = test_metrics['accuracy']
        if test_metrics['class_avg_iou'] > best_class_avg_iou:
            best_class_avg_iou = test_metrics['class_avg_iou']
        if test_metrics['instance_avg_iou'] > best_inctance_avg_iou:
            best_inctance_avg_iou = test_metrics['instance_avg_iou']
        if test_metrics['precision'] > best_precision:
            best_precision = test_metrics['precision']
        if test_metrics['recall'] > best_recall:
            best_recall = test_metrics['recall']
        if test_metrics['f1'] > best_f1:
            best_f1 = test_metrics['f1']

        # ── mIoU delta vs previous epoch ─────────────────────────────────
        miou_delta = test_metrics['instance_avg_iou'] - prev_epoch_miou
        delta_str = f"{miou_delta:+.5f}"
        prev_epoch_miou = test_metrics['instance_avg_iou']

        # ── All-time best metrics ─────────────────────────────────────────
        log_string('Best accuracy is:        %.5f' % best_acc)
        log_string('Best class avg mIOU is:  %.5f' % best_class_avg_iou)
        log_string('Best instance avg IOU is:%.5f' % best_inctance_avg_iou)
        log_string('Best precision is:       %.5f' % best_precision)
        log_string('Best recall is:          %.5f' % best_recall)
        log_string('Best F1 is:              %.5f' % best_f1)

        # ── Inference time (with sample count) ───────────────────────────
        n_test_samples = test_metrics['trees']
        test_inference_time = test_metrics['inference_seconds']
        ms_per_sample = test_inference_time / n_test_samples * 1000
        log_string('Test inference time: %.3f s | %d samples | %.2f ms/sample' % (
            test_inference_time, n_test_samples, ms_per_sample))

        # ── One-line epoch summary ────────────────────────────────────────
        best_tag = '  ** NEW BEST **' if is_new_best else ''
        log_string(
            '[Epoch %3d/%d] Train=%.5f | mIoU=%.5f (%s) | F1=%.5f | LR=%.6f%s' % (
                epoch + 1, args.epoch,
                train_instance_acc,
                test_metrics['instance_avg_iou'], delta_str,
                test_metrics['f1'],
                lr,
                best_tag
            )
        )
        log_string('-' * 70)
        state = {
            'epoch': epoch,
            'configuration': effective_config,
            'train_acc': float(train_instance_acc),
            'test_acc': float(test_metrics['accuracy']),
            'class_avg_iou': float(test_metrics['class_avg_iou']),
            'instance_avg_iou': float(test_metrics['instance_avg_iou']),
            'precision': float(test_metrics['precision']),
            'recall': float(test_metrics['recall']),
            'f1': float(test_metrics['f1']),
            'part_iou': test_metrics['part_iou'],
            'trunk_present_iou': test_metrics['trunk_present_iou'],
            'test_metrics': test_metrics,
            'best_metrics': [float(value) for value in
                             (best_acc, best_class_avg_iou, best_inctance_avg_iou, best_precision, best_recall, best_f1)],
            'model_state_dict': classifier.state_dict(),
            'criterion_state_dict': criterion.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'rng_state': rng_state(loader_generator),
        }
        save_checkpoint(state, checkpoints_dir / 'last_model.pth')


if __name__ == '__main__':
    main(parse_args())

"""Metrics for the three rubber-tree parts."""

import numpy as np

PART_NAMES = ('crown', 'trunk', 'interference')


def segmentation_metrics(predictions, labels, sample_ids):
    """Average the three part IoUs for each tree, then average across trees."""
    if predictions.shape != labels.shape or len(sample_ids) != len(labels) or labels.size == 0:
        raise ValueError('Evaluation requires one nonempty prediction and sample ID per tree')
    parts = np.arange(len(PART_NAMES))
    predicted = predictions[..., None] == parts
    annotated = labels[..., None] == parts
    intersections = (predicted & annotated).sum(axis=1)
    union = (predicted | annotated).sum(axis=1)
    tree_part_iou = np.divide(intersections, union, out=np.ones(union.shape), where=union > 0)
    true_counts = annotated.sum(axis=1)
    predicted_totals = predicted.sum(axis=(0, 1))
    true_totals = true_counts.sum(axis=0)
    true_positive = intersections.sum(axis=0)
    precision = np.divide(true_positive, predicted_totals, out=np.zeros(len(parts)), where=predicted_totals > 0)
    recall = np.divide(true_positive, true_totals, out=np.zeros(len(parts)), where=true_totals > 0)
    macro_precision, macro_recall = float(precision.mean()), float(recall.mean())
    pr_sum = macro_precision + macro_recall
    visible_trunks = true_counts[:, 1] > 0
    miou = float(tree_part_iou.mean())

    prefixes = np.array([name.split('_', 1)[0] for name in sample_ids])
    by_prefix = {}
    for prefix in sorted(set(prefixes)):
        mask = prefixes == prefix
        by_prefix[prefix] = {
            'trees': int(mask.sum()), 'miou': float(tree_part_iou[mask].mean()),
            'part_iou': tree_part_iou[mask].mean(axis=0).tolist(),
        }
    confusion = np.bincount(
        (len(parts) * labels + predictions).ravel(), minlength=len(parts) ** 2,
    ).reshape(len(parts), len(parts))
    return {
        'accuracy': float(true_positive.sum() / labels.size),
        'class_avg_iou': miou,  # The dataset has one shape category.
        'instance_avg_iou': miou,
        'part_iou': tree_part_iou.mean(axis=0).tolist(),
        'precision': macro_precision,
        'recall': macro_recall,
        'f1': 2 * macro_precision * macro_recall / pr_sum if pr_sum else 0.,
        'part_precision': precision.tolist(),
        'part_recall': recall.tolist(),
        'trunk_present_trees': int(visible_trunks.sum()),
        'trunk_present_iou': float(tree_part_iou[visible_trunks, 1].mean()) if visible_trunks.any() else None,
        'by_prefix': by_prefix,
        'confusion': confusion.tolist(),
        'trees': len(labels),
    }

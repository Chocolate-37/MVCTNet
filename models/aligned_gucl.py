"""Point-aligned geometry and predictive uncertainty for MVCTNet."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def gather_points(values, indices):
    batch = torch.arange(values.size(0), device=values.device)
    return values[batch.view(-1, *([1] * (indices.ndim - 1))), indices]


@torch.no_grad()
def point_neighbors(xyz, k):
    """Sorted neighbors in coordinate space, with coincident points masked."""
    indices, distances = [], []
    xyz = xyz.float()
    for query in xyz.split(256, dim=1):
        distance = torch.cdist(query, xyz, compute_mode='donot_use_mm_for_euclid_dist')
        distance.masked_fill_(distance <= 1.e-7, float('inf'))
        nearest = distance.topk(min(k, xyz.size(1)), dim=-1, largest=False)
        distances.append(nearest.values)
        indices.append(nearest.indices)
    distance = torch.cat(distances, dim=1)
    return torch.cat(indices, dim=1), distance, torch.isfinite(distance)


@torch.no_grad()
def geometry_targets(xyz, normals, neighbors):
    indices, distance, valid = neighbors
    count = valid.sum(dim=-1)
    denominator = count.clamp_min(1).unsqueeze(-1)
    offset = (gather_points(xyz, indices) - xyz.unsqueeze(2)) * valid.unsqueeze(-1)
    center = offset.sum(dim=2) / denominator
    centered = (offset - center.unsqueeze(2)) * valid.unsqueeze(-1)
    covariance = centered.transpose(-1, -2) @ centered / denominator.unsqueeze(-1)
    eigenvalues = torch.linalg.eigvalsh(covariance.float()).clamp_min(0)
    spread = eigenvalues.sum(dim=-1)
    curvature = eigenvalues[..., 0] / spread.clamp_min(1.e-12)

    radius = distance.masked_fill(~valid, 0).amax(dim=-1)
    local_radius = gather_points(radius, indices)
    valid_density = valid & (local_radius > 0)
    local_radius = local_radius.masked_fill(~valid_density, float('inf')).sort(dim=-1).values
    midpoint = ((valid_density.sum(dim=-1, keepdim=True) - 1).clamp_min(0) // 2)
    median = local_radius.gather(-1, midpoint).squeeze(-1)
    median = torch.where(torch.isfinite(median), median, radius)
    density = (radius.clamp_min(1.e-7).log() - median.clamp_min(1.e-7).log()).abs()

    normal_valid = normals.norm(dim=-1) > 1.e-6
    unit = F.normalize(normals, dim=-1)
    valid_normal = valid & normal_valid.unsqueeze(-1) & gather_points(normal_valid, indices)
    agreement = (gather_points(unit, indices) * unit.unsqueeze(2)).sum(dim=-1).abs().clamp_max(1)
    normal_count = valid_normal.sum(dim=-1)
    disagreement = ((1 - agreement) * valid_normal).sum(dim=-1) / normal_count.clamp_min(1)

    maps = torch.stack((curvature, density, disagreement), dim=-1)
    masks = torch.stack((
        (count >= 3) & (spread > 1.e-12),
        (count >= 3) & (valid_density.sum(dim=-1) >= 3),
        normal_count >= 3,
    ), dim=-1)
    scores = torch.zeros_like(maps)
    quantiles = maps.new_tensor([0.05, 0.95])
    for sample in range(xyz.size(0)):
        for channel in range(3):
            mask = masks[sample, :, channel]
            values = maps[sample, mask, channel]
            if values.numel():
                low, high = torch.quantile(values, quantiles)
                scores[sample, mask, channel] = ((values - low) / (high - low).clamp_min(1.e-6)).clamp(0, 1)
    return scores, masks, center


@torch.no_grad()
def predictive_uncertainty(features, dropout, classifier, samples):
    def entropy(probabilities):
        return -(probabilities * probabilities.clamp_min(1.e-8).log()).sum(dim=1)

    mean_probability = 0
    mean_entropy = 0
    mean_variance = 0
    for _ in range(samples):
        masked = F.dropout(features, p=dropout, training=True)
        probabilities = classifier(masked).float().softmax(dim=1)
        mean_probability = mean_probability + probabilities / samples
        mean_entropy = mean_entropy + entropy(probabilities) / samples
        mean_variance = mean_variance + (probabilities * (1 - probabilities)).sum(dim=1) / samples
    num_classes = mean_probability.size(1)
    epistemic = (entropy(mean_probability) - mean_entropy) / math.log(num_classes)
    aleatoric = mean_variance / (1 - 1 / num_classes)
    return epistemic.clamp(0, 1), aleatoric.clamp(0, 1)


def weighted_ce(ce, weights):
    return (ce * weights / weights.mean(dim=-1, keepdim=True)).mean()


def lovasz_softmax(log_probs, target):
    """Compute the Lovasz-Softmax surrogate per tree over present classes."""
    losses = []
    for probabilities, labels in zip(log_probs.exp(), target):
        classes = []
        for label in labels.unique():
            foreground = (labels == label).to(probabilities.dtype)
            errors, order = (foreground - probabilities[:, label]).abs().sort(descending=True)
            foreground = foreground[order]
            intersection = foreground.sum() - foreground.cumsum(0)
            union = foreground.sum() + (1 - foreground).cumsum(0)
            jaccard = 1 - intersection / union
            gradient = torch.cat((jaccard[:1], jaccard[1:] - jaccard[:-1]))
            classes.append(torch.dot(errors, gradient))
        losses.append(torch.stack(classes).mean())
    return torch.stack(losses).mean()


class AlignedGUCLLoss(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.geometry = nn.Sequential(nn.Linear(259, 64), nn.ReLU(), nn.Linear(64, 3), nn.Sigmoid())
        self.collaboration = nn.Sequential(nn.Linear(512, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.collaboration[-1].weight)
        nn.init.zeros_(self.collaboration[-1].bias)
        geo, unc = args.gucl_geometric_weight, args.gucl_uncertainty_weight
        self.register_buffer('uncertainty_ema', torch.tensor(unc / (geo + unc)))
        self.register_buffer('weight_sum', torch.zeros(()))
        self.register_buffer('weight_count', torch.zeros(()))
        self.register_buffer('geometry_mix', torch.tensor([0.4, 0.3, 0.3]))

    def forward(self, log_probs, labels, point_features, details, points, head, dropout, epoch):
        args = self.args
        xyz, normals = points[..., :3], points[..., 3:6]
        features = details['features'].detach().transpose(1, 2)
        neighbors = details.get('neighbors')
        if neighbors is None:
            neighbors = point_neighbors(xyz, args.gucl_neighbors)
        else:
            neighbors = tuple(value[..., :args.gucl_neighbors] for value in neighbors)
        indices, _, valid = neighbors
        proxies, available, center = geometry_targets(xyz, normals, neighbors)
        differences = []
        with torch.no_grad():
            for offset in range(0, xyz.size(1), 128):
                selection = slice(offset, offset + 128)
                mask = valid[:, selection].unsqueeze(-1)
                relative = gather_points(features, indices[:, selection]) - features[:, selection].unsqueeze(2)
                differences.append((relative * mask).sum(dim=2) / mask.sum(dim=2).clamp_min(1))
        estimates = self.geometry(torch.cat((features, torch.cat(differences, dim=1), center), dim=-1))
        geometry_fit = F.smooth_l1_loss(estimates, proxies, reduction='none')
        geometry_fit = (geometry_fit * available).sum() / available.sum().clamp_min(1)
        complexity = ((proxies + estimates.detach()) * 0.5 * available) @ self.geometry_mix
        if details.get('boundary') is not None:
            complexity = 0.8 * complexity + 0.2 * details['boundary'].detach().clamp(0, 1)

        epi, alea = predictive_uncertainty(details['features'].detach(), dropout, head, args.gucl_mc_samples)
        ce = F.nll_loss(log_probs.transpose(1, 2), labels, reduction='none')
        warmup = max(1, args.gucl_warmup)
        geometry_ramp = min(1., (epoch + 1) / warmup)
        uncertainty_ramp = min(1., max(0., (epoch + 1 - args.gucl_warmup) / warmup))
        class_weight = 1 + (args.trunk_ce_weight - 1) * labels.eq(1).to(ce.dtype)
        geom_loss = weighted_ce(ce, class_weight * (1 + (args.gucl_geometry_scale * geometry_ramp) * complexity))
        amplifications = args.gucl_beta_epi * epi + args.gucl_beta_alea * alea
        unc_loss = weighted_ce(ce, class_weight * (1 + uncertainty_ramp * amplifications))

        correction = 0.05 * self.collaboration(point_features.detach().mean(dim=-1)).tanh().squeeze(-1)
        target = 0.05 * (((epi + alea) / 2).mean(-1) - complexity.mean(-1))
        collaboration_fit = F.smooth_l1_loss(correction / 0.05, target / 0.05)
        stage = 0.5 * (1 + math.tanh(0.5 * args.gucl_stage_slope * (epoch - args.gucl_stage_midpoint)))
        geo = args.gucl_geometric_weight * (1 - args.gucl_adaptive_factor * stage)
        unc = args.gucl_uncertainty_weight * (1 + args.gucl_adaptive_factor * stage)
        with torch.no_grad():
            proposed = (unc / (geo + unc) + correction).clamp(0.05, 0.95)
            self.weight_sum.add_(proposed.sum())
            self.weight_count.add_(proposed.numel())

        alpha = self.uncertainty_ema
        loss = (1 - alpha) * geom_loss + alpha * unc_loss + 0.05 * (geometry_fit + collaboration_fit)
        stats = {
            'geo': geom_loss.detach(), 'unc': unc_loss.detach(), 'alpha_unc': alpha.detach(),
            'geometry_std': complexity.std(unbiased=False), 'epi': epi.mean(), 'alea': alea.mean(),
        }
        iou_loss = lovasz_softmax(log_probs, labels)
        loss = loss + args.lovasz_weight * iou_loss
        stats['lovasz'] = iou_loss.detach()
        return loss, stats

    @torch.no_grad()
    def finish_epoch(self):
        if self.weight_count.item() > 0:
            target = self.weight_sum / self.weight_count
            self.uncertainty_ema.lerp_(target, 1 - self.args.gucl_ema)
        self.weight_sum.zero_()
        self.weight_count.zero_()

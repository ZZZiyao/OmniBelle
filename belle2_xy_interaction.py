"""Build Belle II models with XY distance as the sole pairwise feature."""

from types import MethodType

import einops
import torch
from omnilearned.layers import get_dr
from omnilearned.neighbors import knn
from omnilearned.runtime import make_model as make_omnilearned_model


XY_DISTANCE = "belle_xy_distance"
HIT_FEATURES = "dgtPixelRow,dgtPixelCol,dgtTime"


def distance_channels(distance, width, column):
    """Keep the control's MLP shape and zero the unused feature channels."""
    zeros_before = distance.new_zeros((*distance.shape[:-1], column))
    zeros_after = distance.new_zeros((*distance.shape[:-1], width - column - 1))
    return torch.cat((zeros_before, distance, zeros_after), dim=-1)


def global_xy_forward(block, hits, mask, indices=None):
    xy = hits[..., :2]
    pair_mask = (mask.unsqueeze(2) & mask.unsqueeze(1)).to(hits.dtype)
    distance = get_dr(xy.unsqueeze(2), xy.unsqueeze(1), pair_mask)
    output = block.mlp(distance_channels(distance, width=3, column=0))
    output = block.feature_drop(output * pair_mask)
    return einops.rearrange(output, "b i j h -> (b h) i j")


def local_xy_forward(block, points, features, mask, indices=None):
    if indices is not None:
        raise ValueError("XY-only local interaction must select neighbors in the XY plane")
    batch, hits, width = features.shape
    xy = points[..., :2]
    indices, neighbor_mask = knn(xy, mask, block.K)
    if block.use_xy_distance:
        neighbors = xy.reshape(batch * hits, 2)[indices].reshape(batch, hits, block.K, 2)
        distance = get_dr(xy.unsqueeze(2), neighbors, neighbor_mask)
        local_features = distance_channels(distance, width=width + 3, column=width)
    else:
        local_features = features.new_zeros((batch, hits, block.K, width + 3))

    centers = mask.reshape(-1).bool()
    local_mask = neighbor_mask.reshape(batch * hits, block.K, 1)[centers]
    hidden = block.mlp(local_features.reshape(batch * hits, block.K, -1)[centers])
    hidden = hidden * local_mask
    for attention in block.in_blocks:
        hidden = attention(hidden, mask=local_mask)
    pooled = hidden.new_zeros((batch * hits, block.K, hidden.shape[-1]))
    pooled[centers] = hidden
    pooled = pooled.reshape(batch, hits, block.K, -1)
    summed = pooled.sum(dim=2)
    return summed / (neighbor_mask + 1e-9).sum(dim=2) * mask, indices


def make_model(config, high_level=False):
    if config.get("interaction_type") != XY_DISTANCE:
        return make_omnilearned_model(config, high_level)
    if (high_level or config.get("mode") != "classifier" or config.get("num_feat") != 3
            or config.get("hit_features") != HIT_FEATURES):
        raise ValueError("XY-only interaction requires the Belle II three-hit-feature classifier")
    # Keep the local projection width fixed across the switch ablation.
    model = make_omnilearned_model(dict(config, interaction_type="astro", local_interaction=True))
    if model.body.use_int:
        model.body.interaction.forward = MethodType(global_xy_forward, model.body.interaction)
    local = model.body.local_physics
    local.use_xy_distance = bool(config.get("local_interaction", True))
    local.forward = MethodType(local_xy_forward, local)
    return model

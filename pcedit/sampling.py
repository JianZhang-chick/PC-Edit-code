"""FLUX inversion, prompt-contrastive localization and region-guided editing."""
import math

import numpy as np
import torch
from scipy.ndimage import binary_dilation, gaussian_filter
from skimage.filters import threshold_otsu
from tqdm import tqdm


STEPS = 15
SOURCE_PROBES = (6, 7, 8)  # Steps are numbered from one, starting at the clean image.
WARMUP_STEPS = 3


def schedule(tokens):
    slope = (1.15 - 0.5) / (4096 - 256)
    shift = math.exp(slope * tokens + (0.5 - slope * 256))
    t = torch.linspace(1, 0, STEPS + 1)
    return (shift / (shift + (1 / t - 1))).tolist()


def contrast(source, target, grid):
    """Mean per-token L2 contrast over double-stream blocks 13 through 18."""
    per_layer = [(t.float() - s.float()).norm(dim=-1) for s, t in zip(source, target)]
    heat = torch.stack(per_layer).mean(dim=0).reshape(grid).cpu().numpy()
    low, high = heat.min(), heat.max()
    if high > low:
        heat = (heat - low) / (high - low)
    return heat


def otsu_mask(heat):
    low, high = heat.min(), heat.max()
    if high <= low:
        return np.zeros_like(heat, dtype=bool)
    heat = gaussian_filter((heat - low) / (high - low + 1e-8), sigma=0.7)
    return heat > threshold_otsu(heat) if heat.max() > heat.min() else np.zeros_like(heat, dtype=bool)


def predict(model, x, text, t, guidance, *, cache=None, edit_weight=None, outputs=None, probe=False):
    return model(img=x, timesteps=x.new_full((1,), t), guidance=x.new_full((1,), guidance),
                 cache=cache, edit_weight=edit_weight, outputs=outputs, localize_only=probe, **text)


def invert(model, x, source, target, grid, times, replacement):
    caches = []
    heat = np.zeros(grid, dtype=np.float32)
    for step, (t, end) in enumerate(tqdm(zip(times, times[1:]), total=STEPS, desc="Inversion"), 1):
        dt = end - t
        cache, mid_cache = {}, {}
        capture = replacement and step in SOURCE_PROBES
        source_out = [] if capture else None
        velocity = predict(model, x, source, t, 1, cache=cache, outputs=source_out)
        if capture:
            target_out = []
            predict(model, x, target, t, 1, outputs=target_out, probe=True)
            heat += contrast(source_out, target_out, grid)
            del source_out, target_out
        mid = predict(model, x + dt / 2 * velocity, source, (t + end) / 2, 1, cache=mid_cache)
        slope = (mid - velocity) / (dt / 2)
        # Preserve the evaluated BF16 operation order in both integration directions.
        x = x + dt * velocity + 0.5 * dt ** 2 * slope
        caches.append((cache, mid_cache))
    source_mask = (binary_dilation(otsu_mask(heat / len(SOURCE_PROBES)), iterations=2)
                   if replacement else np.zeros(grid, dtype=bool))
    return x, caches, source_mask


def edit_latent(model, x, source, target, grid, replacement):
    times = schedule(x.shape[1])
    x, caches, source_mask = invert(model, x, source, target, grid, times[::-1], replacement)
    heat = np.zeros(grid, dtype=np.float32)
    weight_sum = 0
    for step, (t, end) in enumerate(tqdm(zip(times, times[1:]), total=STEPS, desc="Editing"), 1):
        dt = end - t
        source_out, target_out = [], []
        predict(model, x, source, t, 3, outputs=source_out, probe=True)
        predict(model, x, target, t, 3, outputs=target_out, probe=True)
        heat += step * contrast(source_out, target_out, grid)
        del source_out, target_out
        weight_sum += step
        if step <= WARMUP_STEPS:
            edit_weight = 0.5
        else:
            region = source_mask | otsu_mask(heat / weight_sum)
            region = binary_dilation(region, iterations=1)
            edit_weight = torch.from_numpy(region.ravel()).to(x)[None, None, :, None]
        cache, mid_cache = caches.pop()
        velocity = predict(model, x, target, t, 3, cache=cache, edit_weight=edit_weight)
        mid = predict(model, x + dt / 2 * velocity, target, (t + end) / 2, 3,
                      cache=mid_cache, edit_weight=edit_weight)
        slope = (mid - velocity) / (dt / 2)
        x = x + dt * (velocity + 0.5 * dt * slope)
        del cache, mid_cache
    return x

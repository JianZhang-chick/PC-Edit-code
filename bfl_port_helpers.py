"""从我们 diffusers 主线原样复制的纯逻辑(热图散度/mask/软化), 只依赖 numpy/scipy/torch。
供 BFL 移植版 run_bfl_ported.py 用, 保证热图与 mask 行为与 diffusers 版一致。"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, binary_dilation, binary_closing, binary_opening
from scipy.ndimage import label as _scipy_label


def normalize_map(x):
    if x.max() > x.min():
        x = (x - x.min()) / (x.max() - x.min())
    return x.astype(np.float32)


def norm01(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-8) if a.max() > a.min() else np.zeros_like(a)


def soften(m, sigma):
    if sigma <= 0 or m.max() <= 0:
        return m.astype(np.float32)
    s = gaussian_filter(m.astype(np.float32), sigma=sigma)
    return np.clip(np.maximum(s, m), 0.0, 1.0).astype(np.float32)


def make_soft(Mbin, band, feather):
    if band > 0 and Mbin.max() > 0:
        Mb = binary_dilation(Mbin > 0.5, iterations=band).astype(np.float32)
    else:
        Mb = Mbin.astype(np.float32)
    return soften(Mb, feather).astype(np.float32)


def _otsu_threshold(image):
    img = image.copy()
    if img.max() > img.min():
        img = (img - img.min()) / (img.max() - img.min())
    else:
        return np.zeros_like(img)
    bins = 256
    hist, _ = np.histogram(img.flatten(), bins=bins, range=(0, 1))
    hist = hist.astype(float) / (hist.sum() + 1e-8)
    cum_sum = np.cumsum(hist)
    cum_mean = np.cumsum(hist * np.arange(bins))
    total_mean = cum_mean[-1]
    best_thresh, best_var = 0, 0
    for t in range(1, bins):
        w0, w1 = cum_sum[t], 1 - cum_sum[t]
        if w0 == 0 or w1 == 0:
            continue
        mu0 = cum_mean[t] / w0
        mu1 = (total_mean - cum_mean[t]) / w1
        var = w0 * w1 * (mu0 - mu1) ** 2
        if var > best_var:
            best_var = var
            best_thresh = t
    return (img > best_thresh / bins).astype(np.float32)


def build_mask_multi(heat, dilate_iters=0, min_frac=0.0015, close_size=5, close_iter=2, pct_thr=85):
    """多连通块: 保留所有 >=min_frac 的连通块(多物体两侧都存活)。与 diffusers 主线一致。
    close_size/close_iter/pct_thr 可调以收紧mask: 默认(5,2,85)=原行为; 收紧用(3,1,90)等。"""
    if heat.max() <= 0:
        return np.zeros_like(heat, dtype=np.float32)
    otsu = _otsu_threshold(heat)
    pct = np.percentile(heat, pct_thr)
    m = (heat > max(pct, 0.3)).astype(np.float32)
    if otsu.sum() > 0 and otsu.sum() < m.sum():
        m = m * otsu
    if m.sum() > 0:
        if close_iter > 0:
            m = binary_closing(m > 0.5, structure=np.ones((close_size, close_size)), iterations=close_iter).astype(np.float32)
        m = binary_opening(m > 0.5, structure=np.ones((2, 2)), iterations=1).astype(np.float32)
    lab, n = _scipy_label(m > 0.5)
    if n > 0:
        minpx = max(1, int(min_frac * m.size))
        keep = np.zeros_like(m, dtype=np.float32)
        for c in range(1, n + 1):
            comp = (lab == c)
            if comp.sum() >= minpx:
                keep[comp] = 1.0
        m = keep
    if dilate_iters > 0 and m.sum() > 0:
        m = binary_dilation(m > 0.5, iterations=dilate_iters).astype(np.float32)
    return m


def compute_token_divergence(src_list, dst_list, layers, t_h, t_w, normalize=True):
    """逐 token 散度(双流 attn_out, 3D [B,seq,dim] 或 4D)。src/dst per-layer list, index=层id。"""
    divs = []
    for layer_idx in layers:
        if layer_idx >= len(src_list) or layer_idx >= len(dst_list):
            continue
        src = src_list[layer_idx]
        dst = dst_list[layer_idx]
        if src is None or dst is None:
            continue
        src = src[-1:].float()
        dst = dst[-1:].float()
        diff = dst - src
        if diff.ndim == 4:
            div = diff.norm(dim=-1).mean(dim=1)
        elif diff.ndim == 3:
            div = diff.norm(dim=-1)
        else:
            raise ValueError(f"Unsupported feature shape: {tuple(diff.shape)}")
        divs.append(div)
    if not divs:
        return np.zeros((t_h, t_w), dtype=np.float32)
    div_map = torch.stack(divs, dim=0).mean(dim=0)
    seq_len = div_map.shape[-1]
    side = int(math.sqrt(seq_len))
    if side * side != seq_len:
        raise ValueError(f"Token sequence length is not square: {seq_len}")
    div_map = div_map.reshape(side, side).detach().cpu().numpy()
    if div_map.shape != (t_h, t_w):
        div_t = torch.from_numpy(div_map).unsqueeze(0).unsqueeze(0).float()
        div_t = F.interpolate(div_t, size=(t_h, t_w), mode="bilinear", align_corners=False)
        div_map = div_t[0, 0].numpy()
    return normalize_map(div_map) if normalize else div_map.astype(np.float32)

# Modified for the standalone PC_Edit distribution: unused imports were
# removed so the requirements reflect the actual example runtime.
import math
from typing import Callable

import torch
from einops import rearrange, repeat
from torch import Tensor
import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F

from .model import Flux
from .modules.conditioner import HFEmbedder

from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
import os


def prepare(t5: HFEmbedder, clip: HFEmbedder, img: Tensor, prompt: str | list[str]) -> dict[str, Tensor]:
    bs, c, h, w = img.shape
    if bs == 1 and not isinstance(prompt, str):
        bs = len(prompt)

    img = rearrange(img, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    if img.shape[0] == 1 and bs > 1:
        img = repeat(img, "1 ... -> bs ...", bs=bs)

    img_ids = torch.zeros(h // 2, w // 2, 3)
    img_ids[..., 1] = img_ids[..., 1] + torch.arange(h // 2)[:, None]
    img_ids[..., 2] = img_ids[..., 2] + torch.arange(w // 2)[None, :]
    img_ids = repeat(img_ids, "h w c -> b (h w) c", b=bs)

    if isinstance(prompt, str):
        prompt = [prompt]
    txt = t5(prompt)
    if txt.shape[0] == 1 and bs > 1:
        txt = repeat(txt, "1 ... -> bs ...", bs=bs)
    txt_ids = torch.zeros(bs, txt.shape[1], 3)

    vec = clip(prompt)
    if vec.shape[0] == 1 and bs > 1:
        vec = repeat(vec, "1 ... -> bs ...", bs=bs)

    return {
        "img": img,
        "img_ids": img_ids.to(img.device),
        "txt": txt.to(img.device),
        "txt_ids": txt_ids.to(img.device),
        "vec": vec.to(img.device),
    }


def time_shift(mu: float, sigma: float, t: Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def get_lin_function(
    x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15
) -> Callable[[float], float]:
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def get_schedule(
    num_steps: int,
    image_seq_len: int,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
    shift: bool = True,
) -> list[float]:
    # extra step for zero
    timesteps = torch.linspace(1, 0, num_steps + 1)

    # shifting the schedule to favor high timesteps for higher signal images
    if shift:
        # estimate mu based on linear estimation between two points
        mu = get_lin_function(y1=base_shift, y2=max_shift)(image_seq_len)
        timesteps = time_shift(mu, 1.0, timesteps)

    return timesteps.tolist()


def build_inject_list(num_inference_steps: int, inject_step: int, tail_pad: int = 0, front_pad: int = 0):
    total = num_inference_steps - 1
    available_middle = total - front_pad - tail_pad

    if inject_step > available_middle:
        raise ValueError(f"inject_step {inject_step} is too large. Only {available_middle} steps available between front_pad and tail_pad.")

    middle_false = available_middle - inject_step
    middle_list = [False] * middle_false + [True] * inject_step

    inject_list = [True] * front_pad + middle_list + [False] * tail_pad
    return inject_list




def get_controlnet_output(
    controlnet,
    control_patch,
    img,
    vec,
    txt,
    txt_ids,
    img_ids,
    t,
    guidance,
    controlnet_mode,
    controlnet_scale,
    guidance_start,
    guidance_end,
    step_idx,
    total_steps,
):
    if controlnet is None or control_patch is None:
        return None, None

    progress = step_idx / (total_steps - 1)
    if not (guidance_start <= progress <= guidance_end):
        return None, None

    t_tensor = torch.tensor([t], dtype=img.dtype, device=img.device)
    guidance_tensor = torch.tensor([guidance], dtype=img.dtype, device=img.device)

    return controlnet(
        hidden_states=img,
        controlnet_cond=control_patch,
        controlnet_mode=controlnet_mode,
        conditioning_scale=controlnet_scale,
        timestep=t_tensor,
        guidance=guidance_tensor,
        pooled_projections=vec,
        encoder_hidden_states=txt,
        txt_ids=txt_ids[0],
        img_ids=img_ids[0],
        joint_attention_kwargs=None,
        return_dict=False,
    )



def denoise(
    model: Flux,
    # model input
    img: Tensor,
    img_ids: Tensor,
    txt: Tensor,
    txt_ids: Tensor,
    vec: Tensor,
    # sampling parameters
    timesteps: list[float],
    inverse,
    info: dict = None,
    inject_list: list[bool] = None, 
    guidance: float = 4.0,
    controlnet=None,                  
    control_patch=None,             
    controlnet_scale: Union[float, list[float]] = 1.0,
    controlnet_mode: Union[int, list[int]] = 0,
    guidance_start: float = 0.0,
    guidance_end: float = 1.0,
    # ===== 我们方法 step1: 反演时用双流dAttnOut(src vs dst)提取旧物 footprint M_src =====
    dst_txt: Tensor = None,           # 非None且inverse=True时启用 M_src 计算
    dst_vec: Tensor = None,
    msrc_layers: tuple = (13, 14, 15, 16, 17, 18),
    msrc_stop: int = 20,              # 只用前msrc_stop步反演热图(hump加权)
    msrc_dilate: int = 1,
    msrc_close_size: int = 5,
    msrc_close_iter: int = 2,
    msrc_pct: int = 85,
    msrc_binarize: str = 'bmm',   # M_src的二值化方式: 'bmm'=build_mask_multi(percentile∩otsu+形态学,现状) / 'otsu'=纯Otsu(gaussian+阈值,再按msrc_dilate膨胀). 对应去噪侧attn_binarize
    dense_kv: bool = False,   # step4 dense_dyn配套: 反演每步inject=True, 全时间步缓存源KV(供去噪密集注入)
    inv_solver2: int = 1,   # 反演阶数: 1=二阶中点Taylor(现状,与v10 inv_solver2对齐) / 0=一阶Euler(不跑中点前向, inv_noise/inv_vel_eff退化为pred)
):

    if inverse:
        timesteps = timesteps[::-1]
        inject_list = inject_list[::-1]

    print(inject_list)

    guidance_vec = torch.full((img.shape[0],), guidance, device=img.device, dtype=img.dtype)

    if info is not None:
        info['inv_noise'] = {}
        info['inv_vel_eff'] = {}   # 与v10对齐: 缓存pred_mid(2阶有效速度=真正搬动latent的速度), 供vmix精确背景回放; 不动FYS原生inv_noise(TDM用)
        info['map'] = {}
        info['edit_map'] = None

    # ----- M_src(旧物footprint) 累积器: dst_txt给定且反演时启用 -----
    compute_msrc = inverse and (dst_txt is not None) and (info is not None)
    if compute_msrc:
        from bfl_port_helpers import compute_token_divergence, build_mask_multi, norm01
        _gh = _gw = int(round(img.shape[1] ** 0.5))
        _acc_d = np.zeros((_gh, _gw), np.float32); _acc_w = 0.0
        _msrc_max_layer = max(msrc_layers)
        def _msrc_bin(heat):   # M_src热图 -> 二值mask; msrc_binarize 选二值化, msrc_dilate 膨胀
            if msrc_binarize == 'otsu':   # 纯Otsu式: gaussian + 阈值(无percentile/形态学), 再按msrc_dilate膨胀
                from skimage.filters import threshold_otsu
                sm = gaussian_filter(heat.astype(np.float32), sigma=0.7)
                m = (sm > threshold_otsu(sm)).astype(np.float32) if sm.max() > sm.min() else np.zeros_like(heat, np.float32)
                if msrc_dilate > 0 and m.sum() > 0:
                    from scipy.ndimage import binary_dilation
                    m = binary_dilation(m > 0.5, iterations=msrc_dilate).astype(np.float32)
                return m
            return build_mask_multi(heat, msrc_dilate, close_size=msrc_close_size,
                                    close_iter=msrc_close_iter, pct_thr=msrc_pct).astype(np.float32)
        print(f"[M_src] binarize={msrc_binarize} dilate={msrc_dilate}")
        info['inv_M_evo'] = []        # 反演逐步实时footprint mask, 供可视化
        info['inv_heat_evo'] = []     # 反演逐步累积热图(mask由此提取)
        info['inv_heat_inst_evo'] = []  # 反演逐步瞬时dAttnOut热图(本步src vs dst散度)

    desc = "Inversion" if inverse else "Denoising"

    for i, (t_curr, t_prev) in tqdm(enumerate(zip(timesteps[:-1], timesteps[1:])), desc=desc, total=len(timesteps) - 1):
        t_vec = torch.full((img.shape[0],), t_curr, dtype=img.dtype, device=img.device)
        info['t'] = t_prev if inverse else t_curr
        info['inverse'] = inverse
        info['second_order'] = False
        info['inject'] = True if dense_kv else inject_list[i]   # dense_kv: 反演全时间步缓存源KV

        # M_src: 让本步第一段src前向顺带缓存双流13-18的 img_attn(dAttnOut)
        _do_msrc = compute_msrc and (i < msrc_stop)
        if _do_msrc:
            info['cache_attn'] = True; info['attn_cache'] = {}; info['attn_layers'] = tuple(msrc_layers)
        else:
            info['cache_attn'] = False

        controlnet_block_samples, controlnet_single_block_samples = get_controlnet_output(
            controlnet=controlnet,
            control_patch=control_patch,
            img=img,
            vec=vec,
            txt=txt,
            txt_ids=txt_ids,
            img_ids=img_ids,
            t=t_curr,
            guidance=guidance,
            controlnet_mode=controlnet_mode,
            controlnet_scale=controlnet_scale,
            guidance_start=guidance_start,
            guidance_end=guidance_end,
            step_idx=i,
            total_steps=len(timesteps)
        )


        pred, info = model(
            img=img,
            img_ids=img_ids,
            txt=txt,
            txt_ids=txt_ids,
            y=vec,
            timesteps=t_vec,
            guidance=guidance_vec,
            info=info,
            controlnet_block_samples=controlnet_block_samples,
            controlnet_single_block_samples=controlnet_single_block_samples
        )

        # ----- M_src: 取src dAttnOut, 跑一次dst前向取dst dAttnOut, 散度hump累积 -----
        if _do_msrc:
            ao_src = [info['attn_cache'].get(j) for j in range(_msrc_max_layer + 1)]
            info['cache_attn'] = False                      # 关掉, 避免pred_mid段重复缓存
            info_dst = {'inject': False, 'inverse': True, 'second_order': False,
                        't': info['t'], 'type': 'double', 'id': 0, 'dbl_id': 0,
                        'feature': {}, 'edit_map': None, 'map': {},
                        'cache_attn': True, 'attn_cache': {}, 'attn_layers': tuple(msrc_layers)}
            _, info_dst = model(img=img, img_ids=img_ids, txt=dst_txt, txt_ids=txt_ids,
                                y=dst_vec, timesteps=t_vec, guidance=guidance_vec, info=info_dst)
            ao_dst = [info_dst['attn_cache'].get(j) for j in range(_msrc_max_layer + 1)]
            _d_d = compute_token_divergence(ao_src, ao_dst, list(msrc_layers), _gh, _gw)
            _peak = (msrc_stop - 1) / 2.0
            _wgt = float(max(0.0, 1.0 - abs(i - _peak) / max(_peak, 1e-6)))   # hump权重(中间步最重)
            _acc_d += _d_d * _wgt; _acc_w += _wgt
            _rh = norm01(_acc_d / max(_acc_w, 1e-9))
            _rm = _msrc_bin(_rh)
            info['inv_M_evo'].append((f"s{i:02d} (∪{int(_rm.sum())})", _rm))
            info['inv_heat_evo'].append((f"s{i:02d}", _rh.copy()))
            info['inv_heat_inst_evo'].append((f"s{i:02d}", _d_d.copy()))

        if inv_solver2:   # 二阶中点Taylor(现状)
            img_mid = img + (t_prev - t_curr) / 2 * pred

            t_vec_mid = torch.full((img.shape[0],), (t_curr + (t_prev - t_curr) / 2), dtype=img.dtype, device=img.device)
            info['second_order'] = True


            step_idx = i + 0.5
            t_val = t_vec_mid[0].item()

            controlnet_block_samples_mid, controlnet_single_block_samples_mid = get_controlnet_output(
                controlnet=controlnet,
                control_patch=control_patch,
                img=img_mid,
                vec=vec,
                txt=txt,
                txt_ids=txt_ids,
                img_ids=img_ids,
                t=t_val,
                guidance=guidance,
                controlnet_mode=controlnet_mode,
                controlnet_scale=controlnet_scale,
                guidance_start=guidance_start,
                guidance_end=guidance_end,
                step_idx=step_idx,
                total_steps=len(timesteps)
            )

            pred_mid, info = model(
                img=img_mid,
                img_ids=img_ids,
                txt=txt,
                txt_ids=txt_ids,
                y=vec,
                timesteps=t_vec_mid,
                guidance=guidance_vec,
                info=info,
                controlnet_block_samples=controlnet_block_samples_mid,
                controlnet_single_block_samples=controlnet_single_block_samples_mid
            )

            first_order = (pred_mid - pred) / ((t_prev - t_curr) / 2)
            img = img + (t_prev - t_curr) * pred + 0.5 * (t_prev - t_curr) ** 2 * first_order
        else:   # inv_solver2=0: 一阶Euler, 不跑中点前向
            pred_mid = pred
            img = img + (t_prev - t_curr) * pred

        if inverse:
            step =  f'step{ len(timesteps) - i - 2}'
            info['inv_noise'][step] = (pred + pred_mid) / 2   # 一阶: pred_mid=pred -> =pred
            info['inv_vel_eff'][step] = pred_mid   # 有效速度(img += dt*pred_mid); 一阶=pred

    # ----- 反演结束: 构建最终 M_src(旧物footprint) + token索引, 供 denoise_with_TDM 并集 -----
    if compute_msrc:
        _heat = norm01(_acc_d / max(_acc_w, 1e-9))
        _Mgrid = _msrc_bin(_heat)
        _idx = np.nonzero(_Mgrid.flatten() > 0.5)[0]
        info['m_src_heat'] = _heat
        info['m_src_grid'] = _Mgrid
        info['m_src_indices'] = torch.from_numpy(_idx).long().to(img.device)
        info['cache_attn'] = False
        print(f"[M_src] footprint tokens={int(_Mgrid.sum())}/{_Mgrid.size}")

    return img, info


def denoise_with_TDM(
    model: Flux,
    img: Tensor,
    img_ids: Tensor,
    txt: Tensor,
    txt_ids: Tensor,
    vec: Tensor,
    timesteps: list[float],
    inverse,
    width,
    height,
    guidance: float = 4.0,
    info: dict=None,
    inject_list: list[bool] = None,
    tail_pad: int = 1,
    front_pad: int = 3,
    ext_masks=None,   # 我们方法的逐步动态mask (list[LongTensor of token-indices]); 非None则每步覆盖edit_map
    vmix_bg: bool = False,   # 我们方法 step2: stage3起 mask外用src反演速度回拉 (v_used = fb*v_tgt + (1-fb)*v_srcinv)
    vmix_from0: bool = False,  # 我们方法 step5: vmix从第0步就生效(stage1 edit_map=None时fb=0全源速度回放); False=只stage3
    vmix_start: int = -1,      # vmix生效起始步: >=0时 i>=vmix_start 才做vmix(优先于vmix_from0/cut). 设为front_pad=stage1结束后生效; -1=走原vmix_from0/cut逻辑
    vmix_eff: bool = False,    # 与v10对齐: vmix背景速度用pred_mid(有效速度)精确回放, 替代FYS原生(pred+pred_mid)/2
    vmix_w: float = 1.0,       # 对齐v10的W: 编辑区目标速度外推放大 v_amp=v_eff+(W-1)*(v_eff-v_src). 1.0=不放大(现状), 1.5=v10默认
    vmix_amp_src: str = 'invert',   # vmix_w放大项参考的src速度: 'invert'=反演src(现状) / 'denoise'=去噪阶段src(纯编辑方向, 仅编辑区放大用); 背景回拉恒用反演src
    vmix_bg_pull: str = 'on',   # vmix背景(1-fb)项: 'on'=用反演src回拉背景(现状,放大与背景混合耦合) / 'off'=用正常dst速度(不回放src, 解耦=只放大编辑区不动背景)
    solver2: int = 1,          # 去噪阶数: 1=二阶中点Taylor(现状,与v10 solver2对齐) / 0=一阶Euler(不跑中点前向, _v_eff=pred). 不影响TDM/dAttnOut的mask信号
    attn_mask: bool = False,  # 我们方法 step3: stage2用dAttnOut(src vs dst双流13-18散度)取mask替代FYS的delta-Otsu TDM
    attn_binarize: str = 'bmm',  # attn_mask的二值化方式: 'bmm'=build_mask_multi(percentile85∩otsu+形态学,现状) / 'otsu'=原版TDM式(gaussian+纯Otsu). 同一张dAttnOut热图, 只换二值化, 用于隔离"信号vs二值化"
    attn_dilate: int = 0,        # 去噪动态mask向外膨胀N圈(bmm/otsu二值化后统一应用); 0=不膨胀(现状). 治dAttnOut mask太紧/编辑区偏小. 对应反演侧msrc_dilate
    src_txt: Tensor = None,   # attn_mask时: 当前latent再跑一次src prompt前向取attnout
    src_vec: Tensor = None,
    attn_layers: tuple = (13, 14, 15, 16, 17, 18),
    dense_dyn: bool = False,  # step4: 每步动态mask(front_pad后每步从dAttnOut热图更新edit_map) + 每步密集KV注入(inject恒True); 保留stage1(front_pad全源)和vmix只在stage3
    soft_boundary: bool = False,  # step6: 羽化软mask边界, KV软混(fb*tgt+(1-fb)*src)+vmix软混, 替代硬二值edit_map
    soft_band: int = 1,
    soft_feather: float = 1.5,
    kv_beta: float = 1.0,   # 对齐v10的v_beta: front之后KV注入强度, mask外fb=1-(1-edit_soft)*kv_beta. 1.0=满源(现状), 0.15=只注15%源(v10默认,保源主要靠vmix)
    kv_beta_front: float = 1.0,   # front阶段(全图源KV注入)的独立注入强度: out=(1-fb)*当前+fb*源. 1.0=满源(现状), <1.0=只注该比例源
    inject_k: int = 1,   # 独立开关: 1=注源K(key), 0=K保持target(不改注意力路由)
    inject_v: int = 1,   # 独立开关: 1=注源V(value), 0=V保持target(不读源内容库)
    den_stop: int = 10**9,   # 去噪热图/mask在第den_stop步后停止更新(冻结edit_map沿用上一步); 默认极大=每步更新. 对应反演侧msrc_stop
    int_form1: bool = False,  # 鲁棒性测试: 用原始积分式 dt*pred+0.5dt^2*fo(与默认dt*v_eff数学等价, 仅FP舍入不同)
    controlnet=None,
    control_patch=None,
    controlnet_scale: Union[float, list[float]] = 1.0,
    controlnet_mode: Union[int, list[int]] = 0,
    guidance_start: float = 0.0,
    guidance_end: float = 1.0
):

    if inverse:
        timesteps = timesteps[::-1]
        inject_list = inject_list[::-1]

    print(inject_list)

    guidance_vec = torch.full((img.shape[0],), guidance, device=img.device, dtype=img.dtype)

    desc = "Inversion" if inverse else "Denoising"

    info['inject_k'] = bool(inject_k)   # 传给单流块(layers.py)的KV注入分支: 控制是否软混源K
    info['inject_v'] = bool(inject_v)   # 控制是否软混源V
    print(f"[inject] inject_k={bool(inject_k)} inject_v={bool(inject_v)} den_stop={den_stop}")

    cut = len(inject_list) - info['inject_step'] - 2 - tail_pad

    print(f"Cutting at {cut} step")

    if info is not None:
        info['map'] = {}
        info['edit_map'] = None

    # ----- step3: dAttnOut(src vs dst)动态热图累积器(替代delta-Otsu TDM) -----
    if info is not None:
        info['edit_soft'] = None   # step6: 软边界per-token权重(None=走硬edit_map)
        info['edit_soft_kv'] = None   # KV注入用权重(=edit_soft经kv_beta衰减); vmix仍用edit_soft
        info['front_beta'] = kv_beta_front   # front阶段全图注入强度(layers.py else分支读取); 1.0=满源(现状)
    if attn_mask:
        from bfl_port_helpers import compute_token_divergence, build_mask_multi, norm01, make_soft
        _agh = int(round(img.shape[1] ** 0.5)); _agw = _agh
        _attn_heat_sum = np.zeros((_agh, _agw), np.float32); _attn_w = 0.0
        _amax_layer = max(attn_layers)
        def _attn_bin(heat):   # 同一张dAttnOut热图 -> 二值mask; attn_binarize 选二值化方式, attn_dilate 膨胀
            if attn_binarize == 'otsu':   # 原版TDM式: gaussian平滑 + 纯Otsu自适应阈值(无percentile/形态学)
                from skimage.filters import threshold_otsu
                sm = gaussian_filter(heat.astype(np.float32), sigma=0.7)
                m = (sm > threshold_otsu(sm)).astype(np.float32) if sm.max() > sm.min() else np.zeros_like(heat, np.float32)
            else:
                m = build_mask_multi(heat, 0).astype(np.float32)   # 默认: percentile85∩otsu + closing/opening + 连通块过滤
            if attn_dilate > 0 and m.sum() > 0:   # 两种二值化后统一向外膨胀attn_dilate圈
                from scipy.ndimage import binary_dilation
                m = binary_dilation(m > 0.5, iterations=attn_dilate).astype(np.float32)
            return m
        print(f"[attn_mask] binarize={attn_binarize} dilate={attn_dilate}")
        info['attn_heat_evo'] = []        # 去噪逐步累积热图(mask由此提取)
        info['attn_heat_inst_evo'] = []   # 去噪逐步瞬时dAttnOut热图(本步src vs dst散度)
        info['attn_mask_evo'] = []        # 去噪逐步实时mask (build_mask_multi(累积热图)∪M_src)

    for i, (t_curr, t_prev) in tqdm(enumerate(zip(timesteps[:-1], timesteps[1:])), desc=desc, total=len(timesteps) - 1):
        # if i == 10:
        #     break
        t_vec = torch.full((img.shape[0],), t_curr, dtype=img.dtype, device=img.device)


        step =  f'step{ i}'
        pred_src = info['inv_noise'][step]
        _v_src_denoise = None   # vmix_amp_src='denoise'时: 本步"去噪阶段src速度"(下方src前向顺带捕获); 无则回落反演src

        # ----- step3: 当前latent对src/dst各跑一次前向取dAttnOut, 双流13-18散度 -> 累积热图 (dense_dyn:每步; 否则i<=cut). i>=den_stop后停止更新热图/mask(冻结edit_map) -----
        if attn_mask and (dense_dyn or i <= cut) and i < den_stop:
            def _attn_info():
                return {'inject': False, 'inverse': False, 'second_order': False, 't': t_curr,
                        'type': 'double', 'id': 0, 'dbl_id': 0, 'feature': {}, 'edit_map': None, 'map': {},
                        'cache_attn': True, 'attn_cache': {}, 'attn_layers': tuple(attn_layers)}
            _is = _attn_info()
            _v_src_denoise, _is = model(img=img, img_ids=img_ids, txt=src_txt, txt_ids=txt_ids, y=src_vec,
                           timesteps=t_vec, guidance=guidance_vec, info=_is)   # 顺带捕获去噪阶段src速度(无注入, 纯src prompt@当前latent)
            _ao_s = [_is['attn_cache'].get(j) for j in range(_amax_layer + 1)]
            _id = _attn_info()
            _, _id = model(img=img, img_ids=img_ids, txt=txt, txt_ids=txt_ids, y=vec,
                           timesteps=t_vec, guidance=guidance_vec, info=_id)
            _ao_d = [_id['attn_cache'].get(j) for j in range(_amax_layer + 1)]
            _hs = compute_token_divergence(_ao_s, _ao_d, list(attn_layers), _agh, _agw)
            _pw = (i + 1)
            _attn_heat_sum += _hs * _pw; _attn_w += _pw
            _arun = norm01(_attn_heat_sum / max(_attn_w, 1e-9))
            _amask = _attn_bin(_arun)
            if info.get('m_src_grid') is not None:
                _amask = np.maximum(_amask, info['m_src_grid'])   # 实时 ∪ M_src(展示最终edit区构成)
            info['attn_heat_evo'].append((f"s{i}", _arun.copy()))
            info['attn_heat_inst_evo'].append((f"s{i}", _hs.copy()))
            info['attn_mask_evo'].append((f"s{i} (∪{int(_amask.sum())})", _amask))
            # step4: dense_dyn 时, front_pad后每步用实时mask更新edit_map(stage1=front_pad前保持edit_map=None走全源)
            if dense_dyn and i >= front_pad:
                info['edit_map'] = torch.from_numpy(np.nonzero(_amask.flatten() > 0.5)[0]).long().to(img.device)
                if soft_boundary:   # step6: 羽化软mask(KV软混+vmix软混用)
                    _msoft = make_soft(_amask, soft_band, soft_feather)
                    info['edit_soft'] = torch.from_numpy(_msoft.flatten()).to(img.device)
                    _mkv = 1.0 - (1.0 - _msoft) * kv_beta   # KV注入: mask外注kv_beta比例源(对齐v10 v_beta); vmix另用edit_soft全权重
                    info['edit_soft_kv'] = torch.from_numpy(_mkv.flatten()).to(img.device)

        if ext_masks is not None:   # 每步用我们方法的动态mask覆盖edit_map(替代FYS自身TDM与早期info['mask'])
            info['edit_map'] = ext_masks[min(i, len(ext_masks) - 1)].to(img.device)

        pred_tar, _ = model(
            img=img,
            img_ids=img_ids,
            txt=txt,
            txt_ids=txt_ids,
            y=vec,
            timesteps=t_vec,
            guidance=guidance_vec,
            info=None
        )
        img_mid_test = img + (t_prev - t_curr) / 2 * pred_tar
        t_vec_mid = torch.full((img.shape[0],), (t_curr + (t_prev - t_curr) / 2), dtype=img.dtype, device=img.device)
        pred_mid_test, _ = model(
            img=img_mid_test,
            img_ids=img_ids,
            txt=txt,
            txt_ids=txt_ids,
            y=vec,
            timesteps=t_vec_mid,
            guidance=guidance_vec,
            info=None
        )
        first_order = (pred_mid_test - pred_tar) / ((t_prev - t_curr) / 2)
        pred_tar = (pred_mid_test + pred_tar) / 2


        delta = (pred_src - pred_tar).pow(2).sum(dim=-1).sqrt()

        
        delta_min = delta.min()
        delta_max = delta.max()
        delta_norm = (delta - delta_min) / (delta_max - delta_min)
        H_patch = math.ceil(height / 16)
        W_patch = math.ceil(width / 16)
        delta_map = delta_norm[0].reshape(W_patch, H_patch)

        if info is not None and i >= front_pad and i <= cut:
            info['map'][f"{i}_delta_map"] = delta_map


        vis_dir = info.get("vis_path", None)
        if vis_dir:
            delta_dir = os.path.join(vis_dir, "delta")
            os.makedirs(delta_dir, exist_ok=True)
            plt.imsave(os.path.join(delta_dir, f"delta_map_{i}.png"), delta_map.to(torch.float32).cpu().numpy(), cmap="viridis")



        if ext_masks is None and i == cut and attn_mask and not dense_dyn:
            # ===== step3: 用累积的 dAttnOut 热图 + 我们的 build_mask_multi 取 mask(替代 delta-Otsu TDM) =====
            _cur = norm01(_attn_heat_sum / max(_attn_w, 1e-9))
            _Mgrid = _attn_bin(_cur)
            edit_indices = torch.from_numpy(np.nonzero(_Mgrid.flatten() > 0.5)[0]).long().to(img.device)
            info['attn_mask_heat'] = _cur; info['attn_mask_grid'] = _Mgrid
            print(f"[attn_mask] dAttnOut mask tokens={int(_Mgrid.sum())}/{_Mgrid.size}")
            if info.get('m_src_indices') is not None:
                _ms = info['m_src_indices'].to(edit_indices.device); _before = int(edit_indices.numel())
                edit_indices = torch.unique(torch.cat([edit_indices, _ms]))
                print(f"[edit_map] dAttnTDM={_before} ∪ M_src={int(_ms.numel())} -> {int(edit_indices.numel())}")
            info["edit_map"] = edit_indices
            if soft_boundary:   # step6: 羽化软mask(dAttnOut mask ∪ M_src)
                _um = np.maximum(_Mgrid, info['m_src_grid']) if info.get('m_src_grid') is not None else _Mgrid
                _msoft = make_soft(_um, soft_band, soft_feather)
                info['edit_soft'] = torch.from_numpy(_msoft.flatten()).to(img.device)
                info['edit_soft_kv'] = torch.from_numpy((1.0 - (1.0 - _msoft) * kv_beta).flatten()).to(img.device)

        elif ext_masks is None and i == cut and not attn_mask:
            delta_stack = torch.stack([v for k, v in info['map'].items() if k.endswith("_delta_map")], dim=0)  # [N, H_patch, W_patch]
            # np.save("delta_stack.npy", delta_stack.cpu().to(torch.float32).numpy())

            scale = 5
            softmax_weights = F.softmax(delta_stack * scale, dim=0)  # [N, H, W]
            soft_mask = (delta_stack * softmax_weights).sum(dim=0)  # [H, W]
            soft_np = soft_mask.to(torch.float32).cpu().numpy()  # [H_patch, W_patch]
            smoothed_np = gaussian_filter(soft_np, sigma=0.7)

            from skimage.filters import threshold_otsu

            threshold = threshold_otsu(smoothed_np)
            # print("Otsu threshold:", threshold)
            # values = smoothed_np.flatten()
            # plt.figure(figsize=(6,4))
            # sns.histplot(values, bins=50, kde=True, color="lightblue", stat="count", alpha=0.6)
            # plt.axvline(threshold, color="red", linestyle="--", linewidth=1, label=f"Otsu τ = {threshold:.2f}")
            # plt.xlim(0, 1)
            # plt.xlabel("Value")
            # plt.ylabel("Density")
            # plt.legend()
            # plt.title("Smoothed values distribution")
            # plt.savefig("smoothed_dist.png", dpi=300, bbox_inches="tight")
            # import pdb; pdb.set_trace()


            smoothed_binary_np = (smoothed_np > threshold).astype(np.uint8)
            binary_map = torch.tensor(smoothed_binary_np, device=delta_stack.device, dtype=torch.float32)


            # flatten and extract foreground patch indices
            edit_map_flat = binary_map.flatten()  # [N_patch]
            edit_indices = (edit_map_flat > 0).nonzero(as_tuple=False).squeeze(1)  # [N_foreground]

            # ===== 我们方法 step1: 把反演旧物 footprint M_src 并入 TDM(并集) =====
            if info.get('m_src_indices') is not None:
                _ms = info['m_src_indices'].to(edit_indices.device)
                _before = int(edit_indices.numel())
                edit_indices = torch.unique(torch.cat([edit_indices, _ms]))
                print(f"[edit_map] TDM={_before} ∪ M_src={int(_ms.numel())} -> {int(edit_indices.numel())}")

            info["edit_map"] = edit_indices


            if vis_dir:
                plt.figure()
                plt.imshow(binary_map.to(torch.float32).cpu().numpy(), cmap='viridis')
                plt.colorbar()
                plt.title("Edit Map")
                plt.savefig(os.path.join(vis_dir, "edit_map.png"))
                plt.close()
                print("Saved edit map visualization to edit_map.png")





        info['t'] = t_prev if inverse else t_curr
        info['inverse'] = inverse
        info['second_order'] = False
        info['inject'] = True if dense_dyn else inject_list[i]   # step4: dense_dyn每步密集注入KV


        controlnet_block_samples, controlnet_single_block_samples = get_controlnet_output(
            controlnet=controlnet,
            control_patch=control_patch,
            img=img,
            vec=vec,
            txt=txt,
            txt_ids=txt_ids,
            img_ids=img_ids,
            t=t_curr,
            guidance=guidance,
            controlnet_mode=controlnet_mode,
            controlnet_scale=controlnet_scale,
            guidance_start=guidance_start,
            guidance_end=guidance_end,
            step_idx=i,
            total_steps=len(timesteps)
        )


        pred, info = model(
            img=img,
            img_ids=img_ids,
            txt=txt,
            txt_ids=txt_ids,
            y=vec,
            timesteps=t_vec,
            guidance=guidance_vec,
            info=info,
            controlnet_block_samples=controlnet_block_samples,
            controlnet_single_block_samples=controlnet_single_block_samples
        )

        _dt = (t_prev - t_curr)
        if solver2:   # 二阶中点Taylor(现状): 中点重算速度场 -> 有效速度
            img_mid = img + (t_prev - t_curr) / 2 * pred

            t_vec_mid = torch.full((img.shape[0],), (t_curr + (t_prev - t_curr) / 2), dtype=img.dtype, device=img.device)
            info['second_order'] = True

            step_idx = i + 0.5
            t_val = t_vec_mid[0].item()
            controlnet_block_samples_mid, controlnet_single_block_samples_mid = get_controlnet_output(
                controlnet=controlnet,
                control_patch=control_patch,
                img=img_mid,
                vec=vec,
                txt=txt,
                txt_ids=txt_ids,
                img_ids=img_ids,
                t=t_val,
                guidance=guidance,
                controlnet_mode=controlnet_mode,
                controlnet_scale=controlnet_scale,
                guidance_start=guidance_start,
                guidance_end=guidance_end,
                step_idx=step_idx,
                total_steps=len(timesteps)
            )

            pred_mid, info = model(
                img=img_mid,
                img_ids=img_ids,
                txt=txt,
                txt_ids=txt_ids,
                y=vec,
                timesteps=t_vec_mid,
                guidance=guidance_vec,
                info=info,
                controlnet_block_samples=controlnet_block_samples_mid,
                controlnet_single_block_samples=controlnet_single_block_samples_mid
            )

            first_order = (pred_mid - pred) / ((t_prev - t_curr) / 2)
            _v_eff = pred + 0.5 * _dt * first_order   # 2阶有效目标速度 (= dt*pred+0.5dt^2*fo 的等价 v)
        else:   # solver2=0: 一阶Euler, 不跑中点前向, first_order=0 -> 各下游分支退化为 dt*pred
            first_order = torch.zeros_like(pred)
            _v_eff = pred
        # ===== 我们方法 step2/5: mask外用src反演速度回拉. vmix_start>=0时按i>=vmix_start; 否则vmix_from0=每步(stage1全源)/默认只stage3(i>=cut) =====
        _vmix_on = (i >= vmix_start) if vmix_start >= 0 else (vmix_from0 or i >= cut)
        if vmix_bg and _vmix_on:
            if soft_boundary and info.get('edit_soft') is not None:   # step6: 软边界权重
                _fb = info['edit_soft'].to(device=img.device, dtype=_v_eff.dtype)[None, :, None]
            else:
                _em = info.get('edit_map')
                _fb = torch.zeros(img.shape[1], device=img.device, dtype=_v_eff.dtype)
                if _em is not None:
                    _fb[_em] = 1.0               # 1=edit_map内=tgt速度 / 0=外=src反演速度
                # edit_map为None(stage1)时 _fb 全0 -> 全图源速度回放
                _fb = _fb[None, :, None]
            _vsrc_data = info['inv_vel_eff'][step] if (vmix_eff and info.get('inv_vel_eff', {}).get(step) is not None) else pred_src
            _vsrc = _vsrc_data.to(device=img.device, dtype=_v_eff.dtype)   # vmix_eff: 用pred_mid(有效速度)精确回放背景, 否则FYS原生inv_noise
            # 放大项参考src: denoise模式且本步有去噪src -> 用去噪src(同一latent的纯编辑方向); 否则回落反演src(现状)
            if vmix_amp_src == 'denoise' and _v_src_denoise is not None:
                _vsrc_amp = _v_src_denoise.to(device=img.device, dtype=_v_eff.dtype)
            else:
                _vsrc_amp = _vsrc
            _v_amp = _v_eff + (vmix_w - 1.0) * (_v_eff - _vsrc_amp)   # 对齐v10 W: 编辑区目标速度沿(目标-参考src)外推放大; W=1时=_v_eff不变
            # 背景(1-fb)项: on=反演src回拉(现状,保背景) / off=正常dst速度_v_eff(不回放src, 与放大解耦=只放大编辑区)
            _v_bg = _vsrc if vmix_bg_pull == 'on' else _v_eff
            _v_used = _fb * _v_amp + (1.0 - _fb) * _v_bg
            img = img + _dt * _v_used
        elif int_form1:
            img = img + (t_prev - t_curr) * pred + 0.5 * (t_prev - t_curr) ** 2 * first_order  # 原始FP式
        else:
            img = img + _dt * _v_eff
        if info.get('dump_latents') is not None:
            info['dump_latents'].append(img.detach().float().cpu())

    return img, info


def unpack(x: Tensor, height: int, width: int) -> Tensor:
    return rearrange(
        x,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=math.ceil(height / 16),
        w=math.ceil(width / 16),
        ph=2,
        pw=2,
    )

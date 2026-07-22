import math
from dataclasses import dataclass

import torch
from einops import rearrange
from torch import Tensor, nn

from flux.math import attention, attention_probe, rope

import os

class EmbedND(nn.Module):
    def __init__(self, dim: int, theta: int, axes_dim: list[int]):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: Tensor) -> Tensor:
        n_axes = ids.shape[-1]
        emb = torch.cat(
            [rope(ids[..., i], self.axes_dim[i], self.theta) for i in range(n_axes)],
            dim=-3,
        )

        return emb.unsqueeze(1)


def timestep_embedding(t: Tensor, dim, max_period=10000, time_factor: float = 1000.0):
    """
    Create sinusoidal timestep embeddings.
    :param t: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an (N, D) Tensor of positional embeddings.
    """
    t = time_factor * t
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(
        t.device
    )

    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    if torch.is_floating_point(t):
        embedding = embedding.to(t)
    return embedding


class MLPEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden_dim, bias=True)
        self.silu = nn.SiLU()
        self.out_layer = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(self.silu(self.in_layer(x)))


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor):
        x_dtype = x.dtype
        x = x.float()
        rrms = torch.rsqrt(torch.mean(x**2, dim=-1, keepdim=True) + 1e-6)
        return (x * rrms).to(dtype=x_dtype) * self.scale


class QKNorm(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.query_norm = RMSNorm(dim)
        self.key_norm = RMSNorm(dim)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        q = self.query_norm(q)
        k = self.key_norm(k)
        return q.to(v), k.to(v)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.norm = QKNorm(head_dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, pe: Tensor) -> Tensor:
        qkv = self.qkv(x)
        q, k, v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        q, k = self.norm(q, k, v)
        x = attention(q, k, v, pe=pe)
        x = self.proj(x)
        return x


@dataclass
class ModulationOut:
    shift: Tensor
    scale: Tensor
    gate: Tensor


class Modulation(nn.Module):
    def __init__(self, dim: int, double: bool):
        super().__init__()
        self.is_double = double
        self.multiplier = 6 if double else 3
        self.lin = nn.Linear(dim, self.multiplier * dim, bias=True)

    def forward(self, vec: Tensor) -> tuple[ModulationOut, ModulationOut | None]:
        out = self.lin(nn.functional.silu(vec))[:, None, :].chunk(self.multiplier, dim=-1)

        return (
            ModulationOut(*out[:3]),
            ModulationOut(*out[3:]) if self.is_double else None,
        )


class DoubleStreamBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float, qkv_bias: bool = False):
        super().__init__()

        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.img_mod = Modulation(hidden_size, double=True)
        self.img_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_attn = SelfAttention(dim=hidden_size, num_heads=num_heads, qkv_bias=qkv_bias)

        self.img_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size, bias=True),
        )

        self.txt_mod = Modulation(hidden_size, double=True)
        self.txt_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.txt_attn = SelfAttention(dim=hidden_size, num_heads=num_heads, qkv_bias=qkv_bias)

        self.txt_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.txt_mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size, bias=True),
        )

    def forward(self, img: Tensor, txt: Tensor, vec: Tensor, pe: Tensor, info) -> tuple[Tensor, Tensor]:
        img_mod1, img_mod2 = self.img_mod(vec)
        txt_mod1, txt_mod2 = self.txt_mod(vec)

        # prepare image for attention
        img_modulated = self.img_norm1(img)
        img_modulated = (1 + img_mod1.scale) * img_modulated + img_mod1.shift
        img_qkv = self.img_attn.qkv(img_modulated)
        img_q, img_k, img_v = rearrange(img_qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)

        img_q, img_k = self.img_attn.norm(img_q, img_k, img_v)

        # prepare txt for attention
        txt_modulated = self.txt_norm1(txt)
        txt_modulated = (1 + txt_mod1.scale) * txt_modulated + txt_mod1.shift
        txt_qkv = self.txt_attn.qkv(txt_modulated)
        txt_q, txt_k, txt_v = rearrange(txt_qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        txt_q, txt_k = self.txt_attn.norm(txt_q, txt_k, txt_v)

        # run actual attention
        q = torch.cat((txt_q, img_q), dim=2) #[8, 24, 512, 128] + [8, 24, 900, 128] -> [8, 24, 1412, 128]
        k = torch.cat((txt_k, img_k), dim=2)
        v = torch.cat((txt_v, img_v), dim=2)

        # loc_bench 定位信号探针(默认关): 仅当 info 显式请求 cache_attnw 且本层在 attn_layers 时,
        # 走探针版注意力多算一份注意力权重 A; 否则走原 attention(), 行为逐位不变。
        _probe = (info is not None and info.get('dbl_id') in info.get('attn_layers', ())
                  and (info.get('cache_attnw') or info.get('cache_qkv')))
        if _probe and info.get('cache_attnw'):
            attn, _A = attention_probe(q, k, v, pe=pe, txt_len=txt.shape[1],
                                       softmax=info.get('attnw_softmax', True))
            if info.get('attnw_keys', 'img') == 'img':
                _A = _A[..., txt.shape[1]:]   # 只留 image-key 列(去掉文本列): 更空间化, 不被prompt改动全局扰动
            info['attnw_cache'][info['dbl_id']] = _A.mean(dim=1).to(torch.float16).detach()  # 对head求均, 存 [B,L_img,L_keys]
        else:
            attn = attention(q, k, v, pe=pe)

        txt_attn, img_attn = attn[:, : txt.shape[1]], attn[:, txt.shape[1] :]

        # 移植版: 缓存双流块 image-token attn输出(13-18), 供src/dst dAttnOut热图
        if info is not None and info.get('cache_attn') and info.get('dbl_id') in info.get('attn_layers', ()):
            info['attn_cache'][info['dbl_id']] = img_attn.detach()
        # loc_bench: 门控缓存 image-token 的 q/k/v(pre-rope, post-norm), 供 dQ/dK/dV
        if _probe and info.get('cache_qkv'):
            info['qkv_cache'][info['dbl_id']] = (img_q.detach(), img_k.detach(), img_v.detach())

        # calculate the img bloks
        img = img + img_mod1.gate * self.img_attn.proj(img_attn)
        img = img + img_mod2.gate * self.img_mlp((1 + img_mod2.scale) * self.img_norm2(img) + img_mod2.shift)

        # calculate the txt bloks
        txt = txt + txt_mod1.gate * self.txt_attn.proj(txt_attn)
        txt = txt + txt_mod2.gate * self.txt_mlp((1 + txt_mod2.scale) * self.txt_norm2(txt) + txt_mod2.shift)
        return img, txt


class SingleStreamBlock(nn.Module):
    """
    A DiT block with parallel linear layers as described in
    https://arxiv.org/abs/2302.05442 and adapted modulation interface.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qk_scale: float | None = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_size
        self.num_heads = num_heads
        head_dim = hidden_size // num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.mlp_hidden_dim = int(hidden_size * mlp_ratio)
        # qkv and mlp_in
        self.linear1 = nn.Linear(hidden_size, hidden_size * 3 + self.mlp_hidden_dim)
        # proj and mlp_out
        self.linear2 = nn.Linear(hidden_size + self.mlp_hidden_dim, hidden_size)

        self.norm = QKNorm(head_dim)

        self.hidden_size = hidden_size
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.mlp_act = nn.GELU(approximate="tanh")
        self.modulation = Modulation(hidden_size, double=False)

    def forward(self, x: Tensor, vec: Tensor, pe: Tensor, info) -> Tensor:
        mod, _ = self.modulation(vec)
        x_mod = (1 + mod.scale) * self.pre_norm(x) + mod.shift
        qkv, mlp = torch.split(self.linear1(x_mod), [3 * self.hidden_size, self.mlp_hidden_dim], dim=-1)

        q, k, v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        q, k = self.norm(q, k, v)

        # Note: If the memory of your device is not enough, you may consider uncomment the following code.
        # if info['inject'] and info['id'] > 19:
        #     store_path = os.path.join(info['feature_path'], str(info['t']) + '_' + str(info['second_order']) + '_' + str(info['id']) + '_' + info['type'] + '_' + 'V' + '.pth')
        #     if info['inverse']:
        #         torch.save(v, store_path)
        #     if not info['inverse']:
        #         v = torch.load(store_path, weights_only=True)

        # Save the features in the memory

        img_k = k[:, :, 512:, ...]
        img_v = v[:, :, 512:, ...]
        txt_k = k[:, :, :512, ...]
        txt_v = v[:, :, :512, ...]

        # 移植版: 软KV缓存/注入(单流20-37, pre-RoPE). 独立info键, 与下方FYS硬edit_map分支互不干扰
        _mid = info.get('id') if info is not None else None
        if info is not None and _mid in info.get('kv_layers', ()):
            if info.get('cache_kv_mine') is not None:           # 反演: 缓存源 image K/V
                info['cache_kv_mine'][_mid] = (img_k.detach(), img_v.detach())
            elif info.get('inject_kv_mine') is not None and _mid in info['inject_kv_mine']:
                ks, vs = info['inject_kv_mine'][_mid]            # fb=1->dst(当前) / fb=0->源(可能在CPU)
                fb = info['kv_freeness'].to(device=k.device, dtype=k.dtype)[None, None, :, None]
                _ik = info.get('inject_k', True); _iv = info.get('inject_v', True)   # 独立开关: 只注源K/源V
                if _ik:
                    img_k = fb * img_k + (1.0 - fb) * ks.to(device=k.device, dtype=k.dtype)
                if _iv:
                    img_v = fb * img_v + (1.0 - fb) * vs.to(device=v.device, dtype=v.dtype)
                k = torch.cat((txt_k, img_k), dim=2)
                v = torch.cat((txt_v, img_v), dim=2)

        # 只缓存/注入最后 kv_last_n 个单流块: floor = 单流总数 - N. 默认 N=18 → floor=20 → id>=20 等价原 id>19
        _kv_floor = info.get('num_single', 38) - info.get('kv_last_n', 18) if info is not None else 20
        if info is not None and info['inject'] and info['id'] >= _kv_floor:
            # kv_share_so: 二阶predictor/corrector共享同一份缓存(key里second_order固定为'0'), 缓存砍半(对齐v10_2nd); 默认False=分别存(现状,严格)
            _so_tag = '0' if info.get('kv_share_so', False) else str(info['second_order'])
            feature_name_k = str(info['t']) + '_' + _so_tag + '_' + str(info['id']) + '_' + info['type'] + '_' + 'K'
            feature_name_v = str(info['t']) + '_' + _so_tag + '_' + str(info['id']) + '_' + info['type'] + '_' + 'V'

            if info['inverse']:
                # kv_share_so 时只在 predictor(second_order=False)写缓存, corrector 复用predictor那份 -> 不重复存, 对齐v10_2nd
                if not (info.get('kv_share_so', False) and info['second_order']):
                    # KV 缓存位置: 默认存 CPU 省显存; kv_cache_gpu=True 则留在 GPU(省去每步搬运, 更快但更占显存)
                    if info.get('kv_cache_gpu', False):
                        info['feature'][feature_name_k] = img_k
                        info['feature'][feature_name_v] = img_v
                    else:
                        info['feature'][feature_name_k] = img_k.cpu()
                        info['feature'][feature_name_v] = img_v.cpu()
                
            elif info['edit_map'] is not None:
                _ik = info.get('inject_k', True); _iv = info.get('inject_v', True)   # 独立开关: 只注源K/源V
                source_img_k = info['feature'][feature_name_k].to(x.device) if _ik else None
                source_img_v = info['feature'][feature_name_v].to(x.device) if _iv else None

                if info.get('edit_soft') is not None:   # step6: 软边界 fb*tgt+(1-fb)*src (fb=1 edit内/0 外); kv_beta时用edit_soft_kv(mask外只注kv_beta比例源)
                    _fbw = info['edit_soft_kv'] if info.get('edit_soft_kv') is not None else info['edit_soft']
                    fb = _fbw.to(device=img_k.device, dtype=img_k.dtype)[None, None, :, None]
                    out_k = (fb * img_k + (1.0 - fb) * source_img_k) if _ik else img_k
                    out_v = (fb * img_v + (1.0 - fb) * source_img_v) if _iv else img_v
                    k = torch.cat((txt_k, out_k), dim=2)
                    v = torch.cat((txt_v, out_v), dim=2)
                else:
                    edit_indices = info['edit_map']
                    if _ik:
                        source_img_k[:, :, edit_indices, ...] = img_k[:, :, edit_indices, ...]
                    if _iv:
                        source_img_v[:, :, edit_indices, ...] = img_v[:, :, edit_indices, ...]
                    k = torch.cat((txt_k, source_img_k if _ik else img_k), dim=2)
                    v = torch.cat((txt_v, source_img_v if _iv else img_v), dim=2)

            else:
                _ik = info.get('inject_k', True); _iv = info.get('inject_v', True)   # 独立开关: 只注源K/源V
                source_img_k = info['feature'][feature_name_k].to(x.device) if _ik else None
                source_img_v = info['feature'][feature_name_v].to(x.device) if _iv else None

                mask_indices = info['mask'] if 'mask' in info else None

                if mask_indices is not None:
                    if _ik:
                        source_img_k[:, :, mask_indices, ...] = img_k[:, :, mask_indices, ...]
                    if _iv:
                        source_img_v[:, :, mask_indices, ...] = img_v[:, :, mask_indices, ...]

                # front阶段(edit_map未定=全图注入)的注入强度, 独立于kv_beta: out=(1-fb)*当前+fb*源
                # front_beta=1.0 -> 满源(现状, 逐位不变); <1.0 -> 只注 front_beta 比例源
                _fbeta = info.get('front_beta', 1.0)
                if _fbeta < 1.0:
                    if _ik:
                        source_img_k = (1.0 - _fbeta) * img_k + _fbeta * source_img_k
                    if _iv:
                        source_img_v = (1.0 - _fbeta) * img_v + _fbeta * source_img_v

                k = torch.cat((txt_k, source_img_k if _ik else img_k), dim=2)
                v = torch.cat((txt_v, source_img_v if _iv else img_v), dim=2)


        # compute attention
        attn = attention(q, k, v, pe=pe)
        # compute activation in mlp stream, cat again and run second linear layer
        output = self.linear2(torch.cat((attn, self.mlp_act(mlp)), 2))
        return x + mod.gate * output, info


class LastLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True))

    def forward(self, x: Tensor, vec: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=1)
        x = (1 + scale[:, None, :]) * self.norm_final(x) + shift[:, None, :]
        x = self.linear(x)
        return x

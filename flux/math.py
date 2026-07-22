import torch
from einops import rearrange
from torch import Tensor


def attention(q: Tensor, k: Tensor, v: Tensor, pe: Tensor) -> Tensor:
    q, k = apply_rope(q, k, pe)

    x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    x = rearrange(x, "B H L D -> B L (H D)")

    return x


def attention_probe(q: Tensor, k: Tensor, v: Tensor, pe: Tensor, txt_len: int, softmax: bool = True):
    """探针版注意力: 输出 x 与 attention() 逐位一致(同一 SDPA), 额外返回 image-query 行的
    注意力权重 A —— 用于 loc_bench 定位信号(attn_out 的前一步)。仅当 loc_bench 显式请求时调用,
    edit.py / 617 走的仍是上面的 attention(), 行为不受影响。
      softmax=True  -> A = softmax(QK^T/sqrt(d))   (归一化注意力权重 / attention map)
      softmax=False -> A = QK^T/sqrt(d)             (纯 QK 点积分数, pre-softmax)
    返回: x [B, L, H*D], A [B, H, L_img, L_all]  (L_img=图像 query 数, L_all=全序列)
    """
    q, k = apply_rope(q, k, pe)
    x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    x = rearrange(x, "B H L D -> B L (H D)")
    scale = q.shape[-1] ** -0.5
    q_img = q[:, :, txt_len:, :]                              # 只取 image-query 行, 省显存
    s = torch.matmul(q_img, k.transpose(-2, -1)) * scale      # [B, H, L_img, L_all]
    a = s.softmax(dim=-1) if softmax else s
    return x, a

def rope(pos: Tensor, dim: int, theta: int) -> Tensor:
    assert dim % 2 == 0
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
    return out.float()


def apply_rope(xq: Tensor, xk: Tensor, freqs_cis: Tensor) -> tuple[Tensor, Tensor]:
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    xq_out = freqs_cis[..., 0] * xq_[..., 0] + freqs_cis[..., 1] * xq_[..., 1]
    xk_out = freqs_cis[..., 0] * xk_[..., 0] + freqs_cis[..., 1] * xk_[..., 1]
    return xq_out.reshape(*xq.shape).type_as(xq), xk_out.reshape(*xk.shape).type_as(xk)

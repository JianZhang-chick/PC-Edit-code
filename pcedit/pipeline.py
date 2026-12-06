"""Load native FLUX.1-dev weights and edit a single RGB image."""
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from huggingface_hub import snapshot_download
from imwatermark import WatermarkEncoder
from PIL import Image
from safetensors.torch import load_file
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5Tokenizer, pipeline

from .autoencoder import AutoEncoder, AutoEncoderParams
from .model import Flux, FluxParams
from .sampling import edit_latent


def load_weights(factory, params, file, device):
    with torch.device("meta"):
        model = factory(params)
    model.load_state_dict(load_file(str(file), device=str(device)), strict=True, assign=True)
    return model.eval().requires_grad_(False)


def encode_prompt(prompt, tokenizer, encoder, length):
    tokens = tokenizer([prompt], padding="max_length", truncation=True, max_length=length,
                       return_tensors="pt").input_ids.to(encoder.device)
    return encoder(input_ids=tokens, attention_mask=None, output_hidden_states=False)


def to_image(decoded):
    # FLUX's standard invisible watermark operates on BGR values in [0,255].
    rgb = 0.5 * decoded[0].float().clamp(-1, 1) + 0.5
    bgr = (255 * rgb).permute(1, 2, 0).cpu().numpy()[:, :, ::-1]
    encoder = WatermarkEncoder()
    message = 0b001010101111111010000111100111001111010100101110
    encoder.set_watermark("bits", [int(bit) for bit in bin(message)[2:]])
    bgr[:] = encoder.encode(bgr, "dwtDct")
    rgb = torch.from_numpy(bgr[:, :, ::-1]).to(decoded.device)
    rgb = 2 * (rgb / 255).clamp(0, 1) - 1
    return Image.fromarray((127.5 * (rgb + 1)).byte().cpu().numpy())


class Editor:
    def __init__(self, model_dir=None, safety_model="Falconsai/nsfw_image_detection", device="cuda:0"):
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("PC-Edit requires an NVIDIA CUDA GPU with BF16 support.")
        with torch.cuda.device(self.device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("This GPU does not support BF16.")
        if model_dir is None:
            model_dir = snapshot_download("black-forest-labs/FLUX.1-dev", allow_patterns=[
                "flux1-dev.safetensors", "ae.safetensors", "text_encoder/*", "text_encoder_2/*",
                "tokenizer/*", "tokenizer_2/*"])
        root = Path(model_dir)
        self.classifier = pipeline("image-classification", model=str(safety_model), device=self.device)
        self.t5_tokenizer = T5Tokenizer.from_pretrained(root / "tokenizer_2", max_length=512)
        self.clip_tokenizer = CLIPTokenizer.from_pretrained(root / "tokenizer", max_length=77)
        self.t5 = T5EncoderModel.from_pretrained(root / "text_encoder_2", torch_dtype=torch.bfloat16).eval().to(self.device)
        self.clip = CLIPTextModel.from_pretrained(root / "text_encoder", torch_dtype=torch.bfloat16).eval().to(self.device)
        self.model = load_weights(Flux, FluxParams(
            in_channels=64, vec_in_dim=768, context_in_dim=4096, hidden_size=3072,
            mlp_ratio=4.0, num_heads=24, depth=19, depth_single_blocks=38,
            axes_dim=[16, 56, 56], theta=10_000, qkv_bias=True,
        ), root / "flux1-dev.safetensors", self.device)
        self.ae = load_weights(AutoEncoder, AutoEncoderParams(
            in_channels=3, ch=128, out_ch=3, ch_mult=[1, 2, 4, 4],
            num_res_blocks=2, z_channels=16, scale_factor=0.3611, shift_factor=0.1159,
        ), root / "ae.safetensors", self.device)

    def condition(self, prompt, img_ids):
        txt = encode_prompt(prompt, self.t5_tokenizer, self.t5, 512).last_hidden_state
        vec = encode_prompt(prompt, self.clip_tokenizer, self.clip, 77).pooler_output
        return dict(img_ids=img_ids, txt=txt, txt_ids=img_ids.new_zeros((1, txt.shape[1], 3)), y=vec)

    @torch.inference_mode()
    def edit(self, image, source_prompt, target_prompt, task="replacement"):
        if task not in ("replacement", "addition"):
            raise ValueError("Choose replacement or addition.")
        if not source_prompt.strip() or not target_prompt.strip():
            raise ValueError("Supply both the source and target descriptions.")
        width, height = image.size
        width, height = width - width % 16, height - height % 16
        if min(width, height) < 16 or width * height < 256 * 256:
            raise ValueError("The image is too small for FLUX and its watermark after cropping.")
        image = image.crop((0, 0, width, height))
        grid = (height // 16, width // 16)
        pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float() / 127.5 - 1
        latent = self.ae.encode(pixels.unsqueeze(0).to(self.device)).to(torch.bfloat16)
        x = rearrange(latent, "b c (h p) (w q) -> b (h w) (c p q)", p=2, q=2)
        ids = torch.zeros(*grid, 3)
        ids[..., 1] += torch.arange(grid[0])[:, None]
        ids[..., 2] += torch.arange(grid[1])[None, :]
        ids = ids.reshape(1, -1, 3).to(self.device)
        source, target = self.condition(source_prompt, ids), self.condition(target_prompt, ids)
        x = edit_latent(self.model, x, source, target, grid, task == "replacement")
        latent = rearrange(x.float(), "b (h w) (c p q) -> b c (h p) (w q)", h=grid[0], w=grid[1], p=2, q=2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            decoded = self.ae.decode(latent)
        result = to_image(decoded)
        score = next(row["score"] for row in self.classifier(result) if row["label"] == "nsfw")
        if score >= 0.85:
            raise ValueError("The output was rejected by the image safety classifier.")
        return result

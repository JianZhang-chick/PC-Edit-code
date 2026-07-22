# Modified for the standalone PC_Edit distribution: optional ControlNet
# dependencies are imported lazily and model/tokenizer locations are portable.
import os
import re
import time
import gc
from dataclasses import dataclass
from glob import iglob
import argparse
import torch
from einops import rearrange
from PIL import ExifTags, Image

from flux.sampling import denoise, get_schedule, prepare, unpack, denoise_with_TDM, build_inject_list
from flux.util import (configs, embed_watermark, load_ae, load_clip,
                       load_flow_model, load_t5)
from transformers import pipeline
from PIL import Image
import numpy as np

from torch import tensor

import os

# 注: diffusers(FluxControlNetModel/FluxMultiControlNetModel) import 移到 controlnet 分支内,
#     controlnet_type=none 时不导入(避免 FYS 环境 diffusers↔transformers 版本冲突 EncoderDecoderCache)

# Keep the upstream default, but allow a trusted benchmark runner to override
# a known false positive without changing generation. Values above 1.0 only
# disable the save-time filter for that explicitly scoped process.
NSFW_THRESHOLD = float(os.environ.get("FYS_NSFW_THRESHOLD", "0.85"))

@dataclass
class SamplingOptions:
    source_prompt: str
    target_prompt: str
    # prompt: str
    width: int
    height: int
    num_steps: int
    guidance: float
    seed: int | None

@torch.inference_mode()
def encode(init_image, torch_device, ae):
    init_image = torch.from_numpy(init_image).permute(2, 0, 1).float() / 127.5 - 1
    init_image = init_image.unsqueeze(0) 
    init_image = init_image.to(torch_device)
    init_image = ae.encode(init_image.to()).to(torch.bfloat16)
    return init_image


def generate_depth_control_image(source_img: Image.Image, device="cuda"):
    import cv2
    from transformers import DPTForDepthEstimation, DPTImageProcessor

    model = DPTForDepthEstimation.from_pretrained("Intel/dpt-hybrid-midas").to(device).eval()
    processor = DPTImageProcessor.from_pretrained("Intel/dpt-hybrid-midas", use_fast=True)
    W, H = source_img.size
    inputs = processor(images=source_img, return_tensors="pt").to(device)
    with torch.no_grad():
        depth_map = model(**inputs).predicted_depth[0].cpu().numpy()
    depth_resized = cv2.resize(depth_map, (W, H), interpolation=cv2.INTER_CUBIC)
    depth_norm = cv2.normalize(depth_resized, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    depth_rgb = cv2.cvtColor(depth_norm, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(depth_rgb)


def generate_canny_control_image(source_img: Image.Image, device="cuda"):
    import cv2

    W, H = source_img.size
    image_gray = np.array(source_img.convert("L"))
    image_edges = cv2.Canny(image_gray, 100, 200)
    edge_rgb = cv2.cvtColor(image_edges, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(edge_rgb)


@torch.inference_mode()
def main(
    args,
    seed: int | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    num_steps: int | None = None,
    loop: bool = False,
    offload: bool = False,
    add_sampling_metadata: bool = True,
    models=None,   # 批量模式: 传入已加载的 (t5,clip,model,ae,nsfw) 复用, 避免每个case重载模型
):
    """
    Sample the flux model. Either interactively (set `--loop`) or run for a
    single image.

    Args:
        name: Name of the model to load
        height: height of the sample in pixels (should be a multiple of 16)
        width: width of the sample in pixels (should be a multiple of 16)
        seed: Set a seed for sampling
        output_name: where to save the output image, `{idx}` will be replaced
            by the index of the sample
        prompt: Prompt used for sampling
        device: Pytorch device
        num_steps: number of sampling steps (default 4 for schnell, 50 for guidance distilled)
        loop: start an interactive session and sample multiple times
        guidance: guidance value used for guidance distillation
        add_sampling_metadata: Add the prompt to the image Exif metadata
    """
    torch.set_grad_enabled(False)
    name = args.name
    source_prompt = args.source_prompt
    target_prompt = args.target_prompt
    guidance = args.guidance
    output_dir = args.output_dir
    num_steps = args.num_steps
    offload = args.offload

    if name not in configs:
        available = ", ".join(configs.keys())
        raise ValueError(f"Got unknown model name: {name}, chose from {available}")

    torch_device = torch.device(device)
    if num_steps is None:
        num_steps = 4 if name == "flux-schnell" else 25

    # init all components (批量时只在第一个case加载, 之后复用传入的 models)
    if models is None:
        nsfw_model = os.environ.get("NSFW_MODEL", "Falconsai/nsfw_image_detection")
        nsfw_classifier = pipeline("image-classification", model=nsfw_model, device=device)
        t5 = load_t5(torch_device, max_length=256 if name == "flux-schnell" else 512)
        clip = load_clip(torch_device)
        model = load_flow_model(name, device="cpu" if offload else torch_device)
        ae = load_ae(name, device="cpu" if offload else torch_device)
        if offload:
            model.cpu()
            torch.cuda.empty_cache()
            ae.encoder.to(torch_device)
    else:
        t5, clip, model, ae, nsfw_classifier = models
    
    init_image = None
    raw_pil_image = Image.open(args.source_img_dir).convert('RGB')
    init_image = np.array(raw_pil_image)
    
    shape = init_image.shape

    new_h = shape[0] if shape[0] % 16 == 0 else shape[0] - shape[0] % 16
    new_w = shape[1] if shape[1] % 16 == 0 else shape[1] - shape[1] % 16
    init_image = init_image[:new_h, :new_w, :]
    width, height = init_image.shape[0], init_image.shape[1]


    # Process controlnet
    if args.controlnet_type != 'none':
        from diffusers import FluxControlNetModel, FluxMultiControlNetModel
    if args.controlnet_type == 'single':
        if args.controlnet_kind == 'depth':
            control_pil = generate_depth_control_image(raw_pil_image, device=torch_device)
            controlnet = FluxControlNetModel.from_pretrained("Shakker-Labs/FLUX.1-dev-ControlNet-Depth", torch_dtype=torch.bfloat16).to(torch_device)
        elif args.controlnet_kind == 'canny':
            control_pil = generate_canny_control_image(raw_pil_image, device=torch_device)
            controlnet = FluxControlNetModel.from_pretrained("InstantX/FLUX.1-dev-Controlnet-Canny", torch_dtype=torch.bfloat16).to(torch_device)

        control_pil = control_pil.crop((0, 0, new_w, new_h))

        # control_pil.save("control_map_preview.png")
        
        control_tensor = (torch.from_numpy(np.array(control_pil)).permute(2, 0, 1).float().unsqueeze(0) / 255.0).to(torch_device).to(torch.bfloat16)
        control_tensor = control_tensor * 2 - 1
        control_latent = ae.encode(control_tensor.float())
        control_patch = rearrange(control_latent, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2).to(torch.bfloat16)

        print(f'Processed using {args.controlnet_kind} controlnet')
    
    elif args.controlnet_type == 'multi':

        if args.controlnet_kind != 'depth':
            print("Warning: `--controlnet_kind` is ignored when `--controlnet_type` is 'multi'.")

        controlnet_union = FluxControlNetModel.from_pretrained('Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro', torch_dtype=torch.bfloat16).to(torch_device)
        controlnet = FluxMultiControlNetModel([controlnet_union])

        control_pils = [
            generate_depth_control_image(raw_pil_image, device=torch_device),
            generate_canny_control_image(raw_pil_image, device=torch_device)
        ]
        control_patches = []
        for idx, control_pil in enumerate(control_pils):
            control_pil = control_pil.crop((0, 0, new_w, new_h))

            # control_pil.save(f"control_map_preview_{idx + 1}.png")

            control_tensor = (torch.from_numpy(np.array(control_pil)).permute(2, 0, 1).float().unsqueeze(0) / 255.0).to(torch_device).to(torch.bfloat16)
            control_tensor = control_tensor * 2 - 1
            control_latent = ae.encode(control_tensor.float())
            control_patch_i = rearrange(control_latent, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2).to(torch.bfloat16)
            control_patches.append(control_patch_i)

        control_patch = control_patches

        print(f'Processed using multi controlnet')
    else:
        controlnet = None
        control_patch = None


    init_image = encode(init_image, torch_device, ae)
    print("Encoded source image with shape:", init_image.shape)


    # process mask if provided
    if args.mask_path is not None:
        print("Processing mask from:", args.mask_path)
        mask_img = Image.open(args.mask_path).convert("L") 
        mask_np = np.array(mask_img)
        binary = (mask_np > 0).astype(np.float32)
        mask_tensor = torch.from_numpy(binary).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        mask_tensor = torch.nn.functional.interpolate(mask_tensor, size=init_image.shape[2:], mode="bilinear", align_corners=False)
        mask_tensor = (mask_tensor > 0).float()
        ph, pw = 2, 2  # patch size
        pooled = torch.nn.functional.max_pool2d(mask_tensor, kernel_size=(ph, pw), stride=(ph, pw))  # [1, 1, H//ph, W//pw]
        patchified = pooled[0, 0]  
        patchified_flat = patchified.flatten()  # [H//ph * W//pw]
        mask_indices = (patchified_flat > 0).nonzero(as_tuple=False).squeeze(1)


    rng = torch.Generator(device="cpu")
    opts = SamplingOptions(
        source_prompt=source_prompt,
        target_prompt=target_prompt,
        width=width,
        height=height,
        num_steps=num_steps,
        guidance=guidance,
        seed=seed,
    )

    if loop:
        opts = parse_prompt(opts)

    while opts is not None:
        if opts.seed is None:
            opts.seed = rng.seed()
        print(f"Generating with seed {opts.seed}:\n{opts.source_prompt}")
        t0 = time.perf_counter()

        opts.seed = None
        if offload:
            ae = ae.cpu()
            torch.cuda.empty_cache()
            t5, clip = t5.to(torch_device), clip.to(torch_device)

        info = {}
        info['feature_path'] = args.feature_path
        info['feature'] = {}
        info['inject_step'] = args.inject
        info['kv_cache_gpu'] = args.kv_gpu   # 源KV缓存位置: False=CPU(默认), True=GPU(--kv_gpu)
        info['kv_last_n'] = args.kv_last_n   # 只缓存/注入最后 N 个单流块(省显存/内存的主开关), 默认18=现状
        info['kv_share_so'] = args.kv_share_so   # 二阶predictor/corrector共享一份源KV缓存(砍半), 默认False=现状

        if args.vis_path is not None:
            info["vis_path"] = args.vis_path

        if args.mask_path is not None:
            info['mask'] = mask_indices

        os.makedirs(args.feature_path, exist_ok=True)   # makedirs 递归建多级(bench_out/<id>/feat); 原 os.mkdir 建不了多级

        inp = prepare(t5, clip, init_image, prompt=opts.source_prompt)
        inp_target = prepare(t5, clip, init_image, prompt=opts.target_prompt)
        timesteps = get_schedule(opts.num_steps, inp["img"].shape[1], shift=(name != "flux-schnell"))

        # offload TEs to CPU, load model to gpu
        if offload:
            t5, clip = t5.cpu(), clip.cpu()
            torch.cuda.empty_cache()
            model = model.to(torch_device)


        inject_list = build_inject_list(num_inference_steps=len(timesteps), inject_step=info['inject_step'], tail_pad=1, front_pad=args.front) 


        print(timesteps)

        if args.controlnet_type == 'single':
            control_mode = 0
            controlnet_scale = 0.5
            guidance_start = 0.0
            guidance_end = 0.4
        elif args.controlnet_type == 'multi':
            control_mode = [tensor([0], dtype=torch.long).to(torch_device),  tensor([0], dtype=torch.long).to(torch_device)]
            controlnet_scale = [2.5, 3.35]
            guidance_start = 0.1
            guidance_end = 0.7
        else: 
            control_mode = None
            controlnet_scale = None
            guidance_start = 0.0
            guidance_end = 0.0

        # inversion initial noise
        msrc_kwargs = {}
        if getattr(args, 'use_msrc', False):
            msrc_kwargs = dict(dst_txt=inp_target['txt'], dst_vec=inp_target['vec'],
                               msrc_stop=args.msrc_stop, msrc_dilate=args.msrc_dilate,
                               msrc_close_size=args.msrc_close_size, msrc_close_iter=args.msrc_close_iter,
                               msrc_pct=args.msrc_pct)
            print("[use_msrc] 反演将计算 M_src 并在去噪cut步并入TDM")
        z, info = denoise(model, **inp, timesteps=timesteps, guidance=1, inverse=True, info=info, inject_list=inject_list,
                        controlnet=controlnet, control_patch=control_patch, controlnet_scale=controlnet_scale, controlnet_mode=control_mode, guidance_start=guidance_start, guidance_end=guidance_end,
                        dense_kv=getattr(args, 'dense_dyn', False),
                        inv_solver2=getattr(args, 'inv_solver2', 1),
                        msrc_binarize=getattr(args, 'msrc_binarize', 'bmm'),
                        **msrc_kwargs)

        inp_target["img"] = z

        timesteps = get_schedule(opts.num_steps, inp_target["img"].shape[1], shift=(name != "flux-schnell"))

        # denoise initial noise

        x, _ = denoise_with_TDM(model, **inp_target, timesteps=timesteps, guidance=guidance, inverse=False, info=info, width=opts.width, height=opts.height, inject_list=inject_list, tail_pad=1, front_pad=args.front,
                                       vmix_bg=getattr(args, 'vmix', False), vmix_from0=getattr(args, 'vmix_from0', False),
                                       vmix_start=getattr(args, 'vmix_start', -1),
                                       vmix_eff=getattr(args, 'vmix_eff', False),
                                       vmix_w=getattr(args, 'vmix_w', 1.0),
                                       vmix_amp_src=getattr(args, 'vmix_amp_src', 'invert'),
                                       vmix_bg_pull=getattr(args, 'vmix_bg_pull', 'on'),
                                       solver2=getattr(args, 'solver2', 1),
                                       attn_mask=getattr(args, 'attn_mask', False), attn_binarize=getattr(args, 'attn_binarize', 'bmm'),
                                       attn_dilate=getattr(args, 'attn_dilate', 0),
                                       src_txt=inp['txt'], src_vec=inp['vec'],
                                       dense_dyn=getattr(args, 'dense_dyn', False),
                                       soft_boundary=getattr(args, 'soft_boundary', False),
                                       soft_band=getattr(args, 'soft_band', 1), soft_feather=getattr(args, 'soft_feather', 1.5),
                                       kv_beta=getattr(args, 'kv_beta', 1.0),
                                       kv_beta_front=getattr(args, 'kv_beta_front', 1.0),
                                       inject_k=getattr(args, 'inject_k', 1), inject_v=getattr(args, 'inject_v', 1),
                                       den_stop=getattr(args, 'den_stop', 10**9),
                                       int_form1=getattr(args, 'int_form1', False),
                                       controlnet=controlnet, control_patch=control_patch, controlnet_scale=controlnet_scale, controlnet_mode=control_mode, guidance_start=guidance_start, guidance_end=guidance_end)

        
        if offload:
            model.cpu()
            torch.cuda.empty_cache()
            ae.decoder.to(x.device)

        # decode latents to pixel space
        batch_x = unpack(x.float(), opts.width, opts.height)

        for x in batch_x:
            x = x.unsqueeze(0)
            output_name = os.path.join(output_dir, "img_{idx}.png")
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
                idx = 0
            else:
                fns = [fn for fn in iglob(output_name.format(idx="*")) if re.search(r"img_[0-9]+\.png$", fn)]
                if len(fns) > 0:
                    idx = max(int(fn.split("_")[-1].split(".")[0]) for fn in fns) + 1
                else:
                    idx = 0

            with torch.autocast(device_type=torch_device.type, dtype=torch.bfloat16):
                x = ae.decode(x)

            print(f"Decoded image with shape: {x.shape}")

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            fn = output_name.format(idx=idx)
            print(f"Done in {t1 - t0:.1f}s. Saving {fn}")
            # bring into PIL format and save
            x = x.clamp(-1, 1)
            x = embed_watermark(x.float())
            x = rearrange(x[0], "c h w -> h w c")

            img = Image.fromarray((127.5 * (x + 1.0)).cpu().byte().numpy())

            # ===== 论文素材可视化 (对所有case, 不再仅限 use_msrc): =====
            #   原图 src.png + prompts.txt + 反演/去噪 逐步热图 + mask(二值 & overlay) + 最终mask单图
            #   注: 反演热图/M_src 仅 replacement(use_msrc) 有(addition无旧物footprint);
            #       去噪热图/mask 对所有case都有(--attn_mask). 只渲染已算好的数据, 不增加模型前向.
            try:
                import matplotlib; matplotlib.use("Agg")
                import matplotlib.pyplot as _plt
                vdir = args.vis_path if args.vis_path else output_dir
                os.makedirs(vdir, exist_ok=True)
                _caseroot = os.path.dirname(output_dir) or output_dir   # batch: batch_out/<id>
                os.makedirs(_caseroot, exist_ok=True)
                _srcpil = Image.open(args.source_img_dir).convert("RGB")
                _src = np.array(_srcpil)
                _ed = np.array(img)

                # (1) 原图 src.png (放 case 根, 与 edit.png 并排)
                _srcpil.save(os.path.join(_caseroot, "src.png"))
                # (2) prompts.txt: src / dst / 任务类型
                with open(os.path.join(_caseroot, "prompts.txt"), "w", encoding="utf-8") as _pf:
                    _pf.write(f"src_prompt: {getattr(args, 'source_prompt', '')}\n")
                    _pf.write(f"dst_prompt: {getattr(args, 'target_prompt', '')}\n")
                    _pf.write(f"edit_type: {'replacement (+M_src)' if getattr(args, 'use_msrc', False) else 'addition (no M_src)'}\n")

                _ss = np.array(_srcpil.resize((256, 256))) / 255.0
                def _grid(items, title, path, overlay=False, binary=False, cmap='inferno'):
                    if not items: return
                    cols = 7; rows = (len(items) + cols - 1) // cols
                    f, axs = _plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.5)); axs = np.atleast_2d(axs)
                    for k in range(rows * cols):
                        a = axs[k // cols, k % cols]; a.axis('off')
                        if k < len(items):
                            lab, arr = items[k]
                            if overlay:
                                # extent 对齐 256²背景: 否则第二次imshow(64×64 mask)会把轴缩到64px, 背景被裁成左上1/4
                                a.imshow(_ss); a.imshow(arr, cmap='Reds', alpha=0.5, vmin=0, vmax=1,
                                                        extent=(-0.5, _ss.shape[1] - 0.5, _ss.shape[0] - 0.5, -0.5))
                            elif binary:
                                a.imshow(arr, cmap='gray', vmin=0, vmax=1)
                            else:
                                a.imshow(arr, cmap=cmap, vmin=0, vmax=1)
                            a.set_title(lab, fontsize=8)
                    f.suptitle(title, fontsize=12)
                    _plt.tight_layout(rect=[0, 0, 1, 0.97]); _plt.savefig(path, dpi=92, bbox_inches='tight'); _plt.close()

                # 最终 mask 单图 (二值 + overlay), 便于论文单独取用
                def _save_final_mask(mgrid, tag):
                    if mgrid is None: return
                    _mimg = Image.fromarray((mgrid * 255).astype(np.uint8)).resize((_src.shape[1], _src.shape[0]), Image.NEAREST)
                    _mimg.save(os.path.join(vdir, f"{tag}_binary.png"))
                    figf, axf = _plt.subplots(figsize=(5, 5)); axf.imshow(_src)
                    axf.imshow(np.array(_mimg) / 255.0, cmap='Reds', alpha=0.5, vmin=0, vmax=1); axf.axis('off')
                    figf.savefig(os.path.join(vdir, f"{tag}_overlay.png"), dpi=110, bbox_inches='tight'); _plt.close()

                # (3) 去噪逐步: 热图 + mask(dAttnOut∪M_src) 二值 & overlay  [所有case]
                if info.get('attn_heat_evo'):
                    _grid(info.get('attn_heat_inst_evo', []), "Denoise: per-step instantaneous dAttnOut heat (double blocks 13-18)", os.path.join(vdir, "den_heat_inst.png"))
                    _grid(info.get('attn_heat_evo', []), "Denoise: per-step accumulated heat (denoise mask source)", os.path.join(vdir, "den_heat_run.png"))
                    _grid(info.get('attn_mask_evo', []), "Denoise: per-step mask (dAttnOut U M_src) overlay", os.path.join(vdir, "den_mask_evo.png"), overlay=True)
                    _grid(info.get('attn_mask_evo', []), "Denoise: per-step mask (dAttnOut U M_src) binary", os.path.join(vdir, "den_mask_evo_binary.png"), binary=True)
                    if info.get('attn_mask_evo'):
                        _save_final_mask(info['attn_mask_evo'][-1][1], "den_mask_final")

                # (4) 反演逐步: 热图 + M_src mask 二值 & overlay  [仅 replacement/use_msrc]
                if info.get('inv_heat_evo'):
                    _grid(info.get('inv_heat_inst_evo', []), "Inversion: per-step instantaneous dAttnOut heat (double blocks 13-18)", os.path.join(vdir, "inv_heat_inst.png"))
                    _grid(info.get('inv_heat_evo', []), "Inversion: per-step accumulated heat (M_src source)", os.path.join(vdir, "inv_heat_run.png"))
                    _grid(info.get('inv_M_evo', []), "Inversion: per-step M_src footprint overlay", os.path.join(vdir, "inv_mask_evo.png"), overlay=True)
                    _grid(info.get('inv_M_evo', []), "Inversion: per-step M_src footprint binary", os.path.join(vdir, "inv_mask_evo_binary.png"), binary=True)

                # (5) M_src summary 四联 (src/heat/M_src/edited) + M_src grid npy + 最终M_src单图  [仅 use_msrc]
                if getattr(args, 'use_msrc', False) and info.get('m_src_grid') is not None:
                    _heat = info['m_src_heat']; _mg = info['m_src_grid']
                    def _ov(m):
                        return np.array(Image.fromarray((m * 255).astype(np.uint8)).resize(
                            (_src.shape[1], _src.shape[0]), Image.NEAREST)) / 255.0
                    fig, ax = _plt.subplots(1, 4, figsize=(19, 5))
                    ax[0].imshow(_src); ax[0].set_title("src")
                    ax[1].imshow(_heat, cmap='inferno'); ax[1].set_title(f"inv dAttnOut heat (first {args.msrc_stop})")
                    ax[2].imshow(_src); ax[2].imshow(_ov(_mg), cmap='Reds', alpha=0.5); ax[2].set_title(f"M_src ({int(_mg.sum())})")
                    ax[3].imshow(_ed); ax[3].set_title("edited (FYS + M_src)")
                    for a in ax: a.axis('off')
                    _plt.tight_layout(); _plt.savefig(os.path.join(vdir, "msrc_summary.png"), dpi=95, bbox_inches='tight'); _plt.close()
                    np.save(os.path.join(vdir, "m_src_grid.npy"), _mg)
                    _save_final_mask(_mg, "m_src_final")

                print(f"[viz] src.png+prompts.txt + inv/den 热图&mask(二值+overlay)+最终mask单图 -> {_caseroot}")
            except Exception as _e:
                import traceback; print(f"[viz][warn] 可视化失败: {_e}"); traceback.print_exc()

            # img.save(output_dir)
            # print(f"Saved edited image: {output_dir}")


            nsfw_score = [x["score"] for x in nsfw_classifier(img) if x["label"] == "nsfw"][0]
            
            if nsfw_score < NSFW_THRESHOLD:
                exif_data = Image.Exif()
                exif_data[ExifTags.Base.Software] = "AI generated;txt2img;flux"
                exif_data[ExifTags.Base.Make] = "Black Forest Labs"
                exif_data[ExifTags.Base.Model] = name
                if add_sampling_metadata:
                    exif_data[ExifTags.Base.ImageDescription] = source_prompt
                img.save(fn, exif=exif_data)  # PNG 无损 (与其余基线对齐, 消除 jpg 压缩噪声)
                idx += 1
            else:
                print("Your generated image may contain NSFW content.")

            if loop:
                print("-" * 80)
                opts = parse_prompt(opts)
            else:
                opts = None

    # 逐case内存屏障(批量模式): 显式释放本case的源KV缓存(可达数十GB)+回收, 防止跨case累积撑爆内存/显存.
    # info.clear() 丢掉对 feature 缓存字典的引用 -> 其中CPU/GPU张量被回收; 模型(t5/clip/model/ae)在外层复用, 不受影响.
    if 'info' in locals() and isinstance(info, dict):
        info.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return (t5, clip, model, ae, nsfw_classifier)   # 供批量模式复用


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description='RF-Edit')

    parser.add_argument('--name', default='flux-dev', type=str,
                        help='flux model')
    parser.add_argument('--source_img_dir', default='', type=str,
                        help='The path of the source image')
    parser.add_argument('--source_prompt', type=str,
                        help='describe the content of the source image (or leaves it as null)')
    parser.add_argument('--target_prompt', type=str,
                        help='describe the requirement of editing')
    parser.add_argument('--feature_path', type=str, default='feature',
                        help='the path to save the feature ')
    parser.add_argument('--guidance', type=float, default=3,
                        help='guidance scale')
    parser.add_argument('--num_steps', type=int, default=15,
                        help='the number of timesteps for inversion and denoising')
    parser.add_argument('--front', type=int, default=2,
                        help='the number of timesteps of early trajectory initialization')
    parser.add_argument('--inject', type=int, default=4,
                        help='the number of timesteps which apply the feature sharing')
    parser.add_argument('--output_dir', default='output', type=str,
                        help='the path of the edited image')
    parser.add_argument('--offload', action='store_true', help='set it to True if the memory of GPU is not enough')
    parser.add_argument('--mask_path', default=None, type=str, help='path to the binary mask image')
    parser.add_argument('--controlnet_type', type=str, default='none', choices=['none', 'single', 'multi'],
                        help="ControlNet type: 'none' for no control, 'single' for depth or canny, 'multi' for both")
    parser.add_argument('--controlnet_kind', type=str, default='depth', choices=['depth', 'canny'],
                        help="When using 'single' ControlNet, choose 'depth' or 'canny'")
    parser.add_argument('--vis_path', default=None, type=str,
                        help='path to save edit map visualization')

    # =============================================================================
    # 【Baseline 等价性说明】以下"我们方法"参数全部不传(用默认值)时, 代码功能等价原版 FollowYourShape:
    #   - 反演denoise: dst_txt=None不算M_src, inject=inject_list[i], 速度式与原版逐位相同
    #   - 去噪TDM: 2次info=None前向取delta + pred_tar平均 + delta-Otsu mask(attn_mask关)→ 与原版逐句一致
    #   - KV注入: soft_boundary关走硬edit_map分支, inject_k=inject_v=1 → 与原版单流注入逐句一致; 无M_src并入
    #   - 无vmix(vmix_bg关)
    #   唯一非bit-identical点: 去噪速度更新默认走 img+=dt*_v_eff (= dt*pred+0.5dt^2*fo 的数学恒等式,
    #     仅bf16浮点舍入顺序不同, 视觉几乎不可见). 如需100%逐位复现原版速度积分式, 加 --int_form1
    #   基准对照: FollowYourShape_official/ (本地干净副本, 已验证不含任何下列参数)
    # =============================================================================
    # ===== 我们方法 step1: 反演dAttnOut旧物footprint M_src, 去噪cut步并入TDM =====
    parser.add_argument('--use_msrc', action='store_true',
                        help='开启: 反演用双流dAttnOut(src vs target)提取旧物M_src, edit_map=TDM∪M_src')
    parser.add_argument('--vmix', action='store_true',
                        help='step2: stage3起 mask内用tgt速度/mask外用src反演速度回拉(v_used=fb*v_tgt+(1-fb)*v_srcinv)')
    parser.add_argument('--vmix_from0', action='store_true',
                        help='step5: vmix从第0步就生效(stage1 edit_map=None时fb=0全图源速度回放); 需配--vmix')
    parser.add_argument('--vmix_start', type=int, default=-1,
                        help='vmix生效起始步: i>=vmix_start才做vmix(优先于--vmix_from0/cut). 设为front值=stage1结束后生效; -1=走原逻辑; 需配--vmix')
    parser.add_argument('--vmix_w', type=float, default=1.0,
                        help='对齐v10的W: 编辑区目标速度外推放大 v_amp=v_eff+(W-1)*(v_eff-v_src). 1.0=不放大(现状), 1.5=v10默认; 需配--vmix')
    parser.add_argument('--vmix_amp_src', choices=['invert', 'denoise'], default='invert',
                        help='vmix_w放大项参考的src速度: invert=反演src(现状,W>1时把编辑方向与轨迹漂移混在一起) / denoise=去噪阶段src(同一latent的纯编辑方向,更干净; 复用为mask跑的那次src前向,零额外开销). 背景回拉恒用反演src; 仅W>1且--vmix时生效')
    parser.add_argument('--vmix_bg_pull', choices=['on', 'off'], default='on',
                        help='vmix背景(1-fb)项开关: on=用反演src速度回拉背景(现状,放大与背景混合耦合) / off=背景改用正常dst速度(不回放src, 与放大解耦=只放大编辑区、背景不动). 需配--vmix')
    parser.add_argument('--vmix_eff', action='store_true',
                        help='与v10对齐: vmix背景速度用pred_mid(2阶有效速度)精确回放, 替代FYS原生(pred+pred_mid)/2; 需配--vmix')
    parser.add_argument('--attn_mask', action='store_true',
                        help='step3: stage2用dAttnOut(src vs dst双流13-18散度)取mask替代FYS的delta-Otsu TDM(去噪需多跑src前向)')
    parser.add_argument('--attn_binarize', type=str, default='bmm', choices=['bmm', 'otsu'],
                        help='attn_mask的二值化方式: bmm=build_mask_multi(percentile85∩otsu+形态学,现状) / otsu=原版TDM式(gaussian+纯Otsu). 同一张dAttnOut热图只换二值化, 隔离信号vs二值化; 需配--attn_mask')
    parser.add_argument('--attn_dilate', type=int, default=0,
                        help='去噪动态mask向外膨胀N圈(bmm/otsu二值化后统一应用); 0=不膨胀(现状). 治dAttnOut mask太紧/编辑区偏小; 需配--attn_mask. 对应反演侧--msrc_dilate')
    parser.add_argument('--int_form1', action='store_true',
                        help='鲁棒性测试: 用原始积分式 dt*pred+0.5dt^2*fo(与默认等价仅FP舍入不同)')
    parser.add_argument('--solver2', type=int, default=1,
                        help='去噪阶数(对齐v10 --solver2): 1=二阶中点Taylor(现状) / 0=一阶Euler(每步少跑中点前向, 更快但偏卡通发灰, 仅作对照)')
    parser.add_argument('--inv_solver2', type=int, default=1,
                        help='反演阶数(对齐v10 --inv_solver2): 1=二阶中点Taylor(现状,更准z_T) / 0=一阶Euler(反演inv_noise/inv_vel_eff退化为pred)')
    parser.add_argument('--dense_dyn', action='store_true',
                        help='step4: 每步动态mask(front_pad后每步更新edit_map)+每步密集KV注入(inject恒True); 需配--attn_mask; vmix仍只stage3, stage1(front_pad全源)保留')
    parser.add_argument('--soft_boundary', action='store_true',
                        help='step6: 羽化软mask边界, KV软混(fb*tgt+(1-fb)*src)+vmix软混, 替代硬二值edit_map')
    parser.add_argument('--kv_beta', type=float, default=1.0,
                        help='对齐v10 v_beta: front之后KV注入强度, mask外fb=1-(1-edit_soft)*kv_beta. 1.0=满源(现状), 0.15=v10默认(只注15%%源,保源主靠vmix); 需配--soft_boundary')
    parser.add_argument('--kv_beta_front', type=float, default=1.0,
                        help='front阶段(前--front步全图源KV注入)的独立注入强度: out=(1-b)*当前+b*源. 1.0=满源(现状,不改617/pie行为), <1.0=只注该比例源. 与--kv_beta解耦, 各控一段')
    parser.add_argument('--inject_v', type=int, default=1,
                        help='独立开关: 1=注入源src的V(value,默认/现状), 0=V保持target(不读源内容库)')
    parser.add_argument('--inject_k', type=int, default=1,
                        help='独立开关: 1=注入源src的K(key,默认/现状), 0=K保持target(不改注意力路由)')
    parser.add_argument('--kv_gpu', action='store_true',
                        help='源KV缓存位置: 默认(不加)缓存在CPU省显存, 加上则留在GPU(省去每步CPU↔GPU搬运, 更快但更占显存)')
    parser.add_argument('--kv_share_so', action='store_true',
                        help='二阶solver的predictor/corrector共享同一份源KV缓存(缓存砍半, 对齐v10_2nd做法). corrector注入的源KV取"该步起点"而非"中点"(误差O(dt)). 默认(不加)=分别存second_order两份(现状,数值更严格)')
    parser.add_argument('--kv_last_n', type=int, default=18,
                        help='只对最后 N 个单流块做源KV缓存+注入(其余块用自身KV,不缓存). 单流块共38个, 默认18=id20~37(等价原 id>19, 现状). '
                             '设小直接省显存/内存: 缓存量∝N, 如N=6→约16G, N=4→约10G(1024²/28步/二阶基准下). 信息集中在靠后单流块, 注最后几层通常够')
    parser.add_argument('--den_stop', type=int, default=10**9,
                        help='去噪热图/mask在去噪第den_stop步后停止更新(冻结edit_map沿用上一步); 默认极大=每步更新. 对应反演侧--msrc_stop')
    parser.add_argument('--soft_band', type=int, default=1)
    parser.add_argument('--soft_feather', type=float, default=0.0)
    parser.add_argument('--msrc_stop', type=int, default=20, help='M_src只累积前N步反演热图')
    parser.add_argument('--msrc_dilate', type=int, default=1)
    parser.add_argument('--msrc_binarize', type=str, default='bmm', choices=['bmm', 'otsu'],
                        help='M_src(反演旧物footprint)的二值化方式: bmm=build_mask_multi(percentile∩otsu+形态学,现状) / otsu=纯Otsu(gaussian+阈值,再按msrc_dilate膨胀). 对应去噪侧--attn_binarize')
    parser.add_argument('--msrc_close_size', type=int, default=5)
    parser.add_argument('--msrc_close_iter', type=int, default=2)
    parser.add_argument('--msrc_pct', type=int, default=85)

    # ===== 批量模式: 一次加载模型, 循环跑多个 id(从 cases_json 按 id 取 src/dst prompt 与图片) =====
    parser.add_argument('--ids', nargs='+', default=None,
                        help='批量: 给一个或多个 case id, 模型只加载一次循环跑. 非空时忽略 --source_*/--output_dir, 改从 --cases_json 取')
    parser.add_argument('--cases_json', type=str, default=None,
                        help='批量: cases json(list, 每项含 id/src_prompt/dst_prompt/image_filename)')
    parser.add_argument('--images_dir', type=str, default=None,
                        help='批量: 图片目录, 图片路径= images_dir/<image_filename>')
    parser.add_argument('--batch_out', type=str, default='./bench_out',
                        help='批量: 输出根目录, 每个 id 输出到 batch_out/<id>/{feat,vis,img}')


    args = parser.parse_args()

    if args.ids:   # 批量模式
        import json as _json
        _all = _json.load(open(args.cases_json, encoding='utf-8'))
        _byid = {c.get('id'): c for c in _all}
        _models = None
        _ok = _fail = 0
        for _id in args.ids:
            if _id not in _byid:
                print(f"[skip] id '{_id}' 不在 {args.cases_json}"); _fail += 1; continue
            _c = _byid[_id]
            args.source_img_dir = os.path.join(args.images_dir, _c['image_filename'])
            args.source_prompt = _c['src_prompt']
            args.target_prompt = _c['dst_prompt']
            args.feature_path = os.path.join(args.batch_out, _id, 'feat')
            args.vis_path = os.path.join(args.batch_out, _id, 'vis')
            args.output_dir = os.path.join(args.batch_out, _id, 'img')
            print(f"\n==================== [{_id}] {_c['image_filename']} ====================")
            try:
                _models = main(args, models=_models)   # 第一个case加载并返回模型, 之后复用
                _ok += 1
            except Exception as _e:
                print(f"[ERR] case '{_id}' 失败: {_e}"); _fail += 1
            gc.collect(); torch.cuda.empty_cache()   # 每case收尾: 成功已在main内清info; 失败时_e此时已析构, 回收其traceback曾持有的info
        print(f"\n##### 批量完成: 成功 {_ok} / 失败 {_fail} / 共 {len(args.ids)} -> {args.batch_out} #####")
    else:
        main(args)

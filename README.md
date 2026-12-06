# PC-Edit

**Prompt-Contrastive Region Discovery and Region-Guided Editing**

PC-Edit uses FLUX.1-dev to replace or add objects in an image without a user-drawn mask. It compares a description of the source scene with a description of the desired scene. This release contains the inference configuration that samples inversion steps **6, 7 and 8** for source-object localization.

[中文使用说明](README.zh-CN.md)

## Install

Use Python 3.10 on Linux and an NVIDIA GPU that supports BF16. The bundled examples are 1024 × 1024. At this resolution the source K/V cache uses 25.31 GiB of host RAM in addition to model-loading memory. The reference hardware is one NVIDIA A800 80 GB.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

For automatic downloads, request access to the gated FLUX.1-dev weights and run `huggingface-cli login` with an account that has access. The editor also loads an image safety classifier. [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) · [Safety classifier](https://huggingface.co/Falconsai/nsfw_image_detection)

## Reproduce the examples

Run these commands from the directory containing `edit.py`.

```bash
python edit.py --example basket_dog
python edit.py --example basket_dog snowy_pair snowy_trio rabbit_collar
```

The second command loads the weights once for all four edits. Each example folder contains `source.png`, the two exact prompts and task in `edit.json`, and the original experiment's `reference.png`. The CLI saves each new image to `outputs/<name>.png` and compares its decoded RGB pixels against the reference. Use `--output-dir` to change the destination. Pixel equality can depend on GPU, attention kernels and library versions.

| Example | Source | PC-Edit reference | Requested change |
|---|---|---|---|
| [basket_dog](example/basket_dog/edit.json) | <img src="example/basket_dog/source.png" width="145" alt="Cat in a basket"> | <img src="example/basket_dog/reference.png" width="145" alt="Dog in the basket"> | Replace the cat with a dog. |
| [snowy_pair](example/snowy_pair/edit.json) | <img src="example/snowy_pair/source.png" width="145" alt="Fox and goose on a path"> | <img src="example/snowy_pair/reference.png" width="145" alt="Dog and cat on the path"> | Replace the fox and goose with a dog and a cat. |
| [snowy_trio](example/snowy_trio/edit.json) | <img src="example/snowy_trio/source.png" width="145" alt="Fox, wolf and deer on a path"> | <img src="example/snowy_trio/reference.png" width="145" alt="Husky, polar bear and rabbit on the path"> | Replace all three animals. |
| [rabbit_collar](example/rabbit_collar/edit.json) | <img src="example/rabbit_collar/source.png" width="145" alt="Brown rabbit"> | <img src="example/rabbit_collar/reference.png" width="145" alt="Rabbit with a yellow collar"> | Add a yellow collar to the rabbit. |

## Edit your own image

Describe the full scene before and after the change, keeping unrelated wording consistent. Select `replacement` when an existing object should disappear and `addition` when the original objects should remain. The editor converts input to RGB and crops up to 15 pixels from the right and bottom to fit the FLUX grid. After cropping, the watermark requires an area of at least 256 × 256 pixels.

```bash
python edit.py \
  --image example/basket_dog/source.png \
  --source-prompt "a photo of a cat in a basket" \
  --target-prompt "a photo of a dog in a basket" \
  --task replacement --output outputs/my_edit.png
```

## Use existing weights offline

Pass a FLUX.1-dev directory with the following layout and a local directory for the safety classifier. The editor reads the native FLUX checkpoint.

```text
weights/FLUX.1-dev/
  flux1-dev.safetensors
  ae.safetensors
  text_encoder/
  text_encoder_2/
  tokenizer/
  tokenizer_2/
```

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python edit.py \
  --model-dir ./weights/FLUX.1-dev --safety-model ./weights/nsfw_image_detection \
  --device cuda:0 --example basket_dog
```

## Inference settings

- **Inversion.** 15 second-order midpoint steps, guidance 1. For replacements, take the source/target attention-output contrast in double-stream blocks 13–18 (zero-based) at inversion steps 6, 7 and 8 (one-based from the clean image). Normalize each response, average the three equally, normalize again, apply Gaussian smoothing (σ = 0.7) and Otsu, then dilate by two token-grid cells. Additions skip the source-object mask.
- **Editing.** 15 second-order midpoint steps, guidance 3. The first three steps blend source and current image K/V equally. Subsequent steps combine the evolving edit mask with the source mask and dilate the union by one cell. The last 18 single-stream blocks take current image K/V inside the region and source K/V outside it. The evolving response aggregates per-step maps with weights 1 through the current step.
- **Output.** The source latent uses the autoencoder posterior mean. The editor applies the FLUX invisible watermark and the image safety classifier before saving.

## Credits and license

The FLUX architecture, autoencoder and watermark implementation derive from Black Forest Labs. The editing implementation builds on Follow-Your-Shape. See the Apache 2.0 license for code and the model card for the separate FLUX.1-dev weight terms. [FLUX](https://github.com/black-forest-labs/flux) · [Follow-Your-Shape](https://github.com/mayuelala/FollowYourShape) · [Code license](LICENSE) · [Model terms](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md)

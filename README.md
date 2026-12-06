# PC-Edit

**Prompt-Contrastive Region Inference and Region-Guided Editing**

🎉 **PC-Edit has been accepted to AAAI 2027!**

PC-Edit uses FLUX.1-dev to replace or add objects without a user-drawn mask. Describe the scene before and after the edit.

[中文使用说明](README.zh-CN.md)

## Install

Use Python 3.10 on Linux with a BF16-capable NVIDIA GPU.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

To download the weights, request access to FLUX.1-dev and run `huggingface-cli login`. [Model page](https://huggingface.co/black-forest-labs/FLUX.1-dev)

## Examples

```bash
python edit.py --example basket_dog
python edit.py --example basket_dog snowy_pair snowy_trio rabbit_collar
```

Edited images are saved to `outputs/`. Use `--output-dir` to choose another directory.

| Example | Source | PC-Edit reference | Requested change |
|---|---|---|---|
| [basket_dog](example/basket_dog/edit.json) | <img src="example/basket_dog/source.png" width="145" alt="Cat in a basket"> | <img src="example/basket_dog/reference.png" width="145" alt="Dog in the basket"> | Replace the cat with a dog. |
| [snowy_pair](example/snowy_pair/edit.json) | <img src="example/snowy_pair/source.png" width="145" alt="Fox and goose on a path"> | <img src="example/snowy_pair/reference.png" width="145" alt="Dog and cat on the path"> | Replace the fox and goose with a dog and a cat. |
| [snowy_trio](example/snowy_trio/edit.json) | <img src="example/snowy_trio/source.png" width="145" alt="Fox, wolf and deer on a path"> | <img src="example/snowy_trio/reference.png" width="145" alt="Husky, polar bear and rabbit on the path"> | Replace all three animals. |
| [rabbit_collar](example/rabbit_collar/edit.json) | <img src="example/rabbit_collar/source.png" width="145" alt="Brown rabbit"> | <img src="example/rabbit_collar/reference.png" width="145" alt="Rabbit with a yellow collar"> | Add a yellow collar to the rabbit. |

## Edit your own image

Describe the scene before and after the edit, keeping unrelated wording consistent. Use `--task replacement` to replace an object or `--task addition` to add one.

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

## Credits and license

The FLUX architecture, autoencoder and watermark implementation derive from Black Forest Labs. The editing implementation builds on Follow-Your-Shape. See the Apache 2.0 license for code and the model card for the separate FLUX.1-dev weight terms. [FLUX](https://github.com/black-forest-labs/flux) · [Follow-Your-Shape](https://github.com/mayuelala/FollowYourShape) · [Code license](LICENSE) · [Model terms](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md)

## Citation

```bibtex
@article{zhang2026pc,
  title={PC-Edit: Prompt-Contrastive Region Inference and Region-Guided Editing},
  author={Zhang, Jian and Zhang, Zhijun},
  journal={arXiv preprint arXiv:2607.21318},
  year={2026}
}
```

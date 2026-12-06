# PC-Edit 使用方法

**Prompt-Contrastive Region Inference and Region-Guided Editing**

🎉 **PC-Edit 已被 AAAI 2027 接收！**

PC-Edit 使用 FLUX.1-dev，根据编辑前后的场景描述替换或增添物体，无需手绘掩码。[查看示例图](README.md#examples)

## 安装

使用 Linux、Python 3.10 和支持 BF16 的 NVIDIA GPU。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

如需下载权重，请先申请 FLUX.1-dev 访问权限，再运行 `huggingface-cli login`。[模型页](https://huggingface.co/black-forest-labs/FLUX.1-dev)

## 运行示例

```bash
python edit.py --example basket_dog snowy_pair snowy_trio rabbit_collar
```

要单独运行一个示例，可使用 `python edit.py --example snowy_trio`。结果保存在 `outputs/`，可用 `--output-dir` 更改输出目录。

## 编辑自己的图片

用两句提示词描述编辑前后的场景，尽量保持无关部分的措辞一致。替换物体用 `--task replacement`，增添物体用 `--task addition`。

```bash
python edit.py \
  --image example/rabbit_collar/source.png \
  --source-prompt "a brown rabbit standing on a plain background" \
  --target-prompt "a brown rabbit standing on a plain background, with a yellow collar around the neck" \
  --task addition --output outputs/my_rabbit.png
```

## 使用本地权重

将原生 FLUX.1-dev 权重目录和安全分类器目录传入命令。FLUX 目录内需要 `flux1-dev.safetensors`、`ae.safetensors` 和四个子目录 `text_encoder/`、`text_encoder_2/`、`tokenizer/`、`tokenizer_2/`。以下相对路径可以替换为自己的目录。[安全分类器](https://huggingface.co/Falconsai/nsfw_image_detection)

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python edit.py \
  --model-dir ./weights/FLUX.1-dev --safety-model ./weights/nsfw_image_detection \
  --device cuda:0 --example basket_dog
```

## 引用

```bibtex
@article{zhang2026pc,
  title={PC-Edit: Prompt-Contrastive Region Inference and Region-Guided Editing},
  author={Zhang, Jian and Zhang, Zhijun},
  journal={arXiv preprint arXiv:2607.21318},
  year={2026}
}
```

# PC-Edit 使用方法

输入一张原图、原场景提示词和目标场景提示词，即可进行物体替换或增添。替换时，源码只在反演的第 **6、7、8 步**提取源物体响应图，等权平均后做 Otsu。整个反演仍走 15 步，随后编辑走 15 步。示例和参考结果均为 1024 × 1024。[示例图与完整配置](README.md)

## 安装

在 Linux 下进入含有 `edit.py` 的代码目录，使用 Python 3.10 和支持 BF16 的 NVIDIA GPU。参考配置是单张 A800 80 GB。1024 × 1024 输入的源 K/V 缓存约占 **25.31 GiB 系统内存**，加载权重还需要额外内存。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

首次联网运行前，在模型页申请 FLUX.1-dev 访问权限，再运行 `huggingface-cli login` 登录有权限的账号。程序会下载所需权重并使用本机 Hugging Face 缓存。[模型页](https://huggingface.co/black-forest-labs/FLUX.1-dev)

## 复现四个示例

```bash
python edit.py --example basket_dog snowy_pair snowy_trio rabbit_collar
```

四例依次是篮中猫换狗、雪地双对象替换、雪地三对象替换和给兔子加黄项圈。单独复现一张可运行 `python edit.py --example snowy_trio`。输出在 `outputs/` 下。程序会逐张与 `example/<名称>/reference.png` 比较，输出 `Reference RGB pixels: identical` 表示每个 RGB 像素都一致。更换 GPU 或软件版本后可能出现数值差异。

每个示例目录下的 `source.png` 是原图，`edit.json` 是本例实际使用的原提示词、目标提示词和任务类型。前三张参考图来自第 6、7、8 步版的替换实验，兔子项圈参考图来自增添实验。

## 编辑自己的图片

用两个完整场景描述表达编辑前后的区别，尽量保留背景等无关措辞。替换用 `--task replacement`，增添用 `--task addition`。下面的命令可直接运行，将图片路径和两句描述换成自己的即可。

```bash
python edit.py \
  --image example/rabbit_collar/source.png \
  --source-prompt "a brown rabbit standing on a plain background" \
  --target-prompt "a brown rabbit standing on a plain background, with a yellow collar around the neck" \
  --task addition --output outputs/my_rabbit.png
```

程序按图片原分辨率处理。宽高不是 16 的倍数时，会从右侧和底部裁去不足 16 像素的余量。裁剪后图片面积至少应为 65,536 像素。

## 使用本地权重

将原生 FLUX.1-dev 权重目录和安全分类器目录传入命令。FLUX 目录内需要 `flux1-dev.safetensors`、`ae.safetensors` 和四个子目录 `text_encoder/`、`text_encoder_2/`、`tokenizer/`、`tokenizer_2/`。以下相对路径可以替换为自己的目录。[安全分类器](https://huggingface.co/Falconsai/nsfw_image_detection)

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python edit.py \
  --model-dir ./weights/FLUX.1-dev --safety-model ./weights/nsfw_image_detection \
  --device cuda:0 --example basket_dog
```

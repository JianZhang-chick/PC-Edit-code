# PC-Edit: Prompt-Contrastive Region Discovery and Region-Guided Editing

<p align="center">
  <a href="https://jianzhang-chick.github.io/PC-Edit/"><strong>Project Page</strong></a>
  ·
  <strong>Paper coming soon</strong>
</p>

PC-Edit is a training-free and mask-free framework for text-guided image
editing with MM-DiT backbones. It discovers edit regions by contrasting
image-token attention outputs under source and target prompts at the same
latent state and timestep.

During inversion, PC-Edit identifies the source-erasure region. During
denoising, it tracks the target-emergence region and injects cached source K/V
features outside their union, enabling object addition and replacement while
preserving unrelated content.

## Pipeline

<p align="center">
  <img src="docs/assets/pipeline.jpg" alt="PC-Edit pipeline" width="100%">
</p>

PC-Edit consists of three main components:

1. Cache source K/V features and estimate the source-erasure mask during
   inversion. Addition tasks set this mask to zero.
2. Dynamically estimate the target-emergence mask during denoising.
3. Keep features target-driven inside the discovered region and inject source
   K/V features outside it within the same sampling step.

## Installation

Python 3.10 or 3.11 and a CUDA-capable NVIDIA GPU are required. The provided
examples run at 1024 × 1024 and are memory intensive.

```bash
git clone https://github.com/JianZhang-chick/PC-Edit.git
cd PC-Edit

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch wheel appropriate for your system first if the
default PyPI wheel is unsuitable.

## Model preparation

Accept the model license and download a complete
`black-forest-labs/FLUX.1-dev` directory. The expected layout is:

```text
FLUX.1-dev/
├── flux1-dev.safetensors
├── ae.safetensors
├── text_encoder/
├── text_encoder_2/
├── tokenizer/
└── tokenizer_2/
```

The `Falconsai/nsfw_image_detection` safety model is downloaded by
Transformers on first use. For offline inference, cache it beforehand or set
`NSFW_MODEL` to its local directory.

## Run

Set the FLUX model path and launch either example:

```bash
export FLUX_MODEL_DIR=/absolute/path/to/FLUX.1-dev

# Addition example: case tra06
bash run_add.sh

# Replacement example: case 23, with source-erasure modeling
bash run_rep.sh
```

To select another Python executable:

```bash
PYTHON_BIN=/path/to/python \
FLUX_MODEL_DIR=/path/to/FLUX.1-dev \
bash run_add.sh
```

The scripts contain the source image path, source prompt, target prompt, output
path, and all inference parameters. They can be copied and edited to run custom
cases.

Outputs are written to:

```text
outputs/add_tra06/
outputs/replace_23/
```

Each output directory contains the edited image, cached features, and region
visualizations.

## Acknowledgements

This implementation builds on the FLUX reference implementation and the
Follow-Your-Shape / RF-Solver editing codebase.

## License

The code is released under the [Apache License 2.0](LICENSE). FLUX.1-dev model
weights are not distributed here and remain subject to their own model license.

# PC-Edit: Prompt-Contrastive Region Discovery and Region-Guided Editing

<p align="center">
  <a href="https://jianzhang-chick.github.io/PC-Edit/"><strong>Project Page</strong></a>
  ·
  <strong>Paper coming soon</strong>
  ·
  <a href="#quick-start"><strong>Quick Start</strong></a>
</p>

<p align="center">
  <strong>Training-free · Mask-free · FLUX.1-dev · Addition & Replacement</strong>
</p>

PC-Edit is a training-free framework for text-guided editing with MM-DiT
backbones. It discovers edit regions automatically by contrasting image-token
attention outputs under source and target prompts at the same latent state and
timestep. During inversion it identifies the source-erasure footprint; during
denoising it tracks the target-emergence region. Their union guides same-step
source K/V injection, allowing complete edits while preserving unrelated
content.

> **Release status:** this repository contains the minimal standalone inference
> path and two reproducible examples. The accompanying manuscript is currently
> anonymized and is not distributed in this repository; the paper, author
> details, and a formal citation entry will be added after de-anonymization.

<p align="center">
  <img src="docs/assets/edit-regions.jpg" alt="PC-Edit supports automatic region discovery for single- and multi-object addition and replacement" width="100%">
</p>

## Highlights

- **Prompt-contrastive localization.** Reads semantic differences from
  image-token attention outputs, close to where text-conditioned information is
  delivered to image tokens.
- **Source erasure + target emergence.** Separately models the disappearing
  source footprint and the evolving target footprint instead of forcing both
  into one static region.
- **Same-step preservation.** Estimates the current region in preceding blocks
  and immediately injects cached source K/V features outside it in subsequent
  blocks.
- **No user-provided mask.** Supports single- and multi-object addition and
  replacement from only an image and source/target prompts.
- **Strong empirical performance.** On EditRegion-Bench and PIE-Bench, PC-Edit
  achieves the best editing-quality/background-preservation balance among
  compared methods without user-specified edit regions.

## Method

<p align="center">
  <img src="docs/assets/pipeline.jpg" alt="PC-Edit pipeline" width="100%">
</p>

PC-Edit has two coupled phases:

1. **Source inversion.** Invert the source image, cache source K/V features,
   and estimate the source-erasure mask `M_src` for replacement tasks.
2. **Target denoising.** Dynamically estimate the target-emergence mask `M_t`,
   form `R_t = M_src ∪ M_t`, and preserve unrelated content by injecting source
   K/V outside `R_t` within the same sampling step.

Addition does not require erasing an existing object, so `M_src = 0`.

## Results at a glance

The table below reports the main paper results. `†` marks methods that receive a
ground-truth edit region; PC-Edit does not.

| Method | EditRegion AS ↑ | EditRegion PSNR ↑ | EditRegion LPIPS ×10³ ↓ | EditRegion CLIP ↑ | EditRegion ESER ↑ | PIE AS ↑ | PIE PSNR ↑ | PIE LPIPS ×10³ ↓ | PIE CLIP ↑ | PIE ESER ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FYS | 6.59 | 25.77 | 65.53 | 28.22 | 73.39 | 6.53 | 24.62 | 116.90 | 25.74 | 60.00 |
| FLUX.1-Fill† | 6.47 | 35.43 | 6.18 | 28.30 | 81.68 | 6.20 | 36.58 | 11.65 | 25.46 | 66.25 |
| KV-Edit† | 6.52 | 37.47 | 3.97 | 27.41 | 65.32 | 6.38 | 36.22 | 8.54 | 24.42 | 50.00 |
| **PC-Edit** | **6.62** | **34.37** | **16.40** | **28.44** | **82.44** | **6.58** | **29.71** | **38.92** | **26.42** | **85.00** |

## Repository layout

```text
PC-Edit/
├── edit.py                    # main inversion/editing entry point
├── bfl_port_helpers.py        # region discovery and mask utilities
├── flux/                      # minimal FLUX/MM-DiT runtime
├── add_tra06.png              # addition example
├── replace_23.png             # replacement example
├── run_add.sh                 # addition configuration
├── run_rep.sh                 # replacement configuration (+ M_src)
├── requirements.txt
└── docs/                      # GitHub Pages project site and paper assets
```

## Quick start

### 1. Create the environment

Python 3.10 or 3.11 and a CUDA-capable NVIDIA GPU are required. The paper
configuration runs at 1024 × 1024 and is memory intensive.

```bash
git clone https://github.com/JianZhang-chick/PC-Edit.git
cd PC-Edit

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch wheel appropriate for your system before the
remaining requirements if the default PyPI wheel is unsuitable.

### 2. Prepare FLUX.1-dev

Accept the model license and download a complete
`black-forest-labs/FLUX.1-dev` directory. PC-Edit expects the standard layout:

```text
FLUX.1-dev/
├── flux1-dev.safetensors
├── ae.safetensors
├── text_encoder/
├── text_encoder_2/
├── tokenizer/
└── tokenizer_2/
```

The small `Falconsai/nsfw_image_detection` safety model is downloaded by
Transformers on first use. For offline inference, cache it first or set
`NSFW_MODEL` to a local directory.

### 3. Run the examples

```bash
export FLUX_MODEL_DIR=/absolute/path/to/FLUX.1-dev

# Addition: case tra06
bash run_add.sh

# Replacement: case 23, with source-erasure modeling
bash run_rep.sh
```

To choose a specific interpreter:

```bash
PYTHON_BIN=/path/to/python \
FLUX_MODEL_DIR=/path/to/FLUX.1-dev \
bash run_add.sh
```

Outputs, masks, and visualizations are written to `outputs/add_tra06/` and
`outputs/replace_23/`.

## Example prompts

| Task | Source prompt | Target prompt |
|---|---|---|
| Addition (`tra06`) | three teddy bears sitting in a row | three teddy bears sitting in a row, the left bear with a bow tie, the middle bear with a scarf, and the right bear with a hat band |
| Replacement (`23`) | a fox, a wolf, and a deer standing on a snowy path | a husky, a polar bear, and a rabbit standing on a snowy path |

## Citation

The manuscript is currently anonymized. A BibTeX entry will be provided after
de-anonymization.

## Acknowledgements

This release builds on the FLUX reference implementation and the
Follow-Your-Shape / RF-Solver editing codebase. We thank the authors of those
projects for releasing their work.

## License

The code is released under the [Apache License 2.0](LICENSE). FLUX.1-dev model
weights are not distributed here and remain subject to their own model license.

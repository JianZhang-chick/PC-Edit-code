#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_DIR="${FLUX_MODEL_DIR:-${ROOT_DIR}/models/FLUX.1-dev}"

required_files=(
  "flux1-dev.safetensors"
  "ae.safetensors"
  "text_encoder/config.json"
  "text_encoder/model.safetensors"
  "text_encoder_2/config.json"
  "text_encoder_2/model.safetensors.index.json"
  "text_encoder_2/model-00001-of-00002.safetensors"
  "text_encoder_2/model-00002-of-00002.safetensors"
  "tokenizer/tokenizer_config.json"
  "tokenizer/vocab.json"
  "tokenizer/merges.txt"
  "tokenizer_2/tokenizer_config.json"
  "tokenizer_2/spiece.model"
)
for relative_path in "${required_files[@]}"; do
  if [[ ! -f "${MODEL_DIR}/${relative_path}" ]]; then
    echo "Missing model file: ${MODEL_DIR}/${relative_path}" >&2
    echo "Set FLUX_MODEL_DIR to a complete FLUX.1-dev directory." >&2
    exit 1
  fi
done

export FLUX_DEV="${FLUX_DEV:-${MODEL_DIR}/flux1-dev.safetensors}"
export AE="${AE:-${MODEL_DIR}/ae.safetensors}"
export T5_LOCAL="${T5_LOCAL:-${MODEL_DIR}/text_encoder_2}"
export T5_TOKENIZER_LOCAL="${T5_TOKENIZER_LOCAL:-${MODEL_DIR}/tokenizer_2}"
export CLIP_LOCAL="${CLIP_LOCAL:-${MODEL_DIR}/text_encoder}"
export CLIP_TOKENIZER_LOCAL="${CLIP_TOKENIZER_LOCAL:-${MODEL_DIR}/tokenizer}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT_DIR}/outputs/.mplconfig}"
mkdir -p "${MPLCONFIGDIR}"

cd "${ROOT_DIR}"
"${PYTHON_BIN}" edit.py \
  --name flux-dev \
  --source_img_dir "${ROOT_DIR}/replace_23.png" \
  --source_prompt "a fox, a wolf, and a deer standing on a snowy path" \
  --target_prompt "a husky, a polar bear, and a rabbit standing on a snowy path" \
  --feature_path "${ROOT_DIR}/outputs/replace_23/feat" \
  --vis_path "${ROOT_DIR}/outputs/replace_23/vis" \
  --output_dir "${ROOT_DIR}/outputs/replace_23/img" \
  --int_form1 --num_steps 15 --front 3 --kv_beta_front 0.5 \
  --guidance 3 --controlnet_type none \
  --attn_mask --den_stop 15 --attn_dilate 0 --attn_binarize otsu \
  --soft_boundary --soft_band 1 \
  --kv_beta 1 --inject_v 1 --inject_k 1 --kv_last_n 18 --dense_dyn \
  --vmix --vmix_start 0 --vmix_w 1.0 --vmix_bg_pull off \
  --vmix_amp_src denoise \
  --use_msrc --msrc_stop 15 --msrc_dilate 2 --msrc_binarize otsu

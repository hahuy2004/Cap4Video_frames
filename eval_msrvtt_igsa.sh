#!/usr/bin/env bash
set -euo pipefail

# Run from the Cap4Video repository root. Override these paths for your machine.
DATA_PATH="${DATA_PATH:-datasets/MSRVTT}"
VIDEO_CKPT="${VIDEO_CKPT:-ckpts/MSRVTT/video/pytorch_best_model}"
# For older runs without a titles best file, add --select_best_titles once.
TITLES_CKPT="${TITLES_CKPT:-ckpts/MSRVTT/titles/pytorch_best_model}"
AUG_JSON_PATH="${AUG_JSON_PATH-/content/CLIPKG4Vid_Mamba/datasets/MSRVTT/msrvtt_data/MSRVTT_query_augmentation_haveKG_k_6_captions.json}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/msrvtt_igsa_k6}"

augmentation=()
if [[ -n "${AUG_JSON_PATH}" ]]; then
  augmentation=(--aug_json_path "${AUG_JSON_PATH}" --fqs_k 6 --aggregation_strategy 1)
fi

python eval_retrieval.py \
  --do_eval \
  --datatype msrvtt \
  --val_csv "${DATA_PATH}/msrvtt_data/MSRVTT_JSFUSION_test_titles.json" \
  --features_path "${DATA_PATH}/video_extract_frames_30fps" \
  --video_model "${VIDEO_CKPT}" \
  --titles_model "${TITLES_CKPT}" \
  --checkpoint_config auto \
  --output_dir "${OUTPUT_DIR}" \
  --pretrained_clip_name ViT-B/32 \
  --max_words 32 --max_frames 12 --batch_size_val 16 \
  --num_thread_reader 2 --slice_framepos 2 \
  --loose_type --linear_patch 2d \
  --sim_header seqTransf --interaction wti \
  --titles_sim_header meanP --titles_interaction dp \
  --text_pool_type transf_avg \
  "${augmentation[@]}" "$@"

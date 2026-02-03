#!/bin/bash

set -e

# Enter the path to your dataset
DATASET=$1
RESULT_DIR="csp_seg/${DATASET}"
GPU_ID=$2

# 默认使用 GPU0，如果未提供 GPU 参数
GPU_ID=${GPU_ID:-0}

# 指定显卡
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU_ID

echo ">>> Using GPU: $GPU_ID"
echo ">>> Dataset: $DATASET"

python saliency_maps/generate_saliency_maps_1.py \
--input-path ${DATASET}/test_images \
--gt-path ${DATASET}/test_masks \
--output-path "saliency_map_outputs/${RESULT_DIR}/test_masks" \
--neg_output-path "saliency_map_outputs/${RESULT_DIR}/neg_masks" \
--overlay_output-path "saliency_map_outputs/${RESULT_DIR}/overlay_masks" \
--model-name BiomedCLIP \
--finetuned \
--json-path saliency_maps/text_prompts/breast_tumors_testing.json \
--reproduce \
--vvar 1.0 \
--vbeta 1.0 \
--vlayer 9 \
--seed 12 \
--cf-json saliency_maps/text_prompts/counterfactual_pool.json \
--cf-key breast_ultrasound_tumor_neg \
--lambda-sched auto

python postprocessing/postprocess_saliency_maps.py \
--input-path ${DATASET}/test_images \
--output-path "coarse_outputs/${RESULT_DIR}/test_masks" \
--sal-path "saliency_map_outputs/${RESULT_DIR}/test_masks" \
--postprocess kmeans \
--filter

python segment-anything/prompt_sam.py \
--input ${DATASET}/test_images \
--mask-input "coarse_outputs/${RESULT_DIR}/test_masks" \
--output "sam_outputs/${RESULT_DIR}/test_masks" \
--model-type vit_h \
--checkpoint segment-anything/sam_checkpoints/sam_vit_h_4b8939.pth \
--prompts boxes

python evaluation/eval.py \
--gt_path ${DATASET}/test_masks \
--seg_path "sam_outputs/${RESULT_DIR}/test_masks"

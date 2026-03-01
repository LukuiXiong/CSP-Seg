#!/bin/bash

set -e

# Enter the path to your dataset
DATASET=$1
GPU_ID=$2

# 默认使用 GPU1，如果未提供 GPU 参数
GPU_ID=${GPU_ID:-1}

# 指定显卡
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU_ID

echo ">>> Using GPU: $GPU_ID"
echo ">>> Dataset: $DATASET"

generate_saliency_maps() {
    # Use the same flag for the generator and all downstream output paths.
    RESULT_DIR="csp_seg/${DATASET}/symmetry_off"
    for arg in "$@"; do
        if [ "$arg" = "--symmetry_on" ]; then
            RESULT_DIR="csp_seg/${DATASET}/symmetry_on"
            break
        fi
    done
    echo ">>> Result directory: $RESULT_DIR"
    python saliency_maps/generate_saliency_maps_1.py "$@" \
        --output-path "saliency_map_outputs/${RESULT_DIR}/test_masks" \
        --neg_output-path "saliency_map_outputs/${RESULT_DIR}/neg_masks" \
        --overlay_output-path "saliency_map_outputs/${RESULT_DIR}/overlay_masks"
}

generate_saliency_maps \
--input-path ${DATASET}/test_images \
--gt-path ${DATASET}/test_masks \
--model-name BiomedCLIP \
--finetuned \
--json-path saliency_maps/text_prompts/kidneys_testing.json \
--reproduce \
--vbeta 2.5 \
--vvar 0.1 \
--vlayer 9 \
--seed 12 \
--cf-json saliency_maps/text_prompts/counterfactual_pool.json \
--cf-key kidney_abnormal_neg \
--lambda-sched auto \
--symmetry_on

python postprocessing/postprocess_saliency_maps.py \
--input-path ${DATASET}/test_images \
--output-path "coarse_outputs/${RESULT_DIR}/test_masks" \
--sal-path "saliency_map_outputs/${RESULT_DIR}/test_masks" \
--postprocess kmeans \
--filter \
--num-contours 2

python segment-anything/prompt_sam.py \
--input ${DATASET}/test_images \
--mask-input "coarse_outputs/${RESULT_DIR}/test_masks/" \
--output "sam_outputs/${RESULT_DIR}/test_masks" \
--model-type vit_h \
--checkpoint segment-anything/sam_checkpoints/sam_vit_h_4b8939.pth \
--prompts boxes \
--multicontour

python evaluation/eval.py \
--gt_path ${DATASET}/test_masks \
--seg_path "sam_outputs/${RESULT_DIR}/test_masks"

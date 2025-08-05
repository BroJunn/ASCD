#!/bin/bash

MODEL_PATH="liuhaotian/llava-v1.5-7b"
MODEL_NAME="llava_v1.5_7b-debug"

# MODEL_PATH="liuhaotian/llava-v1.6-mistral-7b"
# MODEL_NAME="llava_v1.6_mistral_7b-debug"

# MODEL_PATH="tinyllava/TinyLLaVA-Phi-2-SigLIP-3.1B"
# MODEL_NAME="tinyllava_phi2-debug"

# MODEL_PATH="liuhaotian/llava-v1.5-13b"
# MODEL_NAME="llava_v1.5_13b-debug"

EVAL_DIR="/leonardo_scratch/fast/EUHPC_A06_060/YUJUN/data/llava_dataset"

python -m experiments_v3.eval.model_vqa_chair \
    --model-path $MODEL_PATH \
    --annotation-folder $EVAL_DIR/CHAIR/annotations \
    --image-folder $EVAL_DIR/CHAIR/val2014 \
    --answers-file $EVAL_DIR/CHAIR/answers/$MODEL_NAME.jsonl \
    --conv-mode llava_v1 \
    --max_new_tokens 64 \
    --sample_seed 42 \
    --sample_num 500 \
    --contrastive_layer_ids all \
    --direct_steer_config "experiments_v3/assets/example/direct_steer_config.yaml" \
    --contrastive_config "experiments_v3/assets/example/contrastive_config.yaml" \
    --contrastive_decoding_config "experiments_v3/assets/example/contrastive_decoding.yaml" \
    --greedy_decoding


# greedy_decoding
# nucleus_sampling
# beam_search

python -m experiments_v3.eval.chair_utils \
    --cap_file $EVAL_DIR/CHAIR/answers/$MODEL_NAME.jsonl \
    --image_id_key image_id --caption_key caption \
    --coco_path $EVAL_DIR/CHAIR/annotations \
    --save_path temp_outputs/$MODEL_NAME.json
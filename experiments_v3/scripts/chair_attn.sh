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
SAVE_DATA_DIR="/leonardo_scratch/large/userexternal/ywang005/llava_logs_temp/max_new_tokens_64-seed_42"

python -m experiments_v3.eval.model_vqa_chair_attn \
    --model-path $MODEL_PATH \
    --annotation-folder $EVAL_DIR/CHAIR/annotations \
    --image-folder $EVAL_DIR/CHAIR/val2014 \
    --answers-file $EVAL_DIR/CHAIR/answers/$MODEL_NAME.jsonl \
    --conv-mode llava_v1 \
    --max_new_tokens 64 \
    --sample_seed 42 \
    --sample_num 500 \
    --direct_steer_config "experiments_v3/assets/orig/direct_steer_config.yaml" \
    --contrastive_config "experiments_v3/assets/orig/contrastive_config.yaml" \
    --contrastive_decoding_config "experiments_v3/assets/orig/contrastive_decoding.yaml" \
    --greedy_decoding \
    --save_data_dir $SAVE_DATA_DIR

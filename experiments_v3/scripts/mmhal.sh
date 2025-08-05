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

python -m experiments_v3.eval.run_mmhal \
    --model-path $MODEL_PATH \
    --response_template $EVAL_DIR/mmhal-bench/response_template.json \
    --image-folder $EVAL_DIR/mmhal-bench/images \
    --answers-file $EVAL_DIR/mmhal-bench/answers/$MODEL_NAME.jsonl \
    --conv-mode llava_v1 \
    --max_new_tokens 512 \
    --contrastive_attn_type "hall_attn_v1" \
    --contrastive_layer_ids all \
    --direct_steer_config "experiments_v3/assets/example/direct_steer_config.yaml" \
    --contrastive_config "experiments_v3/assets/example/contrastive_config.yaml" \
    --contrastive_decoding_config "experiments_v3/assets/example/contrastive_decoding.yaml" \
    --greedy_decoding

python -m experiments_v3.eval.eval_mmhal \
    --response $EVAL_DIR/mmhal-bench/answers/$MODEL_NAME.jsonl \
    --api-key  \
    --gpt-model gpt-4o-mini \
    --evaluation $EVAL_DIR/mmhal-bench/results/$MODEL_NAME.json



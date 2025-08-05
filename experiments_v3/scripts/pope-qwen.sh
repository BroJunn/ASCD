#!/bin/bash

MODEL_PATH="Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_NAME="qwen_2_5_vl_7b_instruct-debug"

EVAL_DIR="/leonardo_scratch/fast/EUHPC_A06_060/YUJUN/data/llava_dataset"


python -m experiments_v3.eval.model_vqa_loader_qwen \
    --model-path $MODEL_PATH \
    --question-file $EVAL_DIR/pope/llava_pope_test.jsonl \
    --image-folder $EVAL_DIR/pope/val2014 \
    --answers-file $EVAL_DIR/pope/answers/$MODEL_NAME.jsonl \
    --conv-mode llava_v1 \
    --max_new_tokens 64 \
    --contrastive_layer_ids all \
    --direct_steer_config "experiments_v3/assets/example/direct_steer_config.yaml" \
    --contrastive_config "experiments_v3/assets/example/contrastive_config.yaml" \
    --contrastive_decoding_config "experiments_v3/assets/example/contrastive_decoding.yaml" \
    --greedy_decoding

# greedy_decoding
# nucleus_sampling
# beam_search

python experiments/eval/eval_pope.py \
    --annotation-dir $EVAL_DIR/pope/coco \
    --question-file $EVAL_DIR/pope/llava_pope_test.jsonl \
    --result-file $EVAL_DIR/pope/answers/$MODEL_NAME.jsonl

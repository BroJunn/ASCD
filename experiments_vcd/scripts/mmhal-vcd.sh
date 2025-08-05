#!/bin/bash

MODEL_PATH="liuhaotian/llava-v1.5-7b"
MODEL_NAME="llava_v1.5_7b-vcd-debug"

# MODEL_PATH="liuhaotian/llava-v1.6-mistral-7b"
# MODEL_NAME="llava_v1.6_mistral_7b-vcd-debug"

# MODEL_PATH="tinyllava/TinyLLaVA-Phi-2-SigLIP-3.1B"
# MODEL_NAME="tinyllava_phi2-vcd-debug"

# MODEL_PATH="liuhaotian/llava-v1.5-13b"
# MODEL_NAME="llava_v1.5_13b-vcd-debug"

EVAL_DIR="/leonardo_scratch/fast/EUHPC_A06_060/YUJUN/data/llava_dataset"

python -m experiments_vcd.eval.run_mmhal_vcd \
    --model-path $MODEL_PATH \
    --response_template $EVAL_DIR/mmhal-bench/response_template.json \
    --image-folder $EVAL_DIR/mmhal-bench/images \
    --answers-file $EVAL_DIR/mmhal-bench/answers/$MODEL_NAME.jsonl \
    --conv-mode llava_v1 \
    --max_new_tokens 512 \
    --vcd_config "experiments_vcd/assets/vcd_config.yaml" \
    --greedy_decoding

python -m experiments_v3.eval.eval_mmhal \
    --response $EVAL_DIR/mmhal-bench/answers/$MODEL_NAME.jsonl \
    --api-key  \
    --gpt-model gpt-4o-mini \
    --evaluation $EVAL_DIR/mmhal-bench/results/$MODEL_NAME.json



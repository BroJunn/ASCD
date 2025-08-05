#!/bin/bash

MODEL_PATH="liuhaotian/llava-v1.5-7b"
MODEL_NAME="llava_v1.5_7b-icd-debug"

# MODEL_PATH="liuhaotian/llava-v1.6-mistral-7b"
# MODEL_NAME="llava_v1.6_mistral_7b-icd-debug"

# MODEL_PATH="tinyllava/TinyLLaVA-Phi-2-SigLIP-3.1B"
# MODEL_NAME="tinyllava_phi2-icd-debug"

# MODEL_PATH="liuhaotian/llava-v1.5-13b"
# MODEL_NAME="llava_v1.5_13b-icd-debug"

EVAL_DIR="/leonardo_scratch/fast/EUHPC_A06_060/YUJUN/data/llava_dataset"

python -m experiments_icd.eval.model_vqa_sqa_icd \
    --model-path $MODEL_PATH \
    --question-file $EVAL_DIR/scienceqa/llava_test_CQM-A.json \
    --image-folder $EVAL_DIR/scienceqa/images/test \
    --answers-file $EVAL_DIR/scienceqa/answers/$MODEL_NAME.jsonl \
    --conv-mode llava_v1 \
    --max_new_tokens 512 \
    --single-pred-prompt \
    --icd_config "experiments_icd/assets/icd_config.yaml" \
    --greedy_decoding


# greedy_decoding
# nucleus_sampling
# beam_search

python -m experiments_v3.eval.eval_science_qa \
    --base-dir $EVAL_DIR/scienceqa \
    --result-file $EVAL_DIR/scienceqa/answers/$MODEL_NAME.jsonl \
    --output-file $EVAL_DIR/scienceqa/answers/"$MODEL_NAME"_output.jsonl \
    --output-result $EVAL_DIR/scienceqa/answers/"$MODEL_NAME"_result.json
#!/bin/bash

# MODEL_PATH="liuhaotian/llava-v1.5-7b"
# MODEL_NAME="llava_v1.5_7b-debug"

# MODEL_PATH="liuhaotian/llava-v1.6-mistral-7b"
# MODEL_NAME="llava_v1.6_mistral_7b-debug"

# MODEL_PATH="tinyllava/TinyLLaVA-Phi-2-SigLIP-3.1B"
# MODEL_NAME="tinyllava_phi2-debug"

MODEL_PATH="liuhaotian/llava-v1.5-13b"
MODEL_NAME="llava_v1.5_13b-debug"

EVAL_DIR="/leonardo_scratch/fast/EUHPC_A06_060/YUJUN/data/llava_dataset"

python -m experiments_v3.eval.model_vqa_mmvet \
    --model-path $MODEL_PATH \
    --question-file $EVAL_DIR/mm-vet/llava-mm-vet.jsonl \
    --image-folder $EVAL_DIR/mm-vet/images \
    --answers-file $EVAL_DIR/mm-vet/answers/$MODEL_NAME.jsonl \
    --conv-mode llava_v1 \
    --max_new_tokens 512 \
    --contrastive_layer_ids all \
    --direct_steer_config "experiments_v3/assets/example/direct_steer_config.yaml" \
    --contrastive_config "experiments_v3/assets/example/contrastive_config.yaml" \
    --contrastive_decoding_config "experiments_v3/assets/example/contrastive_decoding.yaml" \
    --greedy_decoding


# greedy_decoding
# nucleus_sampling
# beam_search


mkdir -p $EVAL_DIR/mm-vet/results

python -m experiments_v3.eval.convert_mmvet_for_eval \
    --src $EVAL_DIR/mm-vet/answers/$MODEL_NAME.jsonl \
    --dst $EVAL_DIR/mm-vet/results/$MODEL_NAME.json

mkdir -p $EVAL_DIR/mm-vet/online_eval_results
python experiments_v3/eval/mmvet_online_eval.py $EVAL_DIR/mm-vet/results/$MODEL_NAME.json $EVAL_DIR/mm-vet/online_eval_results
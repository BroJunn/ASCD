#!/bin/bash

SAVE_DATA_DIR="/leonardo_scratch/large/userexternal/ywang005/llava_logs/qwen-max_new_tokens_64-seed_42"
TOPK_ACCUM=64
PT2SAVE="hallucination-heads-score-map-top64-qwen-1.pt"
VIS2SAVE="temp_topk_text_chair_64_select_top64-qwen-1"

python -m experiments_v3.eval.analyse_attn \
    --attn_data_dir $SAVE_DATA_DIR \
    --topk_accum $TOPK_ACCUM \
    --pt2save $PT2SAVE \
    --vis2save $VIS2SAVE
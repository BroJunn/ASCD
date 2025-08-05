import argparse
from argparse import Namespace
import torch
import os
import json
from tqdm import tqdm

import math

import transformers
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info

from ascd_utils_v3_qwen.ascd_utils_v3 import *
from ascd_utils_v3_qwen.contrastive_sample import _sample

def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def eval_model(args):
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype="auto", device_map="auto", attn_implementation="eager"
    )
    processor = AutoProcessor.from_pretrained(args.model_path)
    model2modify = model.model

    replace_denoise_attn(model2modify,
                         contrastive_attn_type=args.contrastive_attn_type,
                         contrastive_layer_ids=args.contrastive_layer_ids,
                         yaml_configs=(args.direct_steer_config, args.contrastive_config))
    
    transformers.generation.utils.GenerationMixin._sample = _sample
    transformers.generation.utils.GenerationMixin.cd_config = args.contrastive_decoding_config

    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")

    model.to(device='cuda')


    if args.greedy_decoding:
        num_beams = 1
        do_sampling = False
        top_p = None
        temperature = 0.0
    elif args.nucleus_sampling:
        num_beams = 1
        do_sampling = True
        top_p=args.top_p
        assert args.top_p < 1.0, "You are using nucleus sampling, but the top-p is not smaller than 1.0!"
        temperature = args.temperature
    elif args.beam_search:
        num_beams = args.num_beams
        assert args.num_beams > 1, "You are using beam search for decoding, but the number of beam is set to 1."
        do_sampling = False
        top_p = None
        temperature = 0.0
    else:
        raise ValueError("Select one decoding method from greedy_decoding, nucleus_sampling and beam_search!")
        

    for line in tqdm(questions):
        idx = line["question_id"]
        qs = line["text"]
        image_file = line["image"]

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": f"{os.path.join(args.image_folder, image_file)}",
                    },
                    {"type": "text", "text": f"{qs}"},
                ],
            }
        ]
        
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cuda")
        
        mask = inputs['input_ids'] == 151655
        counts = mask.sum(dim=1)
        first_positions = torch.argmax(mask.int(), dim=1)
        sys_len = first_positions[0].item()
        img_len = counts[0].item()
        
        set_self_denoise_attn_attr(model2modify, args.contrastive_attn_type, {"sys_len": sys_len,
                                                                              "img_len": img_len})
        
        generated_ids = model.generate(**inputs,
                                        use_cache=False,
                                        max_new_tokens=128,
                                        num_beams=num_beams,
                                        do_sample=do_sampling,
                                        top_p=top_p,
                                        temperature=temperature,)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        ans_id = shortuuid.uuid()
        ans_file.write(json.dumps({"question_id": idx,
                                   "prompt": line["text"],
                                   "text": output_text[0],
                                   "answer_id": ans_id,
                                   "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
                                   "metadata": {}}) + "\n")
        # ans_file.flush()
    ans_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)

    parser.add_argument("--max_new_tokens", type=int, default=128)

    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--num_beams", type=int, default=5)
    parser.add_argument("--greedy_decoding", action='store_true', default=False)
    parser.add_argument("--nucleus_sampling", action='store_true', default=False)
    parser.add_argument("--beam_search", action='store_true', default=False)

    parser.add_argument("--contrastive_attn_type", type=str, default="hall_attn_v1")
    parser.add_argument("--contrastive_layer_ids", type=str, default="all")

    parser.add_argument("--direct_steer_config", type=str, default='experiments_v3/assets/direct_steer_config.yaml')
    parser.add_argument("--contrastive_config", type=str, default='experiments_v3/assets/contrastive_config.yaml')
    parser.add_argument("--contrastive_decoding_config", type=str, default='experiments_v3/assets/contrastive_decoding.yaml')

    args = parser.parse_args()

    import yaml

    assert args.direct_steer_config and os.path.exists(args.direct_steer_config)
    with open(args.direct_steer_config, "r") as f:
        loaded_params = yaml.safe_load(f)
    args.direct_steer_config = Namespace(**loaded_params)

    if args.contrastive_config and os.path.exists(args.contrastive_config):
        with open(args.contrastive_config, "r") as f:
            loaded_params = yaml.safe_load(f)
        args.contrastive_config = Namespace(**loaded_params)
    else:
        args.contrastive_config = None
        print("The file for 2nd attn_steer_config is not loaded!")

    if args.contrastive_decoding_config and os.path.exists(args.contrastive_decoding_config):
        with open(args.contrastive_decoding_config, "r") as f:
            loaded_params = yaml.safe_load(f)
        args.contrastive_decoding_config = Namespace(**loaded_params)
    else:
        args.contrastive_decoding_config = None
        print("The config file for contrastive decoding is not loaded!")


    eval_model(args)

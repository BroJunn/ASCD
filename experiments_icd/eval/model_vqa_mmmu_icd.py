import argparse
from argparse import Namespace
import torch
import os
import json
from tqdm import tqdm
import shortuuid
import debugpy

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path

from PIL import Image
import math, random
import numpy as np

from .icd_utils_phi import forward, generate, forward_phiforcausallm

from ascd_utils_v3.ascd_utils_v3 import *
from ascd_utils_v3.ascd_models_v3 import AttnSteerConfig
from ascd_utils_v3.contrastive_sample import _sample, _greedy_search, _beam_search

from tinyllava.utils_tinyllava import load_tinyllava

import transformers


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]



def parse_multi_choice_response(response, all_choices, index2ans):
    """
    Parse the prediction from the generated response.
    Return the predicted index e.g., A, B, C, D.
    """
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "  # add space to avoid partial match

    index_ans = True
    ans_with_brack = False
    candidates = []
    for choice in all_choices:  # e.g., (A) (B) (C) (D)
        if f"({choice})" in response:
            candidates.append(choice)
            ans_with_brack = True

    if len(candidates) == 0:
        for choice in all_choices:  # e.g., A B C D
            if f" {choice} " in response:
                candidates.append(choice)

    # if all above doesn't get candidates, check if the content is larger than 5 tokens and try to parse the example
    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False  # it's content ans.

    if len(candidates) == 0:  # still not get answer, randomly choose one.
        pred_index = random.choice(all_choices)
    elif len(candidates) > 1:
        start_indexes = []
        if index_ans:
            if ans_with_brack:
                for can in candidates:
                    index = response.rfind(f"({can})")
                    start_indexes.append(index)  # -1 will be ignored anyway
                # start_indexes = [generated_response.index(f'({can})') for can in candidates]
            else:
                for can in candidates:
                    index = response.rfind(f" {can} ")
                    start_indexes.append(index)
        else:
            for can in candidates:
                index = response.lower().rfind(index2ans[can].lower())
                start_indexes.append(index)
        # get the last one
        pred_index = candidates[np.argmax(start_indexes)]
    else:  # if only one candidate, use it.
        pred_index = candidates[0]

    return pred_index



def eval_model(args):

    # debugpy.listen(("0.0.0.0", 5677))
    # print("waitng for debugger attach ...")
    # debugpy.wait_for_client()
    # debugpy.breakpoint()
    # print("debugger is attached!")

    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)

    if "tinyllava" in args.model_path:
        model_name = get_model_name_from_path(model_path)
        tokenizer, model, image_processor = load_tinyllava(model_path,
                                                            attn_implementation="eager")
    else:
        model_name = get_model_name_from_path(model_path)
        tokenizer, model, image_processor, context_len = load_pretrained_model(model_path,
                                                                                args.model_base,
                                                                                model_name,
                                                                                attn_implementation="eager")

    # change sample function
    transformers.generation.utils.GenerationMixin._sample = _sample
    transformers.generation.utils.GenerationMixin._greedy_search = _greedy_search
    transformers.generation.utils.GenerationMixin._beam_search = _beam_search
    transformers.generation.utils.GenerationMixin.cd_config = args.icd_config

    # change for tinyllava-phi2
    if "tinyllava" in str(type(model)):
        model.__class__.forward = forward
        model.__class__.generate = generate
        model.language_model.__class__.forward = forward_phiforcausallm

    questions = json.load(open(os.path.expanduser(args.question_file), "r"))
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")

    model.to(device='cuda')

    # os.makedirs(args.save_data_dir, exist_ok=True)

    if "tinyllava" not in args.model_path:
        if 'plain' in model_name and 'finetune' not in model_name.lower() and 'mmtag' not in args.conv_mode:
            args.conv_mode = args.conv_mode + '_mmtag'
            print(f'It seems that this is a plain model, but it is not using a mmtag prompt, auto switching to {args.conv_mode}.')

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
        idx = line["id"]
        qs = line["prompt"]

        if "image" in line:
            image_file = line["image"]
            # image = Image.open(image_file).convert("RGB")
            image = Image.open(os.path.join(args.image_folder, image_file)).convert("RGB")
            image_sizes = [image.size]
        else:
            image = None
            image_sizes = None

        qs_icd = args.icd_config.negative_prefix + " " +qs

        if hasattr(model.config, "mm_use_im_start_end") and model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

        if hasattr(model.config, "mm_use_im_start_end") and model.config.mm_use_im_start_end:
            qs_icd = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs_icd
        else:
            qs_icd = DEFAULT_IMAGE_TOKEN + '\n' + qs_icd

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        conv_icd = conv_templates[args.conv_mode].copy()
        conv_icd.append_message(conv_icd.roles[0], qs_icd)
        conv_icd.append_message(conv_icd.roles[1], None)
        prompt_icd = conv_icd.get_prompt()

        image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'][0]

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
        input_ids = input_ids.unsqueeze(0).to(device='cuda', non_blocking=True)

        input_ids_icd = tokenizer_image_token(prompt_icd, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
        input_ids_icd = input_ids_icd.unsqueeze(0).to(device='cuda', non_blocking=True)

        with torch.inference_mode():
            if image is not None:
                output_ids = model.generate(
                    input_ids,
                    images=image_tensor.unsqueeze(0).to(dtype=torch.float16, device='cuda', non_blocking=True),
                    image_sizes=image_sizes,
                    do_sample=do_sampling,
                    temperature=temperature,
                    top_p=top_p,
                    num_beams=num_beams,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                    input_ids_icd=input_ids_icd)
                outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
            else:
                if line["question_type"] == "multiple-choice":
                    all_choices = line["all_choices"]
                    outputs = random.choice(all_choices)
                else:
                    outputs = "INVALID GENERATION FOR MULTIPLE IMAGE INPUTS"

        if line["question_type"] == "multiple-choice":
            pred_ans = parse_multi_choice_response(
                outputs, line["all_choices"], line["index2ans"]
            )
        else:  # open question
            pred_ans = outputs

        ans_id = shortuuid.uuid()
        ans_file.write(json.dumps({"question_id": idx,
                                   "prompt": questions,
                                   "text": pred_ans,
                                   "answer_id": ans_id,
                                   "model_id": args.model_path.split("/")[-1],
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

    # parser.add_argument("--contrastive_attn_type", type=str, default="hall_attn_v1")
    # parser.add_argument("--contrastive_layer_ids", type=str, default="all")

    parser.add_argument("--icd_config", type=str, default='experiments_icd/assets/icd_config.yaml')

    args = parser.parse_args()

    import yaml

    assert args.icd_config and os.path.exists(args.icd_config), f"The path {args.icd_config} for icd_config doesnot exist!"
    with open(args.icd_config, "r") as f:
        loaded_params = yaml.safe_load(f)
    args.icd_config = Namespace(**loaded_params)

    eval_model(args)

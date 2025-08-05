import argparse
from argparse import Namespace
import torch
import os
import json
from tqdm import tqdm
import sys
import os
import requests
import debugpy
# sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria
from PIL import Image
from transformers import set_seed

from .vcd_utils import add_diffusion_noise
from .vcd_utils_phi import forward, generate, forward_phiforcausallm

from ascd_utils_v3.ascd_utils_v3 import *
from ascd_utils_v3.ascd_models_v3 import AttnSteerConfig
from ascd_utils_v3.contrastive_sample import _sample, _greedy_search, _beam_search
from .attn_utils import get_sys_len

from tinyllava.utils_tinyllava import load_tinyllava

import transformers


# from vti_utils.utils import get_demos, obtain_textual_vti, obtain_visual_vti
# from vti_utils.llm_layers import add_vti_layers, remove_vti_layers

from io import BytesIO


def load_image(image_file):
    file_name = image_file.split('/')[-1]
    local_image_file = os.path.join(args.image_folder, file_name)
    if os.path.exists(local_image_file):
        image = Image.open(local_image_file).convert('RGB')
    else:
        if image_file.startswith('http') or image_file.startswith('https'):
            response = requests.get(image_file)
            image = Image.open(BytesIO(response.content)).convert('RGB')
        else:
            raise ValueError("image_path doesnot exist or isnot a valid http link.")
    return image

def eval_model(args):
    # debugpy.listen(("0.0.0.0", 5677))
    # print("waitng for debugger attach ...")
    # debugpy.wait_for_client()
    # debugpy.breakpoint()
    # print("debugger is attached!")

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
    transformers.generation.utils.GenerationMixin.cd_config = args.vcd_config

    if "tinyllava" in str(type(model)):
        model.__class__.forward = forward
        model.__class__.generate = generate
        model.language_model.__class__.forward = forward_phiforcausallm

    torch.cuda.empty_cache()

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
        
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)

    data = json.load(open(args.response_template, 'r'))

    ans_file = open(answers_file, "w")
    for i, line in enumerate(tqdm(data)):

        image_src = line['image_src']
        raw_image = load_image(image_src)
        image_sizes = [raw_image.size]

        qs = line['question']
        
        cur_prompt = qs
        if hasattr(model.config, "mm_use_im_start_end") and model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()

        image_tensor = image_processor.preprocess(raw_image, return_tensors='pt')['pixel_values'][0]
        image_tensor_cd = add_diffusion_noise(image_tensor, args.vcd_config.noise_stemp)

        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)

        img_save = {}
        
        with torch.inference_mode():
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
                images_cd=image_tensor_cd.unsqueeze(0).to(dtype=torch.float16, device='cuda', non_blocking=True))
            
        outputs = tokenizer.batch_decode(output_ids[:, :], skip_special_tokens=True)[0]
        outputs = outputs.strip()
        if outputs.endswith(stop_str):
            outputs = outputs[:-len(stop_str)]
        outputs = outputs.strip()


        img_save["question_type"] = line["question_type"]
        img_save["question_topic"] = line["question_topic"]
        img_save["image_id"] = line["image_id"]
        img_save["image_src"] = line["image_src"]
        img_save["image_content"] = line["image_content"]
        img_save["question"] = line["question"]
        img_save["gt_answer"] = line["gt_answer"]
        img_save["model_answer"] = outputs

        ans_file.write(json.dumps(img_save) + "\n")
        ans_file.flush()
    ans_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="liuhaotian/llava-v1.5-7b")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="/home/atuin/b211dd/b211dd19/data/dataset/tinyllava/eval/eval_tinyllava/mmhal-bench/images")
    parser.add_argument("--answers-file", type=str, default="/home/atuin/b211dd/b211dd19/data/dataset/tinyllava/eval/eval_tinyllava/mmhal-bench/answers/llava-v1.5-7b-test1.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--max_new_tokens", type=int, default=512)

    parser.add_argument("--response_template", type=str, default="/home/atuin/b211dd/b211dd19/data/dataset/tinyllava/eval/eval_tinyllava/mmhal-bench/response_template.json")
    
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--num_beams", type=int, default=5)
    parser.add_argument("--greedy_decoding", action='store_true', default=False)
    parser.add_argument("--nucleus_sampling", action='store_true', default=False)
    parser.add_argument("--beam_search", action='store_true', default=False)

    parser.add_argument("--vcd_config", type=str, default='experiments_vcd/assets/vcd_config.yaml')

    args = parser.parse_args()

    import yaml

    assert args.vcd_config and os.path.exists(args.vcd_config), f"The path {args.vcd_config} for vcd_config doesnot exist!"
    with open(args.vcd_config, "r") as f:
        loaded_params = yaml.safe_load(f)
    args.vcd_config = Namespace(**loaded_params)

    eval_model(args)

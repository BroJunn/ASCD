from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

def load_tinyllava(hf_path, **kwargs):
    model = AutoModelForCausalLM.from_pretrained(hf_path, trust_remote_code=True, **kwargs)
    model.cuda()
    config = model.config
    tokenizer = AutoTokenizer.from_pretrained(hf_path, use_fast=False, model_max_length = config.tokenizer_model_max_length,padding_side = config.tokenizer_padding_side)
    image_processor = model.vision_tower._image_processor

    return tokenizer, model, image_processor
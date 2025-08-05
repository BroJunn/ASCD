import copy
import inspect
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.distributed as dist
from torch import nn

import transformers
# from transformers.cache_utils import Cache, DynamicCache, StaticCache
# from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.modeling_outputs import CausalLMOutputWithPast, Seq2SeqLMOutput
from transformers.models.auto import (
    MODEL_FOR_CAUSAL_IMAGE_MODELING_MAPPING,
    MODEL_FOR_CAUSAL_LM_MAPPING,
    MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING,
    MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING,
    MODEL_FOR_VISION_2_SEQ_MAPPING,
)
from transformers.utils import ModelOutput, logging
from transformers.generation.beam_constraints import DisjunctiveConstraint, PhrasalConstraint
from transformers.generation.beam_search import BeamScorer, BeamSearchScorer, ConstrainedBeamSearchScorer
# from transformers.generation.candidate_generator import (
#     AssistedCandidateGenerator,
#     CandidateGenerator,
#     PromptLookupCandidateGenerator,
#     _crop_past_key_values,
#     _prepare_attention_mask,
#     _prepare_token_type_ids,
# )
from transformers.generation.configuration_utils import GenerationConfig
from transformers.generation.logits_process import (
    EncoderNoRepeatNGramLogitsProcessor,
    EncoderRepetitionPenaltyLogitsProcessor,
    EpsilonLogitsWarper,
    EtaLogitsWarper,
    ExponentialDecayLengthPenalty,
    ForcedBOSTokenLogitsProcessor,
    ForcedEOSTokenLogitsProcessor,
    ForceTokensLogitsProcessor,
    HammingDiversityLogitsProcessor,
    InfNanRemoveLogitsProcessor,
    LogitNormalization,
    LogitsProcessorList,
    MinLengthLogitsProcessor,
    MinNewTokensLengthLogitsProcessor,
    NoBadWordsLogitsProcessor,
    NoRepeatNGramLogitsProcessor,
    PrefixConstrainedLogitsProcessor,
    RepetitionPenaltyLogitsProcessor,
    SequenceBiasLogitsProcessor,
    SuppressTokensAtBeginLogitsProcessor,
    SuppressTokensLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
    TypicalLogitsWarper,
    UnbatchedClassifierFreeGuidanceLogitsProcessor,
)
from transformers.generation.stopping_criteria import (
    StoppingCriteriaList,
    validate_stopping_criteria,
)

from transformers.generation.utils import (
    GenerateNonBeamOutput,
    GenerateEncoderDecoderOutput,
    GenerateDecoderOnlyOutput,
    GenerateBeamOutput,
    _split_model_inputs,
    stack_model_outputs,
    GenerateBeamEncoderDecoderOutput,
    GenerateBeamDecoderOnlyOutput
)

from . import *

if TYPE_CHECKING:
    from transformers.generation.streamers import BaseStreamer

logger = logging.get_logger(__name__)


def switch_attn_steer_id(model, attn_steer_id: int):
    ### model: the language model of llava
    attn_class = find_attn_class(model)
    # denosie_attn_class = CONTRASTIVE_ATTN_MAPPING[model.contrastive_attn_type][attn_class]
    denosie_attn_class = CONTRASTIVE_ATTN_MAPPING[model.contrastive_attn_type][attn_class] if attn_class in list(CONTRASTIVE_ATTN_MAPPING[model.contrastive_attn_type].keys()) else attn_class
    for name, module in model.named_modules():
        if isinstance(module, denosie_attn_class):
            assert attn_steer_id <= len(module.attn_steer_configs), f"The attn_steer_id {attn_steer_id} exceeds the max number of attn_steer_config!"
            module.cur_config_id = attn_steer_id


def _sample(
    self,
    input_ids: torch.LongTensor,
    logits_processor: Optional[LogitsProcessorList] = None,
    stopping_criteria: Optional[StoppingCriteriaList] = None,
    logits_warper: Optional[LogitsProcessorList] = None,
    max_length: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[Union[int, List[int]]] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    output_scores: Optional[bool] = None,
    output_logits: Optional[bool] = None,
    return_dict_in_generate: Optional[bool] = None,
    synced_gpus: bool = False,
    streamer: Optional["BaseStreamer"] = None,
    **model_kwargs,
) -> Union[GenerateNonBeamOutput, torch.LongTensor]:
    r"""
    Generates sequences of token ids for models with a language modeling head using **multinomial sampling** and
    can be used for text-decoder, text-to-text, speech-to-text, and vision-to-text models.

    <Tip warning={true}>

    In most cases, you do not need to call [`~generation.GenerationMixin._sample`] directly. Use generate() instead.
    For an overview of generation strategies and code examples, check the [following
    guide](../generation_strategies).

    </Tip>

    Parameters:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            The sequence used as a prompt for the generation.
        logits_processor (`LogitsProcessorList`, *optional*):
            An instance of [`LogitsProcessorList`]. List of instances of class derived from [`LogitsProcessor`]
            used to modify the prediction scores of the language modeling head applied at each generation step.
        stopping_criteria (`StoppingCriteriaList`, *optional*):
            An instance of [`StoppingCriteriaList`]. List of instances of class derived from [`StoppingCriteria`]
            used to tell if the generation loop should stop.
        logits_warper (`LogitsProcessorList`, *optional*):
            An instance of [`LogitsProcessorList`]. List of instances of class derived from [`LogitsWarper`] used
            to warp the prediction score distribution of the language modeling head applied before multinomial
            sampling at each generation step.
        max_length (`int`, *optional*, defaults to 20):
            **DEPRECATED**. Use `logits_processor` or `stopping_criteria` directly to cap the number of generated
            tokens. The maximum length of the sequence to be generated.
        pad_token_id (`int`, *optional*):
            The id of the *padding* token.
        eos_token_id (`Union[int, List[int]]`, *optional*):
            The id of the *end-of-sequence* token. Optionally, use a list to set multiple *end-of-sequence* tokens.
        output_attentions (`bool`, *optional*, defaults to `False`):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under
            returned tensors for more details.
        output_hidden_states (`bool`, *optional*, defaults to `False`):
            Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors
            for more details.
        output_scores (`bool`, *optional*, defaults to `False`):
            Whether or not to return the prediction scores. See `scores` under returned tensors for more details.
        output_logits (`bool`, *optional*, defaults to `False`):
            Whether or not to return the raw prediction logit scores. See `logits` under returned tensors for
            more details.
        return_dict_in_generate (`bool`, *optional*, defaults to `False`):
            Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
        synced_gpus (`bool`, *optional*, defaults to `False`):
            Whether to continue running the while loop until max_length (needed for ZeRO stage 3)
        streamer (`BaseStreamer`, *optional*):
            Streamer object that will be used to stream the generated sequences. Generated tokens are passed
            through `streamer.put(token_ids)` and the streamer is responsible for any further processing.
        model_kwargs:
            Additional model specific kwargs will be forwarded to the `forward` function of the model. If model is
            an encoder-decoder model the kwargs should include `encoder_outputs`.

    Return:
        [`~generation.GenerateDecoderOnlyOutput`], [`~generation.GenerateEncoderDecoderOutput`] or `torch.LongTensor`:
        A `torch.LongTensor` containing the generated tokens (default behaviour) or a
        [`~generation.GenerateDecoderOnlyOutput`] if `model.config.is_encoder_decoder=False` and
        `return_dict_in_generate=True` or a [`~generation.GenerateEncoderDecoderOutput`] if
        `model.config.is_encoder_decoder=True`.

    Examples:

    ```python
    >>> from transformers import (
    ...     AutoTokenizer,
    ...     AutoModelForCausalLM,
    ...     LogitsProcessorList,
    ...     MinLengthLogitsProcessor,
    ...     TopKLogitsWarper,
    ...     TemperatureLogitsWarper,
    ...     StoppingCriteriaList,
    ...     MaxLengthCriteria,
    ... )
    >>> import torch

    >>> tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    >>> model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")

    >>> # set pad_token_id to eos_token_id because GPT2 does not have a EOS token
    >>> model.config.pad_token_id = model.config.eos_token_id
    >>> model.generation_config.pad_token_id = model.config.eos_token_id

    >>> input_prompt = "Today is a beautiful day, and"
    >>> input_ids = tokenizer(input_prompt, return_tensors="pt").input_ids

    >>> # instantiate logits processors
    >>> logits_processor = LogitsProcessorList(
    ...     [
    ...         MinLengthLogitsProcessor(15, eos_token_id=model.generation_config.eos_token_id),
    ...     ]
    ... )
    >>> # instantiate logits processors
    >>> logits_warper = LogitsProcessorList(
    ...     [
    ...         TopKLogitsWarper(50),
    ...         TemperatureLogitsWarper(0.7),
    ...     ]
    ... )

    >>> stopping_criteria = StoppingCriteriaList([MaxLengthCriteria(max_length=20)])

    >>> torch.manual_seed(0)  # doctest: +IGNORE_RESULT
    >>> outputs = model._sample(
    ...     input_ids,
    ...     logits_processor=logits_processor,
    ...     logits_warper=logits_warper,
    ...     stopping_criteria=stopping_criteria,
    ... )

    >>> tokenizer.batch_decode(outputs, skip_special_tokens=True)
    ['Today is a beautiful day, and we must do everything possible to make it a day of celebration.']
    ```"""
    # init values
    key_position = model_kwargs.pop("key_position", None)

    logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
    stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()
    if max_length is not None:
        warnings.warn(
            "`max_length` is deprecated in this function, use"
            " `stopping_criteria=StoppingCriteriaList([MaxLengthCriteria(max_length=max_length)])` instead.",
            UserWarning,
        )
        stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length)
    logits_warper = logits_warper if logits_warper is not None else LogitsProcessorList()
    pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
    eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id
    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]
    eos_token_id_tensor = torch.tensor(eos_token_id).to(input_ids.device) if eos_token_id is not None else None
    output_scores = output_scores if output_scores is not None else self.generation_config.output_scores
    output_logits = output_logits if output_logits is not None else self.generation_config.output_logits
    output_attentions = (
        output_attentions if output_attentions is not None else self.generation_config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.generation_config.output_hidden_states
    )
    return_dict_in_generate = (
        return_dict_in_generate
        if return_dict_in_generate is not None
        else self.generation_config.return_dict_in_generate
    )

    # init attention / hidden states / scores tuples
    scores = () if (return_dict_in_generate and output_scores) else None
    raw_logits = () if (return_dict_in_generate and output_logits) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = (
            model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
        )

    # keep track of which sequences are already finished
    batch_size, cur_len = input_ids.shape
    if "inputs_embeds" in model_kwargs:
        cur_len = model_kwargs["inputs_embeds"].shape[1]
    this_peer_finished = False
    unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
    model_kwargs["cache_position"] = torch.arange(cur_len, device=input_ids.device)

    temp_if_vcd = True
    if hasattr(self.cd_config, "if_vcd") and self.cd_config.if_vcd:
        model_kwargs_cd = model_kwargs.copy()
        if "inputs_embeds_vcd" not in model_kwargs_cd or model_kwargs_cd['inputs_embeds_vcd'] is None:
            temp_if_vcd = False
        else:
            model_kwargs_cd['inputs_embeds'] = model_kwargs_cd.pop("inputs_embeds_vcd")
            model_kwargs_cd.pop("images_cd")
            # input_ids_cd = input_ids.clone()
            model_kwargs.pop("images_cd")
            model_kwargs.pop("inputs_embeds_vcd")

    elif hasattr(self.cd_config, "if_icd") and self.cd_config.if_icd:
        model_kwargs_cd = model_kwargs.copy()
        input_ids_icd = input_ids.clone()
        model_kwargs_cd['inputs_embeds'] = model_kwargs_cd.pop('inputs_embeds_icd')

        generationMixin = transformers.generation.utils.GenerationMixin()
        model_kwargs_cd["attention_mask"] = generationMixin._prepare_attention_mask_for_generation(
            model_kwargs_cd.get("inputs_embeds"), pad_token_id, eos_token_id
        )
        if "inputs_embeds" in model_kwargs_cd:
            cur_len_cd = model_kwargs_cd["inputs_embeds"].shape[1]
        model_kwargs_cd["cache_position"] = torch.arange(cur_len_cd, device=input_ids_icd.device)

        model_kwargs_cd.pop("input_ids_icd")
        model_kwargs.pop("input_ids_icd")
        model_kwargs.pop("inputs_embeds_icd")

    elif hasattr(self.cd_config, "if_sid") and self.cd_config.if_sid:
        model_kwargs_cd = model_kwargs.copy()
    else:
        model_kwargs_cd = model_kwargs.copy()


    while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
        if not (hasattr(self.cd_config, "if_vcd") and self.cd_config.if_vcd
                or hasattr(self.cd_config, "if_icd") and self.cd_config.if_icd
                or hasattr(self.cd_config, "if_sid") and self.cd_config.if_sid):
            if hasattr(self.cd_config, "if_cd") and self.cd_config.if_cd:
                switch_attn_steer_id(self.model, 0)
        # prepare model inputs
        model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)

        # forward pass to get next token
        outputs = self(
            **model_inputs,
            return_dict=True,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        if synced_gpus and this_peer_finished:
            continue  # don't waste resources running the code we don't need

        next_token_logits = outputs.logits[:, -1, :]

        ############# Contrastive Decoding ##############
        if self.cd_config.if_cd and temp_if_vcd:
            output_attentions_wo_img = (
                output_attentions if output_attentions is not None else self.generation_config.output_attentions
            )
            output_hidden_states_wo_img = (
                output_hidden_states if output_hidden_states is not None else self.generation_config.output_hidden_states
            )
            if hasattr(self.cd_config, "if_vcd") and self.cd_config.if_vcd:
                model_inputs_vcd = self.prepare_inputs_for_generation(input_ids, **model_kwargs_cd)
                outputs_cd = self(
                    **model_inputs_vcd,
                    return_dict=True,
                    output_attentions=output_attentions_wo_img,
                    output_hidden_states=output_hidden_states_wo_img,
                )
                next_token_logits_cd = outputs_cd.logits[:, -1, :]
                
            elif hasattr(self.cd_config, "if_icd") and self.cd_config.if_icd:
                model_inputs_icd = self.prepare_inputs_for_generation(input_ids_icd, **model_kwargs_cd)
                outputs_cd = self(
                    **model_inputs_icd,
                    return_dict=True,
                    output_attentions=output_attentions_wo_img,
                    output_hidden_states=output_hidden_states_wo_img,
                )
                next_token_logits_cd = outputs_cd.logits[:, -1, :]

            elif hasattr(self.cd_config, "if_sid") and self.cd_config.if_sid:

                model_inputs_sid = self.prepare_inputs_for_generation(input_ids, **model_kwargs_cd)
                outputs_cd = self(
                    **model_inputs_sid,
                    return_dict=True,
                    output_attentions=True,
                    output_hidden_states=output_hidden_states_wo_img,
                    key_position=key_position,
                    vad = False,
                )
                next_token_logits_cd = outputs_cd.logits[:, -1, :]
            else:
                model_inputs_attn_steer = self.prepare_inputs_for_generation(input_ids, **model_kwargs_cd)
                switch_attn_steer_id(self.model, 1)
                outputs_cd = self(
                    **model_inputs_attn_steer,
                    return_dict=True,
                    output_attentions=output_attentions_wo_img,
                    output_hidden_states=output_hidden_states_wo_img,
                )
                next_token_logits_cd = outputs_cd.logits[:, -1, :]

            cd_alpha = self.cd_config.cd_alpha if self.cd_config.cd_alpha is not None else 0.5
            cd_beta = self.cd_config.cd_beta if self.cd_config.cd_beta is not None else 0.1
            cutoff = torch.log(torch.tensor(cd_beta)) + next_token_logits.max(dim=-1, keepdim=True).values
            
            diffs = (1+cd_alpha)*next_token_logits - cd_alpha*next_token_logits_cd
            cd_logits = diffs.masked_fill(next_token_logits < cutoff, -float("inf"))
            next_token_logits = cd_logits

        #########################################

        # pre-process distribution
        next_token_scores = logits_processor(input_ids, next_token_logits)
        next_token_scores = logits_warper(input_ids, next_token_scores)

        # Store scores, attentions and hidden_states when required
        if return_dict_in_generate:
            if output_scores:
                scores += (next_token_scores,)
            if output_logits:
                raw_logits += (next_token_logits,)
            if output_attentions:
                decoder_attentions += (
                    (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                )
                if self.config.is_encoder_decoder:
                    cross_attentions += (outputs.cross_attentions,)

            if output_hidden_states:
                decoder_hidden_states += (
                    (outputs.decoder_hidden_states,)
                    if self.config.is_encoder_decoder
                    else (outputs.hidden_states,)
                )

        # sample
        probs = nn.functional.softmax(next_token_scores, dim=-1)
        next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)

        # finished sentences should have their next token be a padding token
        if eos_token_id is not None:
            if pad_token_id is None:
                raise ValueError("If `eos_token_id` is defined, make sure that `pad_token_id` is defined.")
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        # update generated ids, model inputs, and length for next step
        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        if streamer is not None:
            streamer.put(next_tokens.cpu())
        model_kwargs = self._update_model_kwargs_for_generation(
            outputs,
            model_kwargs,
            is_encoder_decoder=self.config.is_encoder_decoder,
        )
        if self.cd_config.if_cd and temp_if_vcd:
            if hasattr(self.cd_config, "if_icd") and self.cd_config.if_icd:
                input_ids_icd = torch.cat([input_ids_icd, next_tokens[:, None]], dim=-1)

            model_kwargs_cd = self._update_model_kwargs_for_generation(
                outputs_cd,
                model_kwargs_cd,
                is_encoder_decoder=self.config.is_encoder_decoder,
            )

        # if eos_token was found in one sentence, set sentence to finished
        if eos_token_id_tensor is not None:
            unfinished_sequences = unfinished_sequences.mul(
                next_tokens.tile(eos_token_id_tensor.shape[0], 1).ne(eos_token_id_tensor.unsqueeze(1)).prod(dim=0)
            )

        unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
        this_peer_finished = unfinished_sequences.max() == 0

    if streamer is not None:
        streamer.end()

    if return_dict_in_generate:
        if self.config.is_encoder_decoder:
            return GenerateEncoderDecoderOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                encoder_attentions=encoder_attentions,
                encoder_hidden_states=encoder_hidden_states,
                decoder_attentions=decoder_attentions,
                cross_attentions=cross_attentions,
                decoder_hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
            )
        else:
            return GenerateDecoderOnlyOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                attentions=decoder_attentions,
                hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
            )
    else:
        return input_ids
    

def _greedy_search(
    self,
    input_ids: torch.LongTensor,
    logits_processor: Optional[LogitsProcessorList] = None,
    stopping_criteria: Optional[StoppingCriteriaList] = None,
    max_length: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[Union[int, List[int]]] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    output_scores: Optional[bool] = None,
    output_logits: Optional[bool] = None,
    return_dict_in_generate: Optional[bool] = None,
    synced_gpus: bool = False,
    streamer: Optional["BaseStreamer"] = None,
    **model_kwargs,
) -> Union[GenerateNonBeamOutput, torch.LongTensor]:
    r"""
    Generates sequences of token ids for models with a language modeling head using **greedy decoding** and can be
    used for text-decoder, text-to-text, speech-to-text, and vision-to-text models.

    <Tip warning={true}>

    In most cases, you do not need to call [`~generation.GenerationMixin._greedy_search`] directly. Use generate()
    instead. For an overview of generation strategies and code examples, check the [following
    guide](../generation_strategies).

    </Tip>


    Parameters:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            The sequence used as a prompt for the generation.
        logits_processor (`LogitsProcessorList`, *optional*):
            An instance of [`LogitsProcessorList`]. List of instances of class derived from [`LogitsProcessor`]
            used to modify the prediction scores of the language modeling head applied at each generation step.
        stopping_criteria (`StoppingCriteriaList`, *optional*):
            An instance of [`StoppingCriteriaList`]. List of instances of class derived from [`StoppingCriteria`]
            used to tell if the generation loop should stop.

        max_length (`int`, *optional*, defaults to 20):
            **DEPRECATED**. Use `logits_processor` or `stopping_criteria` directly to cap the number of generated
            tokens. The maximum length of the sequence to be generated.
        pad_token_id (`int`, *optional*):
            The id of the *padding* token.
        eos_token_id (`Union[int, List[int]]`, *optional*):
            The id of the *end-of-sequence* token. Optionally, use a list to set multiple *end-of-sequence* tokens.
        output_attentions (`bool`, *optional*, defaults to `False`):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under
            returned tensors for more details.
        output_hidden_states (`bool`, *optional*, defaults to `False`):
            Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors
            for more details.
        output_scores (`bool`, *optional*, defaults to `False`):
            Whether or not to return the prediction scores. See `scores` under returned tensors for more details.
        output_logits (`bool`, *optional*, defaults to `False`):
            Whether or not to return the raw prediction logit scores. See `logits` under returned tensors
            for more details.
        return_dict_in_generate (`bool`, *optional*, defaults to `False`):
            Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
        synced_gpus (`bool`, *optional*, defaults to `False`):
            Whether to continue running the while loop until max_length (needed for ZeRO stage 3)
        streamer (`BaseStreamer`, *optional*):
            Streamer object that will be used to stream the generated sequences. Generated tokens are passed
            through `streamer.put(token_ids)` and the streamer is responsible for any further processing.
        model_kwargs:
            Additional model specific keyword arguments will be forwarded to the `forward` function of the model.
            If model is an encoder-decoder model the kwargs should include `encoder_outputs`.

    Return:
        [`~generation.GenerateDecoderOnlyOutput`], [`~generation.GenerateEncoderDecoderOutput`] or
        `torch.LongTensor`: A `torch.LongTensor` containing the generated tokens (default behaviour) or a
        [`~generation.GenerateDecoderOnlyOutput`] if `model.config.is_encoder_decoder=False` and
        `return_dict_in_generate=True` or a [`~generation.GenerateEncoderDecoderOutput`] if
        `model.config.is_encoder_decoder=True`.

    Examples:

    ```python
    >>> from transformers import (
    ...     AutoTokenizer,
    ...     AutoModelForCausalLM,
    ...     LogitsProcessorList,
    ...     MinLengthLogitsProcessor,
    ...     StoppingCriteriaList,
    ...     MaxLengthCriteria,
    ... )

    >>> tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    >>> model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")

    >>> # set pad_token_id to eos_token_id because GPT2 does not have a PAD token
    >>> model.generation_config.pad_token_id = model.generation_config.eos_token_id

    >>> input_prompt = "It might be possible to"
    >>> input_ids = tokenizer(input_prompt, return_tensors="pt").input_ids

    >>> # instantiate logits processors
    >>> logits_processor = LogitsProcessorList(
    ...     [
    ...         MinLengthLogitsProcessor(10, eos_token_id=model.generation_config.eos_token_id),
    ...     ]
    ... )
    >>> stopping_criteria = StoppingCriteriaList([MaxLengthCriteria(max_length=20)])

    >>> outputs = model._greedy_search(
    ...     input_ids, logits_processor=logits_processor, stopping_criteria=stopping_criteria
    ... )

    >>> tokenizer.batch_decode(outputs, skip_special_tokens=True)
    ["It might be possible to get a better understanding of the nature of the problem, but it's not"]
    ```"""
    # init values
    ###################### test
    # switch_attn_steer_id(self.model, 1)
    ######################
    key_position = model_kwargs.pop("key_position", None)

    logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
    stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()
    if max_length is not None:
        warnings.warn(
            "`max_length` is deprecated in this function, use"
            " `stopping_criteria=StoppingCriteriaList([MaxLengthCriteria(max_length=max_length)])` instead.",
            UserWarning,
        )
        stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length)
    pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
    eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id
    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]
    eos_token_id_tensor = torch.tensor(eos_token_id).to(input_ids.device) if eos_token_id is not None else None
    output_scores = output_scores if output_scores is not None else self.generation_config.output_scores
    output_attentions = (
        output_attentions if output_attentions is not None else self.generation_config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.generation_config.output_hidden_states
    )
    return_dict_in_generate = (
        return_dict_in_generate
        if return_dict_in_generate is not None
        else self.generation_config.return_dict_in_generate
    )

    # init attention / hidden states / scores tuples
    raw_logits = () if (return_dict_in_generate and output_logits) else None
    scores = () if (return_dict_in_generate and output_scores) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = (
            model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
        )

    # keep track of which sequences are already finished
    batch_size, cur_len = input_ids.shape
    if "inputs_embeds" in model_kwargs:
        cur_len = model_kwargs["inputs_embeds"].shape[1]
    this_peer_finished = False
    unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
    model_kwargs["cache_position"] = torch.arange(cur_len, device=input_ids.device)

    temp_if_vcd = True
    if hasattr(self.cd_config, "if_vcd") and self.cd_config.if_vcd:
        model_kwargs_cd = model_kwargs.copy()
        if "inputs_embeds_vcd" not in model_kwargs_cd or model_kwargs_cd['inputs_embeds_vcd'] is None:
            temp_if_vcd = False
        else:
            model_kwargs_cd['inputs_embeds'] = model_kwargs_cd.pop("inputs_embeds_vcd")
            model_kwargs_cd.pop("images_cd")
            # input_ids_cd = input_ids.clone()
            model_kwargs.pop("images_cd")
            model_kwargs.pop("inputs_embeds_vcd")

    elif hasattr(self.cd_config, "if_icd") and self.cd_config.if_icd:
        model_kwargs_cd = model_kwargs.copy()
        input_ids_icd = input_ids.clone()
        model_kwargs_cd['inputs_embeds'] = model_kwargs_cd.pop('inputs_embeds_icd')

        generationMixin = transformers.generation.utils.GenerationMixin()
        model_kwargs_cd["attention_mask"] = generationMixin._prepare_attention_mask_for_generation(
            model_kwargs_cd.get("inputs_embeds"), pad_token_id, eos_token_id
        )
        if "inputs_embeds" in model_kwargs_cd:
            cur_len_cd = model_kwargs_cd["inputs_embeds"].shape[1]
        model_kwargs_cd["cache_position"] = torch.arange(cur_len_cd, device=input_ids_icd.device)

        model_kwargs_cd.pop("input_ids_icd")
        model_kwargs.pop("input_ids_icd")
        model_kwargs.pop("inputs_embeds_icd")

    elif hasattr(self.cd_config, "if_sid") and self.cd_config.if_sid:
        model_kwargs_cd = model_kwargs.copy()
    else:
        model_kwargs_cd = model_kwargs.copy()

    while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
        if not (hasattr(self.cd_config, "if_vcd") and self.cd_config.if_vcd
                or hasattr(self.cd_config, "if_icd") and self.cd_config.if_icd
                or hasattr(self.cd_config, "if_sid") and self.cd_config.if_sid):
            if hasattr(self.cd_config, "if_cd") and self.cd_config.if_cd:
                switch_attn_steer_id(self.model, 0)
        # prepare model inputs
        model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)

        # forward pass to get next token
        outputs = self(
            **model_inputs,
            return_dict=True,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        if synced_gpus and this_peer_finished:
            continue  # don't waste resources running the code we don't need

        next_token_logits = outputs.logits[:, -1, :]
        # if torch.argmax(next_token_logits).item() == 7254 or torch.argmax(next_token_logits).item() == 24841:
        #     print(next_token_logits[0, 7254].item(), next_token_logits[0, 13328].item(), next_token_logits[0, 24841].item(), next_token_logits[0, 7933].item(), next_token_logits[0, 4796].item(), next_token_logits[0, 4628].item(), )
        
        ############# Contrastive Decoding ##############
        if self.cd_config.if_cd and temp_if_vcd:
            output_attentions_wo_img = (
                output_attentions if output_attentions is not None else self.generation_config.output_attentions
            )
            output_hidden_states_wo_img = (
                output_hidden_states if output_hidden_states is not None else self.generation_config.output_hidden_states
            )
            if hasattr(self.cd_config, "if_vcd") and self.cd_config.if_vcd:
                model_inputs_vcd = self.prepare_inputs_for_generation(input_ids, **model_kwargs_cd)
                outputs_cd = self(
                    **model_inputs_vcd,
                    return_dict=True,
                    output_attentions=output_attentions_wo_img,
                    output_hidden_states=output_hidden_states_wo_img,
                )
                next_token_logits_cd = outputs_cd.logits[:, -1, :]
                
            elif hasattr(self.cd_config, "if_icd") and self.cd_config.if_icd:
                model_inputs_icd = self.prepare_inputs_for_generation(input_ids_icd, **model_kwargs_cd)
                outputs_cd = self(
                    **model_inputs_icd,
                    return_dict=True,
                    output_attentions=output_attentions_wo_img,
                    output_hidden_states=output_hidden_states_wo_img,
                )
                next_token_logits_cd = outputs_cd.logits[:, -1, :]

            elif hasattr(self.cd_config, "if_sid") and self.cd_config.if_sid:

                model_inputs_sid = self.prepare_inputs_for_generation(input_ids, **model_kwargs_cd)
                outputs_cd = self(
                    **model_inputs_sid,
                    return_dict=True,
                    output_attentions=True,
                    output_hidden_states=output_hidden_states_wo_img,
                    key_position=key_position,
                    vad = False,
                )
                next_token_logits_cd = outputs_cd.logits[:, -1, :]
            else:
                model_inputs_attn_steer = self.prepare_inputs_for_generation(input_ids, **model_kwargs_cd)
                switch_attn_steer_id(self.model, 1)
                outputs_cd = self(
                    **model_inputs_attn_steer,
                    return_dict=True,
                    output_attentions=output_attentions_wo_img,
                    output_hidden_states=output_hidden_states_wo_img,
                )
                next_token_logits_cd = outputs_cd.logits[:, -1, :]
            cd_alpha = self.cd_config.cd_alpha if self.cd_config.cd_alpha is not None else 0.5
            cd_beta = self.cd_config.cd_beta if self.cd_config.cd_beta is not None else 0.1
            cutoff = torch.log(torch.tensor(cd_beta)) + next_token_logits.max(dim=-1, keepdim=True).values
            
            diffs = (1+cd_alpha)*next_token_logits - cd_alpha*next_token_logits_cd
            cd_logits = diffs.masked_fill(next_token_logits < cutoff, -float("inf"))
            next_token_logits = cd_logits

        #########################################

        # pre-process distribution
        next_tokens_scores = logits_processor(input_ids, next_token_logits)

        # Store scores, attentions and hidden_states when required
        if return_dict_in_generate:
            if output_scores:
                scores += (next_tokens_scores,)
            if output_logits:
                raw_logits += (next_token_logits,)
            if output_attentions:
                decoder_attentions += (
                    (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                )
                if self.config.is_encoder_decoder:
                    cross_attentions += (outputs.cross_attentions,)

            if output_hidden_states:
                decoder_hidden_states += (
                    (outputs.decoder_hidden_states,)
                    if self.config.is_encoder_decoder
                    else (outputs.hidden_states,)
                )

        # argmax
        next_tokens = torch.argmax(next_tokens_scores, dim=-1)

        # finished sentences should have their next token be a padding token
        if eos_token_id is not None:
            if pad_token_id is None:
                raise ValueError("If `eos_token_id` is defined, make sure that `pad_token_id` is defined.")
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        # update generated ids, model inputs, and length for next step
        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        if streamer is not None:
            streamer.put(next_tokens.cpu())
        model_kwargs = self._update_model_kwargs_for_generation(
            outputs,
            model_kwargs,
            is_encoder_decoder=self.config.is_encoder_decoder,
        )
        if self.cd_config.if_cd and temp_if_vcd:
            if hasattr(self.cd_config, "if_icd") and self.cd_config.if_icd:
                input_ids_icd = torch.cat([input_ids_icd, next_tokens[:, None]], dim=-1)

            model_kwargs_cd = self._update_model_kwargs_for_generation(
                outputs_cd,
                model_kwargs_cd,
                is_encoder_decoder=self.config.is_encoder_decoder,
            )

        # if eos_token was found in one sentence, set sentence to finished
        if eos_token_id_tensor is not None:
            unfinished_sequences = unfinished_sequences.mul(
                next_tokens.tile(eos_token_id_tensor.shape[0], 1).ne(eos_token_id_tensor.unsqueeze(1)).prod(dim=0)
            )

        unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
        this_peer_finished = unfinished_sequences.max() == 0

    if streamer is not None:
        streamer.end()

    if return_dict_in_generate:
        if self.config.is_encoder_decoder:
            return GenerateEncoderDecoderOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                encoder_attentions=encoder_attentions,
                encoder_hidden_states=encoder_hidden_states,
                decoder_attentions=decoder_attentions,
                cross_attentions=cross_attentions,
                decoder_hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
            )
        else:
            return GenerateDecoderOnlyOutput(
                sequences=input_ids,
                scores=scores,
                logits=raw_logits,
                attentions=decoder_attentions,
                hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
            )
    else:
        return input_ids



def _beam_search(
    self,
    input_ids: torch.LongTensor,
    beam_scorer: BeamScorer,
    logits_processor: Optional[LogitsProcessorList] = None,
    stopping_criteria: Optional[StoppingCriteriaList] = None,
    max_length: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[Union[int, List[int]]] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    output_scores: Optional[bool] = None,
    output_logits: Optional[bool] = None,
    return_dict_in_generate: Optional[bool] = None,
    synced_gpus: bool = False,
    sequential: Optional[bool] = None,
    **model_kwargs,
) -> Union[GenerateBeamOutput, torch.LongTensor]:
    r"""
    Generates sequences of token ids for models with a language modeling head using **beam search decoding** and
    can be used for text-decoder, text-to-text, speech-to-text, and vision-to-text models.

    <Tip warning={true}>

    In most cases, you do not need to call [`~generation.GenerationMixin._beam_search`] directly. Use generate()
    instead. For an overview of generation strategies and code examples, check the [following
    guide](../generation_strategies).

    </Tip>

    Parameters:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            The sequence used as a prompt for the generation.
        beam_scorer (`BeamScorer`):
            An derived instance of [`BeamScorer`] that defines how beam hypotheses are constructed, stored and
            sorted during generation. For more information, the documentation of [`BeamScorer`] should be read.
        logits_processor (`LogitsProcessorList`, *optional*):
            An instance of [`LogitsProcessorList`]. List of instances of class derived from [`LogitsProcessor`]
            used to modify the prediction scores of the language modeling head applied at each generation step.
        stopping_criteria (`StoppingCriteriaList`, *optional*):
            An instance of [`StoppingCriteriaList`]. List of instances of class derived from [`StoppingCriteria`]
            used to tell if the generation loop should stop.
        max_length (`int`, *optional*, defaults to 20):
            **DEPRECATED**. Use `logits_processor` or `stopping_criteria` directly to cap the number of generated
            tokens. The maximum length of the sequence to be generated.
        pad_token_id (`int`, *optional*):
            The id of the *padding* token.
        eos_token_id (`Union[int, List[int]]`, *optional*):
            The id of the *end-of-sequence* token. Optionally, use a list to set multiple *end-of-sequence* tokens.
        output_attentions (`bool`, *optional*, defaults to `False`):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under
            returned tensors for more details.
        output_hidden_states (`bool`, *optional*, defaults to `False`):
            Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors
            for more details.
        output_logits (`bool`, *optional*, defaults to `False`):
            Whether or not to return the raw prediction logit scores. See `logits` under returned tensors for
            more details.
        output_scores (`bool`, *optional*, defaults to `False`):
            Whether or not to return the prediction scores. See `scores` under returned tensors for more details.
        return_dict_in_generate (`bool`, *optional*, defaults to `False`):
            Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
        synced_gpus (`bool`, *optional*, defaults to `False`):
            Whether to continue running the while loop until max_length (needed for ZeRO stage 3)
        sequential (`bool`, defaults to `False`):
            By default, beam search has `batch_size * num_beams` as effective batch size (see `beam_search()` for
            more details). This flag will avoid parallelizing the beam search and will instead run beam search
            sequentially.
        model_kwargs:
            Additional model specific kwargs will be forwarded to the `forward` function of the model. If model is
            an encoder-decoder model the kwargs should include `encoder_outputs`.

    Return:
        [`generation.GenerateBeamDecoderOnlyOutput`], [`~generation.GenerateBeamEncoderDecoderOutput`] or
        `torch.LongTensor`: A `torch.LongTensor` containing the generated tokens (default behaviour) or a
        [`~generation.GenerateBeamDecoderOnlyOutput`] if `model.config.is_encoder_decoder=False` and
        `return_dict_in_generate=True` or a [`~generation.GenerateBeamEncoderDecoderOutput`] if
        `model.config.is_encoder_decoder=True`.


    Examples:

    ```python
    >>> from transformers import (
    ...     AutoTokenizer,
    ...     AutoModelForSeq2SeqLM,
    ...     LogitsProcessorList,
    ...     MinLengthLogitsProcessor,
    ...     BeamSearchScorer,
    ... )
    >>> import torch

    >>> tokenizer = AutoTokenizer.from_pretrained("google-t5/t5-base")
    >>> model = AutoModelForSeq2SeqLM.from_pretrained("google-t5/t5-base")

    >>> encoder_input_str = "translate English to German: How old are you?"
    >>> encoder_input_ids = tokenizer(encoder_input_str, return_tensors="pt").input_ids


    >>> # lets run beam search using 3 beams
    >>> num_beams = 3
    >>> # define decoder start token ids
    >>> input_ids = torch.ones((num_beams, 1), device=model.device, dtype=torch.long)
    >>> input_ids = input_ids * model.config.decoder_start_token_id

    >>> # add encoder_outputs to model keyword arguments
    >>> model_kwargs = {
    ...     "encoder_outputs": model.get_encoder()(
    ...         encoder_input_ids.repeat_interleave(num_beams, dim=0), return_dict=True
    ...     )
    ... }

    >>> # instantiate beam scorer
    >>> beam_scorer = BeamSearchScorer(
    ...     batch_size=1,
    ...     num_beams=num_beams,
    ...     device=model.device,
    ... )

    >>> # instantiate logits processors
    >>> logits_processor = LogitsProcessorList(
    ...     [
    ...         MinLengthLogitsProcessor(5, eos_token_id=model.config.eos_token_id),
    ...     ]
    ... )

    >>> outputs = model._beam_search(input_ids, beam_scorer, logits_processor=logits_processor, **model_kwargs)

    >>> tokenizer.batch_decode(outputs, skip_special_tokens=True)
    ['Wie alt bist du?']
    ```"""
    key_position = model_kwargs.pop("key_position", None)

    # init values
    logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
    stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()
    sequential = sequential if sequential is not None else self.generation_config.low_memory
    if max_length is not None:
        warnings.warn(
            "`max_length` is deprecated in this function, use"
            " `stopping_criteria=StoppingCriteriaList([MaxLengthCriteria(max_length=max_length)])` instead.",
            UserWarning,
        )
        stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length)
    if len(stopping_criteria) == 0:
        warnings.warn("You don't have defined any stopping_criteria, this will likely loop forever", UserWarning)
    pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
    eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id
    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]
    output_scores = output_scores if output_scores is not None else self.generation_config.output_scores
    output_logits = output_logits if output_logits is not None else self.generation_config.output_logits
    output_attentions = (
        output_attentions if output_attentions is not None else self.generation_config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.generation_config.output_hidden_states
    )
    return_dict_in_generate = (
        return_dict_in_generate
        if return_dict_in_generate is not None
        else self.generation_config.return_dict_in_generate
    )

    batch_size = len(beam_scorer._beam_hyps)
    num_beams = beam_scorer.num_beams

    batch_beam_size, cur_len = input_ids.shape
    if "inputs_embeds" in model_kwargs:
        cur_len = model_kwargs["inputs_embeds"].shape[1]
    model_kwargs["cache_position"] = torch.arange(cur_len, device=input_ids.device)

    if num_beams * batch_size != batch_beam_size:
        raise ValueError(
            f"Batch dimension of `input_ids` should be {num_beams * batch_size}, but is {batch_beam_size}."
        )

    # init attention / hidden states / scores tuples
    scores = () if (return_dict_in_generate and output_scores) else None
    raw_logits = () if (return_dict_in_generate and output_logits) else None
    beam_indices = (
        tuple(() for _ in range(batch_beam_size)) if (return_dict_in_generate and output_scores) else None
    )
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = (
            model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
        )

    # initialise score of first beam with 0 and the rest with -1e9. This makes sure that only tokens
    # of the first beam are considered to avoid sampling the exact same tokens across all beams.
    beam_scores = torch.zeros((batch_size, num_beams), dtype=torch.float, device=input_ids.device)
    beam_scores[:, 1:] = -1e9
    beam_scores = beam_scores.view((batch_size * num_beams,))

    this_peer_finished = False

    decoder_prompt_len = input_ids.shape[-1]  # record the prompt length of decoder

    temp_if_vcd = True
    if hasattr(self.cd_config, "if_vcd") and self.cd_config.if_vcd:
        model_kwargs_cd = model_kwargs.copy()
        if "inputs_embeds_vcd" not in model_kwargs_cd or model_kwargs_cd['inputs_embeds_vcd'] is None:
            temp_if_vcd = False
        else:
            model_kwargs_cd['inputs_embeds'] = model_kwargs_cd.pop("inputs_embeds_vcd")
            model_kwargs_cd.pop("images_cd")
            # input_ids_cd = input_ids.clone()
            model_kwargs.pop("images_cd")
            model_kwargs.pop("inputs_embeds_vcd")
        

    elif hasattr(self.cd_config, "if_icd") and self.cd_config.if_icd:
        model_kwargs_cd = model_kwargs.copy()
        input_ids_icd = input_ids.clone()
        model_kwargs_cd['inputs_embeds'] = model_kwargs_cd.pop('inputs_embeds_icd')

        generationMixin = transformers.generation.utils.GenerationMixin()
        model_kwargs_cd["attention_mask"] = generationMixin._prepare_attention_mask_for_generation(
            model_kwargs_cd.get("inputs_embeds"), pad_token_id, eos_token_id
        )
        if "inputs_embeds" in model_kwargs_cd:
            cur_len_cd = model_kwargs_cd["inputs_embeds"].shape[1]
        model_kwargs_cd["cache_position"] = torch.arange(cur_len_cd, device=input_ids_icd.device)

        model_kwargs_cd.pop("input_ids_icd")
        model_kwargs.pop("input_ids_icd")
        model_kwargs.pop("inputs_embeds_icd")

    elif hasattr(self.cd_config, "if_sid") and self.cd_config.if_sid:
        model_kwargs_cd = model_kwargs.copy()
    else:
        model_kwargs_cd = model_kwargs.copy()


    while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
        if not (hasattr(self.cd_config, "if_vcd") and self.cd_config.if_vcd
                or hasattr(self.cd_config, "if_icd") and self.cd_config.if_icd
                or hasattr(self.cd_config, "if_sid") and self.cd_config.if_sid):
            if hasattr(self.cd_config, "if_cd") and self.cd_config.if_cd:
                switch_attn_steer_id(self.model, 0)
        model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)

        # if sequential is True, split the input to batches of batch_size and run sequentially
        if sequential:
            if any(
                model_name in self.__class__.__name__.lower()
                for model_name in [
                    "fsmt",
                    "reformer",
                    "bloom",
                    "ctrl",
                    "gpt_bigcode",
                    "transo_xl",
                    "xlnet",
                    "cpm",
                ]
            ):
                raise RuntimeError(
                    f"Currently generation for {self.__class__.__name__} is not supported "
                    f"for `low_memory beam_search`. Please open an issue on GitHub if you need this feature."
                )

            inputs_per_sub_batches = _split_model_inputs(
                model_inputs, split_size=batch_size, full_batch_size=batch_beam_size
            )
            outputs_per_sub_batch = [
                self(
                    **inputs_per_sub_batch,
                    return_dict=True,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                )
                for inputs_per_sub_batch in inputs_per_sub_batches
            ]

            outputs = stack_model_outputs(outputs_per_sub_batch)

        else:  # Unchanged original behavior
            outputs = self(
                **model_inputs,
                return_dict=True,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
            )

        if synced_gpus and this_peer_finished:
            cur_len = cur_len + 1
            continue  # don't waste resources running the code we don't need

        next_token_logits = outputs.logits[:, -1, :]
        # next_token_scores = nn.functional.log_softmax(
        #     next_token_logits, dim=-1
        # )  # (batch_size * num_beams, vocab_size)

        # next_token_scores_processed = logits_processor(input_ids, next_token_scores)
        # next_token_scores = next_token_scores_processed + beam_scores[:, None].expand_as(
        #     next_token_scores_processed
        # )

        ############# Contrastive Decoding ##############
        if self.cd_config.if_cd and temp_if_vcd:
            output_attentions_wo_img = (
                output_attentions if output_attentions is not None else self.generation_config.output_attentions
            )
            output_hidden_states_wo_img = (
                output_hidden_states if output_hidden_states is not None else self.generation_config.output_hidden_states
            )
            if hasattr(self.cd_config, "if_vcd") and self.cd_config.if_vcd:
                model_inputs_vcd = self.prepare_inputs_for_generation(input_ids, **model_kwargs_cd)

                # if sequential is True, split the input to batches of batch_size and run sequentially
                if sequential:
                    if any(
                        model_name in self.__class__.__name__.lower()
                        for model_name in [
                            "fsmt",
                            "reformer",
                            "bloom",
                            "ctrl",
                            "gpt_bigcode",
                            "transo_xl",
                            "xlnet",
                            "cpm",
                        ]
                    ):
                        raise RuntimeError(
                            f"Currently generation for {self.__class__.__name__} is not supported "
                            f"for `low_memory beam_search`. Please open an issue on GitHub if you need this feature."
                        )

                    inputs_per_sub_batches_vcd = _split_model_inputs(
                        model_inputs_vcd, split_size=batch_size, full_batch_size=batch_beam_size
                    )
                    outputs_per_sub_batch_vcd = [
                        self(
                            **inputs_per_sub_batch,
                            return_dict=True,
                            output_attentions=output_attentions_wo_img,
                            output_hidden_states=output_hidden_states_wo_img,
                        )
                        for inputs_per_sub_batch in inputs_per_sub_batches_vcd
                    ]

                    outputs_cd = stack_model_outputs(outputs_per_sub_batch_vcd)

                else:  # Unchanged original behavior
                    outputs_cd = self(
                        **model_inputs_vcd,
                        return_dict=True,
                        output_attentions=output_attentions_wo_img,
                        output_hidden_states=output_hidden_states_wo_img,
                    )

                next_token_logits_cd = outputs_cd.logits[:, -1, :]


            elif hasattr(self.cd_config, "if_icd") and self.cd_config.if_icd:

                model_inputs_icd = self.prepare_inputs_for_generation(input_ids_icd, **model_kwargs_cd)

                # if sequential is True, split the input to batches of batch_size and run sequentially
                if sequential:
                    if any(
                        model_name in self.__class__.__name__.lower()
                        for model_name in [
                            "fsmt",
                            "reformer",
                            "bloom",
                            "ctrl",
                            "gpt_bigcode",
                            "transo_xl",
                            "xlnet",
                            "cpm",
                        ]
                    ):
                        raise RuntimeError(
                            f"Currently generation for {self.__class__.__name__} is not supported "
                            f"for `low_memory beam_search`. Please open an issue on GitHub if you need this feature."
                        )

                    inputs_per_sub_batches_icd = _split_model_inputs(
                        model_inputs_icd, split_size=batch_size, full_batch_size=batch_beam_size
                    )
                    outputs_per_sub_batch_icd = [
                        self(
                            **inputs_per_sub_batch,
                            return_dict=True,
                            output_attentions=output_attentions_wo_img,
                            output_hidden_states=output_hidden_states_wo_img,
                        )
                        for inputs_per_sub_batch in inputs_per_sub_batches_icd
                    ]

                    outputs_cd = stack_model_outputs(outputs_per_sub_batch_icd)

                else:  # Unchanged original behavior
                    outputs_cd = self(
                        **model_inputs_icd,
                        return_dict=True,
                        output_attentions=output_attentions_wo_img,
                        output_hidden_states=output_hidden_states_wo_img,
                    )

                next_token_logits_cd = outputs_cd.logits[:, -1, :]

            elif hasattr(self.cd_config, "if_sid") and self.cd_config.if_sid:
                model_inputs_sid = self.prepare_inputs_for_generation(input_ids, **model_kwargs_cd)

                # if sequential is True, split the input to batches of batch_size and run sequentially
                if sequential:
                    # Not tested!
                    if any(
                        model_name in self.__class__.__name__.lower()
                        for model_name in [
                            "fsmt",
                            "reformer",
                            "bloom",
                            "ctrl",
                            "gpt_bigcode",
                            "transo_xl",
                            "xlnet",
                            "cpm",
                        ]
                    ):
                        raise RuntimeError(
                            f"Currently generation for {self.__class__.__name__} is not supported "
                            f"for `low_memory beam_search`. Please open an issue on GitHub if you need this feature."
                        )

                    inputs_per_sub_batches_sid = _split_model_inputs(
                        model_inputs_sid, split_size=batch_size, full_batch_size=batch_beam_size
                    )
                    outputs_per_sub_batch_sid = [
                        self(
                            **inputs_per_sub_batch,
                            return_dict=True,
                            output_attentions=True,
                            output_hidden_states=output_hidden_states_wo_img,
                            key_position=key_position,
                            vad = False,
                        )
                        for inputs_per_sub_batch in inputs_per_sub_batches_sid
                    ]

                    outputs_cd = stack_model_outputs(outputs_per_sub_batch_sid)
                else:  # Unchanged original behavior
                    outputs_cd = self(
                        **model_inputs_sid,
                        return_dict=True,
                        output_attentions=True,
                        output_hidden_states=output_hidden_states_wo_img,
                        key_position=key_position,
                        vad = False,
                    )
                next_token_logits_cd = outputs_cd.logits[:, -1, :]

            else:

                model_inputs_attn_steer = self.prepare_inputs_for_generation(input_ids, **model_kwargs_cd)
                switch_attn_steer_id(self.model, 1)

                # if sequential is True, split the input to batches of batch_size and run sequentially
                if sequential:
                    if any(
                        model_name in self.__class__.__name__.lower()
                        for model_name in [
                            "fsmt",
                            "reformer",
                            "bloom",
                            "ctrl",
                            "gpt_bigcode",
                            "transo_xl",
                            "xlnet",
                            "cpm",
                        ]
                    ):
                        raise RuntimeError(
                            f"Currently generation for {self.__class__.__name__} is not supported "
                            f"for `low_memory beam_search`. Please open an issue on GitHub if you need this feature."
                        )

                    inputs_per_sub_batches_attn_steer = _split_model_inputs(
                        model_inputs_attn_steer, split_size=batch_size, full_batch_size=batch_beam_size
                    )
                    outputs_per_sub_batch_attn_steer = [
                        self(
                            **inputs_per_sub_batch,
                            return_dict=True,
                            output_attentions=output_attentions_wo_img,
                            output_hidden_states=output_hidden_states_wo_img,
                        )
                        for inputs_per_sub_batch in inputs_per_sub_batches_attn_steer
                    ]

                    outputs_cd = stack_model_outputs(outputs_per_sub_batch_attn_steer)

                else:  # Unchanged original behavior
                    outputs_cd = self(
                        **model_inputs_attn_steer,
                        return_dict=True,
                        output_attentions=output_attentions_wo_img,
                        output_hidden_states=output_hidden_states_wo_img,
                    )
                next_token_logits_cd = outputs_cd.logits[:, -1, :]

            cd_alpha = self.cd_config.cd_alpha if self.cd_config.cd_alpha is not None else 0.5
            cd_beta = self.cd_config.cd_beta if self.cd_config.cd_beta is not None else 0.1
            cutoff = torch.log(torch.tensor(cd_beta)) + next_token_logits.max(dim=-1, keepdim=True).values
            
            diffs = (1+cd_alpha)*next_token_logits - cd_alpha*next_token_logits_cd
            cd_logits = diffs.masked_fill(next_token_logits < cutoff, -float("inf"))
            next_token_logits = cd_logits

        #########################################

        next_token_scores = nn.functional.log_softmax(
            next_token_logits, dim=-1
        )  # (batch_size * num_beams, vocab_size)

        next_token_scores_processed = logits_processor(input_ids, next_token_scores)
        next_token_scores = next_token_scores_processed + beam_scores[:, None].expand_as(
            next_token_scores_processed
        )

        # Store scores, attentions and hidden_states when required
        if return_dict_in_generate:
            if output_scores:
                scores += (next_token_scores_processed,)
            if output_logits:
                raw_logits += (next_token_logits,)
            if output_attentions:
                decoder_attentions += (
                    (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                )
                if self.config.is_encoder_decoder:
                    cross_attentions += (outputs.cross_attentions,)
            if output_hidden_states:
                decoder_hidden_states += (
                    (outputs.decoder_hidden_states,)
                    if self.config.is_encoder_decoder
                    else (outputs.hidden_states,)
                )

        # reshape for beam search
        vocab_size = next_token_scores.shape[-1]
        next_token_scores = next_token_scores.view(batch_size, num_beams * vocab_size)

        # Sample 1 + len(eos_token_id) next tokens for each beam so we have at least 1 non eos token per beam.
        n_eos_tokens = len(eos_token_id) if eos_token_id else 0
        next_token_scores, next_tokens = torch.topk(
            next_token_scores, max(2, 1 + n_eos_tokens) * num_beams, dim=1, largest=True, sorted=True
        )

        next_indices = torch.div(next_tokens, vocab_size, rounding_mode="floor")   # beam idx
        next_tokens = next_tokens % vocab_size   # token idx

        # stateless
        beam_outputs = beam_scorer.process(
            input_ids,
            next_token_scores,
            next_tokens,
            next_indices,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            beam_indices=beam_indices,
            decoder_prompt_len=decoder_prompt_len,
        )

        beam_scores = beam_outputs["next_beam_scores"]
        beam_next_tokens = beam_outputs["next_beam_tokens"]
        beam_idx = beam_outputs["next_beam_indices"]

        input_ids = torch.cat([input_ids[beam_idx, :], beam_next_tokens.unsqueeze(-1)], dim=-1)

        model_kwargs = self._update_model_kwargs_for_generation(
            outputs,
            model_kwargs,
            is_encoder_decoder=self.config.is_encoder_decoder,
        )
        if model_kwargs.get("past_key_values", None) is not None:
            model_kwargs["past_key_values"] = self._temporary_reorder_cache(
                model_kwargs["past_key_values"], beam_idx
            )

        if self.cd_config.if_cd and temp_if_vcd:
            if hasattr(self.cd_config, "if_icd") and self.cd_config.if_icd:
                input_ids_icd = torch.cat([input_ids_icd[beam_idx, :], beam_next_tokens.unsqueeze(-1)], dim=-1)
            model_kwargs_cd = self._update_model_kwargs_for_generation(
                outputs_cd,
                model_kwargs_cd,
                is_encoder_decoder=self.config.is_encoder_decoder,
            )
            if model_kwargs_cd.get("past_key_values", None) is not None:
                model_kwargs_cd["past_key_values"] = self._temporary_reorder_cache(
                    model_kwargs_cd["past_key_values"], beam_idx
                )

        if return_dict_in_generate and output_scores:
            beam_indices = tuple((beam_indices[beam_idx[i]] + (beam_idx[i],) for i in range(len(beam_indices))))

        # increase cur_len
        cur_len = cur_len + 1

        if beam_scorer.is_done or all(stopping_criteria(input_ids, scores)):
            this_peer_finished = True

    sequence_outputs = beam_scorer.finalize(
        input_ids,
        beam_scores,
        next_tokens,
        next_indices,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        max_length=stopping_criteria.max_length,
        beam_indices=beam_indices,
        decoder_prompt_len=decoder_prompt_len,
    )

    if return_dict_in_generate:
        if not output_scores:
            sequence_outputs["sequence_scores"] = None

        if self.config.is_encoder_decoder:
            return GenerateBeamEncoderDecoderOutput(
                sequences=sequence_outputs["sequences"],
                sequences_scores=sequence_outputs["sequence_scores"],
                scores=scores,
                logits=raw_logits,
                beam_indices=sequence_outputs["beam_indices"],
                encoder_attentions=encoder_attentions,
                encoder_hidden_states=encoder_hidden_states,
                decoder_attentions=decoder_attentions,
                cross_attentions=cross_attentions,
                decoder_hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
            )
        else:
            return GenerateBeamDecoderOnlyOutput(
                sequences=sequence_outputs["sequences"],
                sequences_scores=sequence_outputs["sequence_scores"],
                scores=scores,
                logits=raw_logits,
                beam_indices=sequence_outputs["beam_indices"],
                attentions=decoder_attentions,
                hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
            )
    else:
        return sequence_outputs["sequences"]


from typing import List, Optional, Tuple, Union
import warnings
import torch
from torch import nn
import math, re
import torch.nn.functional as F

from transformers.models.llama.modeling_llama import repeat_kv, apply_rotary_pos_emb
from lavis.models.blip2_models.modeling_llama import apply_rotary_pos_emb as apply_rotary_pos_emb_from_lavis
# from transformers.cache_utils import Cache, logging
# from flash_attn import flash_attn_func

# logger = logging.get_logger(__name__)

from dataclasses import dataclass, field
from typing import Optional, Sequence

@dataclass
class AttnSteerConfig:
    modify_attn: bool = True
    method_steer_sys: str = "none"
    method_steer_vis: str = "none"
    method_steer_text: str = "none"
    upscale_sys: float = 0.0
    downscale_vis: float = 0.0
    upscale_text: float = 0.0
    topk_vis_token_for_downscale: float = 1.0
    hall_head_mask: Optional[torch.Tensor] = None
    steer_mode: str = "abs"
    
def steer_func(obj, src, steer_factor: float, steer_mode: str = "abs"):
    if steer_mode == "abs":
        updated = obj + steer_factor * torch.abs(src)
    elif steer_mode == "non-neg":
        updated = obj + steer_factor * torch.abs(src)
    else:
        raise NotImplementedError(f"The steer mode {steer_mode} is not implemented!")
    obj.copy_(updated)

class LlamaAllAttentionDenoiseBase(nn.Module):

    def __init__(self,
                 original_module,
                 attn_steer_configs: Union[AttnSteerConfig, Sequence[AttnSteerConfig]]):
        super().__init__()

        self.original_module = original_module

        self.cur_config_id = 0
        self.attn_steer_configs = attn_steer_configs

        self.sys_len = 35
        self.img_len = 576
    

class LlamaAttentionDenoiseV1(LlamaAllAttentionDenoiseBase):

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        attn = self.original_module
        bsz, q_len, _ = hidden_states.size()

        if attn.config.pretraining_tp > 1:
            key_value_slicing = (attn.num_key_value_heads * attn.head_dim) // attn.config.pretraining_tp
            query_slices = attn.q_proj.weight.split(
                (attn.num_heads * attn.head_dim) // attn.config.pretraining_tp, dim=0
            )
            key_slices = attn.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = attn.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [F.linear(hidden_states, query_slices[i]) for i in range(attn.config.pretraining_tp)]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [F.linear(hidden_states, key_slices[i]) for i in range(attn.config.pretraining_tp)]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [F.linear(hidden_states, value_slices[i]) for i in range(attn.config.pretraining_tp)]
            value_states = torch.cat(value_states, dim=-1)

        else:
            query_states = attn.q_proj(hidden_states)
            key_states = attn.k_proj(hidden_states)
            value_states = attn.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, attn.num_heads, attn.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)

        past_key_value = getattr(attn, "past_key_value", past_key_value)
        cos, sin = attn.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, attn.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, attn.num_key_value_groups)
        value_states = repeat_kv(value_states, attn.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(attn.head_dim)

        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        ##### modification #####
        cur_config = self.attn_steer_configs[self.cur_config_id]
        steer_mode = getattr(cur_config, "steer_mode", "abs")
        if cur_config.modify_attn:
            if cur_config.method_steer_sys == "all":
                attn_weights[:, :, -1, :self.sys_len] += cur_config.upscale_sys * torch.abs(attn_weights[:, :, -1, :self.sys_len])
            elif cur_config.method_steer_sys == "hall-head":
                assert cur_config.hall_head_mask is not None, "You are trying to apply tp hallucination heads. But no valid head-mask-map has been set."
                attn_weights[:, cur_config.hall_head_mask, -1, :self.sys_len] += cur_config.upscale_sys * torch.abs(attn_weights[:, cur_config.hall_head_mask, -1, :self.sys_len])
                # print("method_steer_sys==hall-head")
            elif cur_config.method_steer_sys == "none":
                pass
            else:
                raise ValueError(f"method_steer_sys is {cur_config.method_steer_sys}, should be one of ['all', 'hall-head', 'none']")

            if cur_config.method_steer_vis == "all":
                vis_attn = attn_weights[:, :, -1, self.sys_len:self.sys_len+self.img_len]
                _, topk_indices = torch.topk(vis_attn, int(self.img_len * cur_config.topk_vis_token_for_downscale), dim=-1)
                ############ test random topk token ######################
                # num_random_tokens = int(self.img_len * cur_config.topk_vis_token_for_downscale)
                # batch_size, num_heads, img_len = vis_attn.shape
                # topk_indices = torch.stack([
                #     torch.randperm(img_len, device=vis_attn.device)[:num_random_tokens]
                #     for _ in range(batch_size * num_heads)
                # ], dim=0).view(batch_size, num_heads, num_random_tokens)  # 变形回 (batch, heads, num_random_tokens)
                # topk_indices = torch.rand(vis_attn.shape[:-1], device=vis_attn.device).argsort(dim=-1)[:, :, :num_random_tokens]
                ##########################################################
                topk_mask = torch.zeros_like(vis_attn, dtype=torch.bool)
                topk_mask.scatter_(-1, topk_indices, True)

                if steer_mode == "non-neg":
                    attn_weights[:, :, -1, :] -= attn_weights[:, :, -1, :].min()
                attn_weights[:, :, -1, self.sys_len:self.sys_len+self.img_len][topk_mask] -= cur_config.downscale_vis * torch.abs(attn_weights[:, :, -1, self.sys_len:self.sys_len+self.img_len][topk_mask])
            elif cur_config.method_steer_vis == "hall-head":
                vis_attn = attn_weights[:, cur_config.hall_head_mask, -1, self.sys_len:self.sys_len+self.img_len]
                _, topk_indices = torch.topk(vis_attn, int(self.img_len * cur_config.topk_vis_token_for_downscale), dim=-1)
                topk_mask = torch.zeros_like(vis_attn, dtype=torch.bool)
                topk_mask.scatter_(-1, topk_indices, True)
                # print("method_steer_vis==hall-head")
                assert cur_config.hall_head_mask is not None, "You are trying to apply tp hallucination heads. But no valid head-mask-map has been set."
                # attn_weights[:, self.hall_head_mask, -1, self.sys_len:self.sys_len+self.img_len][topk_mask] -= self.downscale_vis * torch.abs(attn_weights[:, self.hall_head_mask, -1, self.sys_len:self.sys_len+self.img_len][topk_mask])
                if steer_mode == "non-neg":
                    attn_weights[:, :, -1, :] -= attn_weights[:, :, -1, :].min()
                attn_weights[:, cur_config.hall_head_mask, -1, self.sys_len:self.sys_len+self.img_len] -= (
                    cur_config.downscale_vis * torch.abs(vis_attn) * topk_mask
                )
            elif cur_config.method_steer_vis == "none":
                pass
            else:
                raise ValueError(f"method_steer_vis is {cur_config.method_steer_vis}, should be one of ['all', 'hall-head', 'none']")

            if cur_config.method_steer_text == "all":
                attn_weights[:, :, -1, self.sys_len+self.img_len:] += cur_config.upscale_text * torch.abs(attn_weights[:, :, -1, self.sys_len+self.img_len:])
            elif cur_config.method_steer_text == "hall-head":
                # print("method_steer_text==hall-head")
                assert cur_config.hall_head_mask is not None, "You are trying to apply tp hallucination heads. But no valid head-mask-map has been set."
                attn_weights[:, cur_config.hall_head_mask, -1, self.sys_len+self.img_len:] += cur_config.upscale_text * torch.abs(attn_weights[:, cur_config.hall_head_mask, -1, self.sys_len+self.img_len:])
            elif cur_config.method_steer_text == "none":
                pass
            else:
                raise ValueError(f"method_steer_text is {cur_config.method_steer_text}, should be one of ['all', 'hall-head', 'none']")

        ########################

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=attn.attention_dropout, training=attn.training)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, attn.num_heads, q_len, attn.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, attn.num_heads, q_len, attn.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(bsz, q_len, attn.hidden_size)

        if attn.config.pretraining_tp > 1:
            attn_output = attn_output.split(attn.hidden_size // attn.config.pretraining_tp, dim=2)
            o_proj_slices = attn.o_proj.weight.split(attn.hidden_size // attn.config.pretraining_tp, dim=1)
            attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(attn.config.pretraining_tp)])
        else:
            attn_output = attn.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


class LlamaAttentionDenoiseV2(LlamaAllAttentionDenoiseBase):

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        attn = self.original_module
        bsz, q_len, _ = hidden_states.size()

        if attn.config.pretraining_tp > 1:
            key_value_slicing = (attn.num_key_value_heads * attn.head_dim) // attn.config.pretraining_tp
            query_slices = attn.q_proj.weight.split(
                (attn.num_heads * attn.head_dim) // attn.config.pretraining_tp, dim=0
            )
            key_slices = attn.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = attn.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [F.linear(hidden_states, query_slices[i]) for i in range(attn.config.pretraining_tp)]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [F.linear(hidden_states, key_slices[i]) for i in range(attn.config.pretraining_tp)]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [F.linear(hidden_states, value_slices[i]) for i in range(attn.config.pretraining_tp)]
            value_states = torch.cat(value_states, dim=-1)

        else:
            query_states = attn.q_proj(hidden_states)
            key_states = attn.k_proj(hidden_states)
            value_states = attn.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, attn.num_heads, attn.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)

        past_key_value = getattr(attn, "past_key_value", past_key_value)
        cos, sin = attn.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, attn.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, attn.num_key_value_groups)
        value_states = repeat_kv(value_states, attn.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(attn.head_dim)

        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        ##### modification #####
        cur_config = self.attn_steer_configs[self.cur_config_id]
        if cur_config.modify_attn:
            if cur_config.method_steer_sys == "all":
                attn_weights[:, :, -1, :self.sys_len] += cur_config.upscale_sys * torch.relu(attn_weights[:, :, -1, :self.sys_len])
            elif cur_config.method_steer_sys == "hall-head":
                assert cur_config.hall_head_mask is not None, "You are trying to apply tp hallucination heads. But no valid head-mask-map has been set."
                attn_weights[:, cur_config.hall_head_mask, -1, :self.sys_len] += cur_config.upscale_sys * torch.relu(attn_weights[:, cur_config.hall_head_mask, -1, :self.sys_len])
                # print("method_steer_sys==hall-head")
            elif cur_config.method_steer_sys == "none":
                pass
            else:
                raise ValueError(f"method_steer_sys is {cur_config.method_steer_sys}, should be one of ['all', 'hall-head', 'none']")

            if cur_config.method_steer_vis == "all":
                vis_attn = attn_weights[:, :, -1, self.sys_len:self.sys_len+self.img_len]
                _, topk_indices = torch.topk(vis_attn, int(self.img_len * cur_config.topk_vis_token_for_downscale), dim=-1)
                topk_mask = torch.zeros_like(vis_attn, dtype=torch.bool)
                topk_mask.scatter_(-1, topk_indices, True)

                attn_weights[:, :, -1, self.sys_len:self.sys_len+self.img_len][topk_mask] -= cur_config.downscale_vis * torch.relu(attn_weights[:, :, -1, self.sys_len:self.sys_len+self.img_len][topk_mask])
            elif cur_config.method_steer_vis == "hall-head":
                vis_attn = attn_weights[:, cur_config.hall_head_mask, -1, self.sys_len:self.sys_len+self.img_len]
                _, topk_indices = torch.topk(vis_attn, int(self.img_len * cur_config.topk_vis_token_for_downscale), dim=-1)
                topk_mask = torch.zeros_like(vis_attn, dtype=torch.bool)
                topk_mask.scatter_(-1, topk_indices, True)
                # print("method_steer_vis==hall-head")
                assert cur_config.hall_head_mask is not None, "You are trying to apply tp hallucination heads. But no valid head-mask-map has been set."
                # attn_weights[:, self.hall_head_mask, -1, self.sys_len:self.sys_len+self.img_len][topk_mask] -= self.downscale_vis * torch.abs(attn_weights[:, self.hall_head_mask, -1, self.sys_len:self.sys_len+self.img_len][topk_mask])
                attn_weights[:, cur_config.hall_head_mask, -1, self.sys_len:self.sys_len+self.img_len] -= (
                    cur_config.downscale_vis * torch.relu(vis_attn) * topk_mask
                )
            elif cur_config.method_steer_vis == "none":
                pass
            else:
                raise ValueError(f"method_steer_vis is {cur_config.method_steer_vis}, should be one of ['all', 'hall-head', 'none']")

            if cur_config.method_steer_text == "all":
                attn_weights[:, :, -1, self.sys_len+self.img_len:] += cur_config.upscale_text * torch.relu(attn_weights[:, :, -1, self.sys_len+self.img_len:])
            elif cur_config.method_steer_text == "hall-head":
                # print("method_steer_text==hall-head")
                assert cur_config.hall_head_mask is not None, "You are trying to apply tp hallucination heads. But no valid head-mask-map has been set."
                attn_weights[:, cur_config.hall_head_mask, -1, self.sys_len+self.img_len:] += cur_config.upscale_text * torch.relu(attn_weights[:, cur_config.hall_head_mask, -1, self.sys_len+self.img_len:])
            elif cur_config.method_steer_text == "none":
                pass
            else:
                raise ValueError(f"method_steer_text is {cur_config.method_steer_text}, should be one of ['all', 'hall-head', 'none']")

        ########################

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=attn.attention_dropout, training=attn.training)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, attn.num_heads, q_len, attn.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, attn.num_heads, q_len, attn.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(bsz, q_len, attn.hidden_size)

        if attn.config.pretraining_tp > 1:
            attn_output = attn_output.split(attn.hidden_size // attn.config.pretraining_tp, dim=2)
            o_proj_slices = attn.o_proj.weight.split(attn.hidden_size // attn.config.pretraining_tp, dim=1)
            attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(attn.config.pretraining_tp)])
        else:
            attn_output = attn.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


# class LlamaAttentionDenoiseV3(LlamaAllAttentionDenoiseBase):

#     def forward(
#         self,
#         hidden_states: torch.Tensor,
#         attention_mask: Optional[torch.Tensor] = None,
#         position_ids: Optional[torch.LongTensor] = None,
#         past_key_value = None,
#         output_attentions: bool = False,
#         use_cache: bool = False,
#         cache_position: Optional[torch.LongTensor] = None,
#         **kwargs,
#     ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
#         attn = self.original_module
#         bsz, q_len, _ = hidden_states.size()

#         if attn.config.pretraining_tp > 1:
#             key_value_slicing = (attn.num_key_value_heads * attn.head_dim) // attn.config.pretraining_tp
#             query_slices = attn.q_proj.weight.split(
#                 (attn.num_heads * attn.head_dim) // attn.config.pretraining_tp, dim=0
#             )
#             key_slices = attn.k_proj.weight.split(key_value_slicing, dim=0)
#             value_slices = attn.v_proj.weight.split(key_value_slicing, dim=0)

#             query_states = [F.linear(hidden_states, query_slices[i]) for i in range(attn.config.pretraining_tp)]
#             query_states = torch.cat(query_states, dim=-1)

#             key_states = [F.linear(hidden_states, key_slices[i]) for i in range(attn.config.pretraining_tp)]
#             key_states = torch.cat(key_states, dim=-1)

#             value_states = [F.linear(hidden_states, value_slices[i]) for i in range(attn.config.pretraining_tp)]
#             value_states = torch.cat(value_states, dim=-1)

#         else:
#             query_states = attn.q_proj(hidden_states)
#             key_states = attn.k_proj(hidden_states)
#             value_states = attn.v_proj(hidden_states)

#         query_states = query_states.view(bsz, q_len, attn.num_heads, attn.head_dim).transpose(1, 2)
#         key_states = key_states.view(bsz, q_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
#         value_states = value_states.view(bsz, q_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)

#         past_key_value = getattr(attn, "past_key_value", past_key_value)
#         cos, sin = attn.rotary_emb(value_states, position_ids)
#         query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

#         if past_key_value is not None:
#             # sin and cos are specific to RoPE models; cache_position needed for the static cache
#             cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
#             key_states, value_states = past_key_value.update(key_states, value_states, attn.layer_idx, cache_kwargs)

#         key_states = repeat_kv(key_states, attn.num_key_value_groups)
#         value_states = repeat_kv(value_states, attn.num_key_value_groups)

#         attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(attn.head_dim)

#         if attention_mask is not None:  # no matter the length, we just slice it
#             causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
#             attn_weights = attn_weights + causal_mask

#         # upcast attention to fp32
#         attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
#         attn_weights = nn.functional.dropout(attn_weights, p=attn.attention_dropout, training=attn.training)
#         attn_output = torch.matmul(attn_weights, value_states)

#         if attn_output.size() != (bsz, attn.num_heads, q_len, attn.head_dim):
#             raise ValueError(
#                 f"`attn_output` should be of size {(bsz, attn.num_heads, q_len, attn.head_dim)}, but is"
#                 f" {attn_output.size()}"
#             )

#         attn_output = attn_output.transpose(1, 2).contiguous()

#         attn_output = attn_output.reshape(bsz, q_len, attn.hidden_size)

#         if attn.config.pretraining_tp > 1:
#             attn_output = attn_output.split(attn.hidden_size // attn.config.pretraining_tp, dim=2)
#             o_proj_slices = attn.o_proj.weight.split(attn.hidden_size // attn.config.pretraining_tp, dim=1)
#             attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(attn.config.pretraining_tp)])
#         else:
#             attn_output = attn.o_proj(attn_output)

#         if not output_attentions:
#             attn_weights = None

#         return attn_output, attn_weights, past_key_value



# def rotate_half(x):
#     """Rotates half the hidden dims of the input."""
#     x1 = x[..., : x.shape[-1] // 2]
#     x2 = x[..., x.shape[-1] // 2 :]
#     return torch.cat((-x2, x1), dim=-1)


# def apply_rotary_pos_emb_from_lavis(q, k, cos, sin, position_ids):
#     gather_indices = position_ids[:, None, :, None]  # [bs, 1, seq_len, 1]
#     gather_indices = gather_indices.repeat(1, cos.shape[1], 1, cos.shape[3])
#     cos = torch.gather(cos.repeat(gather_indices.shape[0], 1, 1, 1), 2, gather_indices)
#     sin = torch.gather(sin.repeat(gather_indices.shape[0], 1, 1, 1), 2, gather_indices)
#     q_embed = (q * cos) + (rotate_half(q) * sin)
#     k_embed = (k * cos) + (rotate_half(k) * sin)
#     return q_embed, k_embed


class LlamaAttentionDenoiseV1InLavis(LlamaAllAttentionDenoiseBase):

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        attn = self.original_module

        bsz, q_len, _ = hidden_states.size()

        query_states = attn.q_proj(hidden_states).view(bsz, q_len, attn.num_heads, attn.head_dim).transpose(1, 2)
        key_states = attn.k_proj(hidden_states).view(bsz, q_len, attn.num_heads, attn.head_dim).transpose(1, 2)
        value_states = attn.v_proj(hidden_states).view(bsz, q_len, attn.num_heads, attn.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]
        cos, sin = attn.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb_from_lavis(query_states, key_states, cos, sin, position_ids)
        # [bsz, nh, t, hd]

        if past_key_value is not None:
            # reuse k, v, self_attention
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        past_key_value = (key_states, value_states) if use_cache else None

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(attn.head_dim)

        if attn_weights.size() != (bsz, attn.num_heads, q_len, kv_seq_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz * attn.num_heads, q_len, kv_seq_len)}, but is"
                f" {attn_weights.size()}"
            )

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )
            attn_weights = attn_weights + attention_mask
            attn_weights = torch.max(attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min))

        ##### modification #####
        cur_config = self.attn_steer_configs[self.cur_config_id]
        if cur_config.modify_attn:
            if cur_config.method_steer_sys == "all":
                attn_weights[:, :, -1, :self.sys_len] += cur_config.upscale_sys * torch.abs(attn_weights[:, :, -1, :self.sys_len])
            elif cur_config.method_steer_sys == "hall-head":
                assert cur_config.hall_head_mask is not None, "You are trying to apply tp hallucination heads. But no valid head-mask-map has been set."
                attn_weights[:, cur_config.hall_head_mask, -1, :self.sys_len] += cur_config.upscale_sys * torch.abs(attn_weights[:, cur_config.hall_head_mask, -1, :self.sys_len])
                # print("method_steer_sys==hall-head")
            elif cur_config.method_steer_sys == "none":
                pass
            else:
                raise ValueError(f"method_steer_sys is {cur_config.method_steer_sys}, should be one of ['all', 'hall-head', 'none']")

            if cur_config.method_steer_vis == "all":
                vis_attn = attn_weights[:, :, -1, self.sys_len:self.sys_len+self.img_len]
                _, topk_indices = torch.topk(vis_attn, int(self.img_len * cur_config.topk_vis_token_for_downscale), dim=-1)
                topk_mask = torch.zeros_like(vis_attn, dtype=torch.bool)
                topk_mask.scatter_(-1, topk_indices, True)

                attn_weights[:, :, -1, self.sys_len:self.sys_len+self.img_len][topk_mask] -= cur_config.downscale_vis * torch.abs(attn_weights[:, :, -1, self.sys_len:self.sys_len+self.img_len][topk_mask])
            elif cur_config.method_steer_vis == "hall-head":
                vis_attn = attn_weights[:, cur_config.hall_head_mask, -1, self.sys_len:self.sys_len+self.img_len]
                _, topk_indices = torch.topk(vis_attn, int(self.img_len * cur_config.topk_vis_token_for_downscale), dim=-1)
                topk_mask = torch.zeros_like(vis_attn, dtype=torch.bool)
                topk_mask.scatter_(-1, topk_indices, True)
                # print("method_steer_vis==hall-head")
                assert cur_config.hall_head_mask is not None, "You are trying to apply tp hallucination heads. But no valid head-mask-map has been set."
                # attn_weights[:, self.hall_head_mask, -1, self.sys_len:self.sys_len+self.img_len][topk_mask] -= self.downscale_vis * torch.abs(attn_weights[:, self.hall_head_mask, -1, self.sys_len:self.sys_len+self.img_len][topk_mask])
                attn_weights[:, cur_config.hall_head_mask, -1, self.sys_len:self.sys_len+self.img_len] -= (
                    cur_config.downscale_vis * torch.abs(vis_attn) * topk_mask
                )
            elif cur_config.method_steer_vis == "none":
                pass
            else:
                raise ValueError(f"method_steer_vis is {cur_config.method_steer_vis}, should be one of ['all', 'hall-head', 'none']")

            if cur_config.method_steer_text == "all":
                attn_weights[:, :, -1, self.sys_len+self.img_len:] += cur_config.upscale_text * torch.abs(attn_weights[:, :, -1, self.sys_len+self.img_len:])
            elif cur_config.method_steer_text == "hall-head":
                # print("method_steer_text==hall-head")
                assert cur_config.hall_head_mask is not None, "You are trying to apply tp hallucination heads. But no valid head-mask-map has been set."
                attn_weights[:, cur_config.hall_head_mask, -1, self.sys_len+self.img_len:] += cur_config.upscale_text * torch.abs(attn_weights[:, cur_config.hall_head_mask, -1, self.sys_len+self.img_len:])
            elif cur_config.method_steer_text == "none":
                pass
            else:
                raise ValueError(f"method_steer_text is {cur_config.method_steer_text}, should be one of ['all', 'hall-head', 'none']")

        ########################

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, attn.num_heads, q_len, attn.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, attn.num_heads, q_len, attn.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(bsz, q_len, attn.hidden_size)

        attn_output = attn.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value

# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

# This file is modified from https://github.com/haotian-liu/LLaVA/

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

from ..llava_arch import LlavaMetaForCausalLM, LlavaMetaModel


class LlavaQwenConfig(PretrainedConfig):
    model_type = "llava_qwen"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class LlavaQwenModel(LlavaMetaModel):
    config_class = LlavaQwenConfig

    def __init__(self, config: LlavaQwenConfig):
        super().__init__(config)
        # Qwen3-VL is a complete VLM, so we don't need to initialize separate components
        # The model will be loaded directly from transformers


class LlavaQwenForCausalLM(LlavaMetaForCausalLM):
    config_class = LlavaQwenConfig

    def __init__(self, config, base_model=None):
        super().__init__(config)
        # If base_model is provided, use it directly (for Qwen3-VL)
        if base_model is not None:
            self.model = base_model
            self.lm_head = base_model.lm_head if hasattr(base_model, 'lm_head') else None
        else:
            self.model = LlavaQwenModel(config)
            self.lm_head = None

    def get_model(self):
        return self.model

    def get_lm_head(self):
        if self.lm_head is not None:
            return self.lm_head
        elif hasattr(self.model, 'lm_head'):
            return self.model.lm_head
        else:
            return None

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        seqlens_in_batch: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        # For Qwen3-VL, images are passed directly to the model
        # The model handles multimodal inputs internally
        if images is not None:
            kwargs['images'] = images
        
        # If the model is a direct Qwen3-VL model, call it directly
        if hasattr(self.model, 'forward') and not isinstance(self.model, LlavaQwenModel):
            outputs = self.model.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                **kwargs,
            )
        else:
            # Fallback to LLaVA-style processing
            if inputs_embeds is None:
                (
                    input_ids,
                    position_ids,
                    attention_mask,
                    past_key_values,
                    inputs_embeds,
                    labels,
                ) = self.prepare_inputs_labels_for_multimodal(
                    input_ids, position_ids, attention_mask, past_key_values, labels, images
                )

            outputs = super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        return outputs

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, inputs_embeds=None, **kwargs):
        images = kwargs.pop("images", None)
        if hasattr(self.model, 'prepare_inputs_for_generation') and not isinstance(self.model, LlavaQwenModel):
            _inputs = self.model.prepare_inputs_for_generation(
                input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
            )
        else:
            _inputs = super().prepare_inputs_for_generation(
                input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
            )
        if images is not None:
            _inputs["images"] = images
        return _inputs


AutoConfig.register("llava_qwen", LlavaQwenConfig)
AutoModelForCausalLM.register(LlavaQwenConfig, LlavaQwenForCausalLM)


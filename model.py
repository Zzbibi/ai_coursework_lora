import os
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"

from typing import Optional, Tuple, cast

import torch
from torch.nn import functional as F
from transformers import T5ForConditionalGeneration

from utils import randomk


class Model(T5ForConditionalGeneration):

    def __init__(self, config, alpha_weight: float, k: int,  **kwargs):
        super().__init__(config)
        self.alpha_weight = alpha_weight
        self.k = k

    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            decoder_input_ids: Optional[torch.LongTensor] = None,
            decoder_attention_mask: Optional[torch.BoolTensor] = None,
            head_mask: Optional[torch.FloatTensor] = None,
            decoder_head_mask: Optional[torch.FloatTensor] = None,
            cross_attn_head_mask: Optional[torch.Tensor] = None,
            encoder_outputs: Optional[Tuple[Tuple[torch.Tensor]]] = None,
            past_key_values: Optional[Tuple[Tuple[torch.Tensor]]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            decoder_inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: torch.LongTensor = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            cache_position: Optional[torch.LongTensor] = None,
            ignore_index: Optional[int] = -100,
    ):
        outputs = super().forward(
            input_ids=input_ids,
            labels=labels
        )

        if labels is not None:
            # 标准交叉熵损失
            ce_loss = outputs.loss

            # 语义算损失（通过embedding空间相似度）
            # outputs.logits shape 为 (批量大小，时间步，词表大小)
            semantic_loss = self.semantic_loss(
                outputs.logits,
                labels,
                self.k,
                ignore_index
            )

            # 组合损失
            total_loss = ce_loss * self.alpha_weight + semantic_loss * (1 - self.alpha_weight)

            outputs.loss = cast(torch.FloatTensor, total_loss.float())

        return outputs

    def semantic_loss(
            self,
            logits: torch.FloatTensor,
            labels: torch.LongTensor,
            k: Optional[int] = None,
            ignore_index: Optional[int] = -100,
    ) -> torch.Tensor:

        logits = torch.softmax(logits, dim=-1)

        # topk token下标及概率
        values_tk, indices_tk = torch.topk(logits, k=k)

        # topk token loss
        tk_loss = self.embedding_loss(labels, values_tk, indices_tk, k, ignore_index)

        # randomk token 下标及概率
        values_rk, indices_rk = randomk(logits, k=k)

        # randomk token loss
        rk_loss = self.embedding_loss(labels, values_rk, indices_rk, k, ignore_index)

        return -(tk_loss + rk_loss).mean(dim=-1)

    def embedding_loss(
            self,
            labels: torch.Tensor,
            values_tk: torch.Tensor,
            indices_tk: torch.Tensor,
            k: int,
            ignore_index: Optional[int] = -100
    ) -> torch.Tensor:
        # 只考虑非padding的位置
        valid_mask = (labels != ignore_index)

        # shape为 （批量大小，label序列长度，k，embedding维度）
        topk_embeddings = self.shared(indices_tk)

        cloned_labels = labels.clone()
        cloned_labels.masked_fill_(cloned_labels == -100, self.config.pad_token_id)

        # shape为 (批量大小，label序列长度，embedding维度)
        label_embeddings = self.shared(cloned_labels)

        # shape为 （批量大小，label序列长度，k，embedding维度）
        label_embeddings_expanded = label_embeddings.unsqueeze(-2).expand(-1, -1, k, -1)

        # 计算余弦相似度，sim shape 为 (批量大小，label序列长度，k)
        sim = torch.sum(F.normalize(topk_embeddings, dim=-1) * F.normalize(label_embeddings_expanded, dim=-1), dim=-1)

        # 计算label序列每个token的损失
        loss = torch.sum(sim * torch.log(values_tk), dim=-1)

        return (loss * valid_mask).mean(dim=-1)